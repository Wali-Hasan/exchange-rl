#pragma once
// Fast limit order book. Same public interface and behaviour as NaiveBook (its header comment has the rules),
// checked against it by tests/cpp/test_book.cpp. One thread per book: there is no locking.
//
// Layout
//  - levels_: one 16-byte entry per tick in [min_price, max_price]: a linked queue of orders and its total quantity.
//    A price never holds both sides at once (orders that cross trade first), so one array serves bids and asks.
//  - bits_: a bitmap of non-empty levels, with 64-way summary bitmaps above it. When the best level empties, the next
//    one is a few word reads away however far off it is (4096 ticks need 2 layers, 262144 need 3).
//  - nodes_: a pool of orders linked by 32-bit index. Index 0 means "none". Freed nodes are reused last in, first out.
//  - slots_: open-addressing hash table from order id to node, at most half full. Any 64-bit id is fine, 0 included.
//    Deleting shifts later entries back, so there are no tombstones and a long run does not slow it down.
//
// Cost: cancel and reduce are O(1) (expected, because of the hash). add is O(1) plus the fills it makes.
// clear is O(resting orders), not O(book size), so it is cheap for small books. qty_ahead walks the orders in front.
//
// max_orders
//  - max_orders > 0: a fixed book. Everything is allocated in the constructor and never again. An add_limit that would
//    have to rest while max_orders orders are already resting is rejected like any other bad order: -1, no fills, no
//    state change. An order that trades is never rejected for this. Its first fill either completes it or removes a
//    resting order, which makes room. So there is no "partly filled, then dropped" case.
//  - max_orders == 0 (the default): no limit, like NaiveBook. The pool starts small and doubles when full, which
//    allocates. Give a limit when the hot path must not allocate.
//  - Fills go to the caller's vector. Reserve it, or its growth allocates.
//
// Limits: at most 2^26 ticks between min_price and max_price (std::length_error above that), since memory is 16 bytes a
// tick. Quantity totals are kept in 64 bits and returned as Qty, so a level holding over 2^31 - 1 does not fit.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "exrl/types.hpp"

namespace exrl {

class Book {
 public:
  Book(Price min_price, Price max_price, std::size_t max_orders = 0)
      : lo_(min_price), hi_(max_price), fixed_(max_orders != 0) {
    const std::int64_t n = std::max<std::int64_t>(std::int64_t{max_price} - min_price + 1, 1);
    if (n > (std::int64_t{1} << 26)) throw std::length_error("exrl::Book: price range over 2^26 ticks");
    if (max_orders > (std::size_t{1} << 30)) throw std::length_error("exrl::Book: max_orders over 2^30");
    n_ = static_cast<std::int32_t>(n);
    best_ask_ = n_;
    levels_.resize(static_cast<std::size_t>(n));
    std::size_t words = 0;
    for (std::size_t w = static_cast<std::size_t>(n);;) {
      w = (w + 63) / 64;
      layer_[layers_++] = static_cast<std::uint32_t>(words);
      words += w;
      if (w == 1) break;
    }
    bits_.resize(words);
    allocate_orders(fixed_ ? max_orders : 64);
  }

  Qty add_limit(OrderId id, Side side, Price price, Qty qty, Fills& out) {
    if (qty <= 0 || price < lo_ || price > hi_) return -1;
    const std::uint32_t tag = hash(id);
    std::size_t slot = probe(id, tag);
    if (slots_[slot] != 0) return -1;
    const std::int32_t lv = static_cast<std::int32_t>(std::int64_t{price} - lo_);

    Qty left = qty;
    if (side == Side::Buy ? best_ask_ <= lv : best_bid_ >= lv) {
      left = side == Side::Buy ? match<Side::Buy>(id, qty, lv, out) : match<Side::Sell>(id, qty, lv, out);
      if (left == 0) return qty;
      slot = probe(id, tag);  // fills removed ids from the table, so the free slot may have moved
    }
    if (size_ == cap_) [[unlikely]] {  // only reachable without fills, see max_orders above
      if (fixed_) return -1;
      grow();
      slot = probe(id, tag);
    }
    rest(id, side, lv, left, tag, slot);
    return qty - left;
  }

  Qty add_market(OrderId id, Side side, Qty qty, Fills& out) {
    if (qty <= 0) return -1;
    return qty - (side == Side::Buy ? match<Side::Buy>(id, qty, n_ - 1, out) : match<Side::Sell>(id, qty, 0, out));
  }

  bool cancel(OrderId id) {
    const std::size_t slot = probe(id, hash(id));
    const std::uint32_t i = static_cast<std::uint32_t>(slots_[slot]);
    if (i == 0) return false;
    erase_slot(slot);
    const Node& o = nodes_[i];
    Level& l = levels_[static_cast<std::size_t>(o.level)];
    l.qty -= o.qty;
    (o.prev ? nodes_[o.prev].next : l.head) = o.next;
    (o.next ? nodes_[o.next].prev : l.tail) = o.prev;
    if (l.head == 0) level_emptied(o.side, o.level);
    free_node(i);
    return true;
  }

  bool reduce(OrderId id, Qty new_qty) {
    const std::uint32_t i = find(id);
    if (i == 0 || new_qty < 1 || new_qty > nodes_[i].qty) return false;
    levels_[static_cast<std::size_t>(nodes_[i].level)].qty -= nodes_[i].qty - new_qty;
    nodes_[i].qty = new_qty;
    return true;
  }

  Price best_bid() const { return best_bid_ < 0 ? kNoBid : price_of(best_bid_); }
  Price best_ask() const { return best_ask_ >= n_ ? kNoAsk : price_of(best_ask_); }

  Qty depth(Side side, Price price) const {
    if (price < lo_ || price > hi_) return 0;
    const std::int32_t lv = static_cast<std::int32_t>(std::int64_t{price} - lo_);
    if (side == Side::Buy ? lv > best_bid_ : lv < best_ask_) return 0;
    return static_cast<Qty>(levels_[static_cast<std::size_t>(lv)].qty);
  }

  Qty open_qty(OrderId id) const {  // 0 if not resting
    const std::uint32_t i = find(id);
    return i == 0 ? 0 : nodes_[i].qty;
  }

  Qty qty_ahead(OrderId id) const {  // quantity in front of this order at its price, -1 if not resting
    const std::uint32_t i = find(id);
    if (i == 0) return -1;
    std::int64_t q = 0;
    for (std::uint32_t j = nodes_[i].prev; j != 0; j = nodes_[j].prev) q += nodes_[j].qty;
    return static_cast<Qty>(q);
  }

  std::size_t size() const { return size_; }

  void clear() {
    // The id table is wiped whole when that is cheaper than finding each order in it.
    const bool wipe = size_ * 16 >= slots_.size();
    if (wipe) std::fill(slots_.begin(), slots_.end(), 0);
    while (best_bid_ >= 0) best_bid_ = drop_level<Side::Buy>(best_bid_, wipe);
    while (best_ask_ < n_) best_ask_ = drop_level<Side::Sell>(best_ask_, wipe);
    free_ = 0;
    used_ = 0;
    size_ = 0;
  }

 private:
  friend struct BookInspector;  // the test checks the internal links through this

  struct Node {
    OrderId id;
    std::uint32_t prev, next;  // towards the front and the back of the queue. `next` also links free nodes
    Qty qty;
    std::int32_t level;
    std::uint32_t tag;
    Side side;
  };
  static_assert(sizeof(Node) == 32);
  struct Level {
    std::uint32_t head = 0, tail = 0;
    std::int64_t qty = 0;
  };

  std::vector<Level> levels_;
  std::vector<std::uint64_t> bits_;   // layer 0 first, one bit per level. Then one bit per word of the layer below
  std::vector<Node> nodes_;           // nodes_[0] is never used
  std::vector<std::uint64_t> slots_;  // tag << 32 | node, 0 if free. Size is a power of two
  std::uint32_t layer_[5] = {};       // where each layer starts in bits_
  int layers_ = 0;
  int shift_ = 0;                     // home slot = tag >> shift_
  Price lo_, hi_;
  std::int32_t n_ = 0;                // number of levels
  std::int32_t best_bid_ = -1;        // -1 if there are no bids
  std::int32_t best_ask_ = 0;         // n_ if there are no asks
  std::uint32_t free_ = 0;            // list of freed nodes
  std::uint32_t used_ = 0;            // nodes 1..used_ have been handed out since the last clear
  std::size_t size_ = 0, cap_ = 0;
  bool fixed_;

  Price price_of(std::int32_t lv) const { return static_cast<Price>(std::int64_t{lo_} + lv); }

  // ---- order pool ----
  void allocate_orders(std::size_t cap) {
    nodes_.resize(cap + 1);
    const std::size_t n = std::bit_ceil(std::max<std::size_t>(2 * cap, 16));
    slots_.assign(n, 0);
    shift_ = 32 - std::countr_zero(n);
    cap_ = cap;
  }
  void grow() {
    const std::vector<std::uint64_t> old = slots_;
    allocate_orders(2 * cap_);
    const std::size_t mask = slots_.size() - 1;
    for (std::uint64_t s : old) {
      if (s == 0) continue;
      std::size_t i = home(static_cast<std::uint32_t>(s >> 32));
      while (slots_[i] != 0) i = (i + 1) & mask;
      slots_[i] = s;
    }
  }
  void free_node(std::uint32_t i) {
    nodes_[i].next = free_;
    free_ = i;
    --size_;
  }
  void rest(OrderId id, Side side, std::int32_t lv, Qty qty, std::uint32_t tag, std::size_t slot) {
    std::uint32_t i = free_;
    if (i != 0) free_ = nodes_[i].next;
    else i = ++used_;
    ++size_;
    slots_[slot] = std::uint64_t{tag} << 32 | i;
    Level& l = levels_[static_cast<std::size_t>(lv)];
    nodes_[i] = {id, l.tail, 0, qty, lv, tag, side};
    if (l.tail != 0) {
      nodes_[l.tail].next = i;
    } else {
      l.head = i;
      set_bit(lv);
      if (side == Side::Buy) best_bid_ = std::max(best_bid_, lv);
      else best_ask_ = std::min(best_ask_, lv);
    }
    l.tail = i;
    l.qty += qty;
  }

  // ---- matching ----
  // Trades up to `left` against the other side while its best level is within `limit`. Returns what is left.
  template <Side Taker>
  Qty match(OrderId taker, Qty left, std::int32_t limit, Fills& out) {
    std::int32_t& best = Taker == Side::Buy ? best_ask_ : best_bid_;
    while (left > 0 && (Taker == Side::Buy ? best <= limit && best < n_ : best >= limit && best >= 0)) {
      Level& l = levels_[static_cast<std::size_t>(best)];
      const Price price = price_of(best);
      std::uint32_t i = l.head;
      do {
        Node& o = nodes_[i];
        const Qty q = std::min(left, o.qty);
        const bool done = q == o.qty;
        out.push_back({o.id, taker, price, q, Taker, done});
        left -= q;
        l.qty -= q;
        if (!done) {
          o.qty -= q;
          o.prev = 0;  // it may have moved up to the front just now
          return 0;    // the maker outlasted the taker
        }
        const std::uint32_t next = o.next;
        erase_slot(slot_of(i));
        free_node(i);
        l.head = next;
        i = next;
      } while (i != 0 && left > 0);
      if (i != 0) {
        nodes_[i].prev = 0;
        return 0;
      }
      l.tail = 0;
      level_emptied(other(Taker), best);
    }
    return left;
  }

  // ---- non-empty levels ----
  void set_bit(std::int32_t lv) {
    std::size_t i = static_cast<std::size_t>(lv);
    for (int k = 0; k < layers_; ++k, i >>= 6) {
      std::uint64_t& w = bits_[layer_[k] + (i >> 6)];
      const bool summarised = w != 0;
      w |= std::uint64_t{1} << (i & 63);
      if (summarised) return;
    }
  }
  void clear_bit(std::int32_t lv) {
    std::size_t i = static_cast<std::size_t>(lv);
    for (int k = 0; k < layers_; ++k, i >>= 6) {
      std::uint64_t& w = bits_[layer_[k] + (i >> 6)];
      w &= ~(std::uint64_t{1} << (i & 63));
      if (w != 0) return;
    }
  }
  // Nearest non-empty level above lv, or n_.
  std::int32_t next_above(std::int32_t lv) const {
    std::size_t i = static_cast<std::size_t>(lv);
    for (int k = 0; k < layers_; ++k, i >>= 6) {
      std::uint64_t w = bits_[layer_[k] + (i >> 6)] & (~std::uint64_t{1} << (i & 63));  // shift by 63 leaves 0
      if (w == 0) continue;
      i = (i & ~std::size_t{63}) + static_cast<std::size_t>(std::countr_zero(w));
      while (k-- > 0) i = i * 64 + static_cast<std::size_t>(std::countr_zero(bits_[layer_[k] + i]));
      return static_cast<std::int32_t>(i);
    }
    return n_;
  }
  // Nearest non-empty level below lv, or -1.
  std::int32_t next_below(std::int32_t lv) const {
    std::size_t i = static_cast<std::size_t>(lv);
    for (int k = 0; k < layers_; ++k, i >>= 6) {
      std::uint64_t w = bits_[layer_[k] + (i >> 6)] & ((std::uint64_t{1} << (i & 63)) - 1);
      if (w == 0) continue;
      i = (i & ~std::size_t{63}) + static_cast<std::size_t>(std::bit_width(w) - 1);
      while (k-- > 0) i = i * 64 + static_cast<std::size_t>(std::bit_width(bits_[layer_[k] + i]) - 1);
      return static_cast<std::int32_t>(i);
    }
    return -1;
  }
  // Everything below the best bid is a bid and everything above the best ask is an ask, so one bitmap is enough.
  void level_emptied(Side side, std::int32_t lv) {
    clear_bit(lv);
    if (side == Side::Buy) {
      if (lv == best_bid_) best_bid_ = next_below(lv);
    } else {
      if (lv == best_ask_) best_ask_ = next_above(lv);
    }
  }
  template <Side S>
  std::int32_t drop_level(std::int32_t lv, bool table_wiped) {
    Level& l = levels_[static_cast<std::size_t>(lv)];
    if (!table_wiped)
      for (std::uint32_t i = l.head; i != 0; i = nodes_[i].next) slots_[slot_of(i)] = 0;
    l = {};
    clear_bit(lv);
    return S == Side::Buy ? next_below(lv) : next_above(lv);
  }

  // ---- id table ----
  static std::uint32_t hash(OrderId id) {  // folded 64x64 multiply: every bit of the id reaches the top bits
    const unsigned __int128 m = static_cast<unsigned __int128>(id ^ 0x9E3779B97F4A7C15u) * 0xD6E8FEB86659FD93u;
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(m) ^ static_cast<std::uint64_t>(m >> 64)) >> 32);
  }
  std::size_t home(std::uint32_t tag) const { return tag >> shift_; }
  // The slot holding this id, or the free slot where it would go.
  std::size_t probe(OrderId id, std::uint32_t tag) const {
    const std::size_t mask = slots_.size() - 1;
    std::size_t i = home(tag);
    for (;; i = (i + 1) & mask) {
      const std::uint64_t s = slots_[i];
      if (s == 0 || (s >> 32 == tag && nodes_[static_cast<std::uint32_t>(s)].id == id)) return i;
    }
  }
  std::uint32_t find(OrderId id) const { return static_cast<std::uint32_t>(slots_[probe(id, hash(id))]); }
  // The slot of a resting node. Steps over free slots, so clear() may empty them in any order.
  std::size_t slot_of(std::uint32_t node) const {
    const std::size_t mask = slots_.size() - 1;
    std::size_t i = home(nodes_[node].tag);
    while (static_cast<std::uint32_t>(slots_[i]) != node) i = (i + 1) & mask;
    return i;
  }
  void erase_slot(std::size_t hole) {
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t j = (hole + 1) & mask;; j = (j + 1) & mask) {
      const std::uint64_t s = slots_[j];
      if (s == 0) break;
      const std::size_t h = home(static_cast<std::uint32_t>(s >> 32));
      if (((j - h) & mask) >= ((j - hole) & mask)) {  // its probe path passes through the hole
        slots_[hole] = s;
        hole = j;
      }
    }
    slots_[hole] = 0;
  }
};

}  // namespace exrl
