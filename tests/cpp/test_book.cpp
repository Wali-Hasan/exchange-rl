// Tests for Book: hand-written cases for each rule, a no-allocation check, then random order flow through Book and
// NaiveBook side by side. Every return value and every fill must match, and the full state at intervals.
//
//   test_book            about 10 million random operations (the ctest run)
//   test_book 20         the same, 20 times longer, with new seeds
//   test_book 1 deep     one flow shape only
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>
#include "exrl/book.hpp"
#include "exrl/naive_book.hpp"

using namespace exrl;

// ---- allocation counter ----
static std::size_t g_allocs = 0;
void* operator new(std::size_t n) {
  ++g_allocs;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static std::string g_where;
[[noreturn]] static void fail(int line, const char* what) {
  std::printf("FAILED %s:%d: %s\n  %s\n", "test_book.cpp", line, what, g_where.c_str());
  std::exit(1);
}
#define CHECK(x) do { if (!(x)) fail(__LINE__, #x); } while (0)

// ---- internal links of Book ----
namespace exrl {
struct BookInspector {
  static std::uint32_t hash(OrderId id) { return Book::hash(id); }
  static std::size_t slots(const Book& b) { return b.slots_.size(); }
  static void check(const Book& b) {
    std::size_t orders = 0, used_slots = 0;
    std::vector<bool> on(static_cast<std::size_t>(b.n_));
    for (std::int32_t lv = 0; lv < b.n_; ++lv) {
      const auto& l = b.levels_[static_cast<std::size_t>(lv)];
      CHECK((l.head == 0) == (l.tail == 0));
      if (l.head == 0) { CHECK(l.qty == 0); continue; }
      on[static_cast<std::size_t>(lv)] = true;
      const Side side = b.nodes_[l.head].side;
      CHECK(side == Side::Buy ? lv <= b.best_bid_ : lv >= b.best_ask_);
      std::int64_t q = 0;
      std::uint32_t prev = 0;
      for (std::uint32_t i = l.head; i != 0; prev = i, i = b.nodes_[i].next) {
        const auto& o = b.nodes_[i];
        CHECK(o.prev == prev && o.level == lv && o.side == side && o.qty > 0 && o.tag == Book::hash(o.id));
        CHECK(b.find(o.id) == i);
        q += o.qty;
        ++orders;
      }
      CHECK(prev == l.tail && q == l.qty);
    }
    CHECK(orders == b.size_ && orders <= b.cap_);
    for (auto s : b.slots_) used_slots += s != 0;
    CHECK(used_slots == orders);
    CHECK(b.best_bid_ < b.best_ask_);
    CHECK(b.best_bid_ == -1 || on[static_cast<std::size_t>(b.best_bid_)]);
    CHECK(b.best_ask_ == b.n_ || on[static_cast<std::size_t>(b.best_ask_)]);
    // Every bitmap layer says exactly which words (or levels) below it are non-empty.
    for (int k = 0; k < b.layers_; ++k) {
      std::vector<bool> up((on.size() + 63) / 64);
      for (std::size_t i = 0; i < up.size() * 64; ++i) {
        const bool bit = b.bits_[b.layer_[k] + i / 64] >> (i % 64) & 1;
        CHECK(bit == (i < on.size() && on[i]));
        if (bit) up[i / 64] = true;
      }
      on = up;
    }
    // Free list plus resting orders account for every node handed out.
    std::size_t freed = 0;
    for (std::uint32_t i = b.free_; i != 0; i = b.nodes_[i].next) CHECK(++freed <= b.used_);
    CHECK(freed + orders == b.used_);
  }
};
}  // namespace exrl

// ---- hand-written cases, run on both books ----
template <class B>
static void rules() {
  const Side Bu = Side::Buy, Se = Side::Sell;
  Fills f;
  {  // empty book
    B b(0, 100, 16);
    CHECK(b.best_bid() == kNoBid && b.best_ask() == kNoAsk && b.size() == 0);
    CHECK(b.add_market(1, Bu, 5, f) == 0 && b.add_market(1, Se, 5, f) == 0 && f.empty() && b.size() == 0);
    CHECK(!b.cancel(1) && !b.reduce(1, 1) && b.open_qty(1) == 0 && b.qty_ahead(1) == -1 && b.depth(Bu, 50) == 0);
  }
  {  // time priority inside a price, price priority across prices, trades print at the maker's price
    B b(0, 100, 16);
    CHECK(b.add_limit(1, Se, 52, 5, f) == 0);
    CHECK(b.add_limit(2, Se, 51, 5, f) == 0);
    CHECK(b.add_limit(3, Se, 51, 5, f) == 0);
    CHECK(b.best_ask() == 51 && b.depth(Se, 51) == 10 && b.depth(Bu, 51) == 0 && b.qty_ahead(3) == 5);
    CHECK(b.add_limit(4, Bu, 60, 12, f) == 12);
    CHECK((f == Fills{{2, 4, 51, 5, Bu, true}, {3, 4, 51, 5, Bu, true}, {1, 4, 52, 2, Bu, false}}));
    CHECK(b.size() == 1 && b.open_qty(1) == 3 && b.open_qty(4) == 0 && b.best_bid() == kNoBid && b.best_ask() == 52);
    f.clear();
  }
  {  // a limit stops at its price and rests what is left, fills are appended after what was in the vector
    B b(0, 100, 16);
    b.add_limit(1, Bu, 50, 4, f);
    b.add_limit(2, Bu, 48, 4, f);
    CHECK(f.empty());
    f.push_back({9, 9, 9, 9, Bu, false});
    CHECK(b.add_limit(3, Se, 49, 10, f) == 4);
    CHECK((f == Fills{{9, 9, 9, 9, Bu, false}, {1, 3, 50, 4, Se, true}}));
    CHECK(b.best_bid() == 48 && b.best_ask() == 49 && b.open_qty(3) == 6 && b.depth(Se, 49) == 6);
    CHECK(b.add_limit(4, Bu, 49, 6, f) == 6 && b.best_ask() == kNoAsk);  // same price crosses, exact fill
    f.clear();
  }
  {  // market orders drop the rest and never rest
    B b(0, 100, 16);
    b.add_limit(1, Se, 0, 3, f);
    b.add_limit(2, Se, 100, 3, f);
    CHECK(b.add_market(3, Bu, 10, f) == 6 && f.size() == 2 && f[1].price == 100 && b.size() == 0);
    b.add_limit(4, Bu, 100, 3, f);
    b.add_limit(5, Bu, 0, 3, f);
    CHECK(b.add_market(6, Se, 10, f) == 6 && f.size() == 4 && f[3].price == 0 && b.size() == 0 && b.open_qty(6) == 0);
    f.clear();
  }
  {  // rejects change nothing
    B b(10, 20, 16);
    b.add_limit(1, Bu, 15, 5, f);
    b.add_limit(2, Se, 17, 5, f);
    CHECK(b.add_limit(3, Bu, 17, 0, f) == -1 && b.add_limit(3, Bu, 17, -4, f) == -1);
    CHECK(b.add_limit(3, Bu, 9, 1, f) == -1 && b.add_limit(3, Bu, 21, 1, f) == -1 && b.add_limit(3, Se, 9, 1, f) == -1);
    CHECK(b.add_limit(3, Bu, INT_MAX, 1, f) == -1 && b.add_limit(3, Se, INT_MIN, 1, f) == -1);
    CHECK(b.add_limit(1, Bu, 17, 5, f) == -1 && b.add_limit(2, Bu, 17, 5, f) == -1);  // id resting, though it crosses
    CHECK(b.add_market(3, Bu, 0, f) == -1 && b.add_market(3, Se, -1, f) == -1);
    CHECK(f.empty() && b.size() == 2 && b.open_qty(1) == 5 && b.open_qty(2) == 5);
    CHECK(b.depth(Bu, 9) == 0 && b.depth(Se, 21) == 0 && b.depth(Bu, INT_MIN) == 0 && b.depth(Se, INT_MAX) == 0);
    CHECK(b.add_limit(3, Bu, 10, 1, f) == 0 && b.add_limit(4, Se, 20, 1, f) == 0);  // the limits themselves are fine
    CHECK(b.add_market(1, Bu, 2, f) == 2 && f.back().maker == 2 && f.back().taker == 1);  // market ids are not checked
    f.clear();
  }
  {  // cancel from the front, middle and back of a queue, and the best price moves
    B b(0, 1000, 16);
    for (OrderId i = 1; i <= 5; ++i) b.add_limit(i, Bu, 500, static_cast<Qty>(i), f);
    b.add_limit(6, Bu, 3, 1, f);
    CHECK(b.cancel(3) && !b.cancel(3) && b.qty_ahead(5) == 7 && b.cancel(1) && b.cancel(5) && b.depth(Bu, 500) == 6);
    CHECK(b.add_limit(1, Bu, 500, 9, f) == 0 && b.qty_ahead(1) == 6);  // a reused id goes to the back
    CHECK(b.cancel(2) && b.qty_ahead(4) == 0 && b.cancel(4) && b.cancel(1) && b.best_bid() == 3);
    CHECK(b.cancel(6) && b.best_bid() == kNoBid && b.size() == 0);
  }
  {  // reduce keeps the place in the queue and its limits are [1, open quantity]
    B b(0, 100, 16);
    b.add_limit(1, Se, 50, 5, f);
    b.add_limit(2, Se, 50, 5, f);
    CHECK(!b.reduce(1, 0) && !b.reduce(1, 6) && !b.reduce(1, -1) && !b.reduce(7, 1) && b.depth(Se, 50) == 10);
    CHECK(b.reduce(1, 5) && b.reduce(1, 2) && !b.reduce(1, 3) && b.depth(Se, 50) == 7 && b.qty_ahead(2) == 2);
    CHECK(b.add_market(3, Bu, 3, f) == 3 && (f == Fills{{1, 3, 50, 2, Bu, true}, {2, 3, 50, 1, Bu, false}}));
    f.clear();
  }
  {  // partly filled maker keeps its place
    B b(0, 100, 16);
    b.add_limit(1, Bu, 50, 5, f);
    b.add_limit(2, Bu, 50, 5, f);
    b.add_market(3, Se, 2, f);
    CHECK(b.open_qty(1) == 3 && b.qty_ahead(2) == 3 && b.qty_ahead(1) == 0 && !f.back().maker_done);
    b.add_market(4, Se, 3, f);
    CHECK(f.back().maker == 1 && f.back().maker_done && b.qty_ahead(2) == 0);
    b.add_limit(5, Bu, 50, 5, f);
    b.add_market(6, Se, 7, f);  // finishes 2 and starts on 5 in one go
    CHECK(b.qty_ahead(5) == 0 && b.open_qty(5) == 3 && b.cancel(5) && b.best_bid() == kNoBid && b.size() == 0);
    f.clear();
  }
  {  // clear, and ids can come back after it
    B b(0, 100, 16);
    for (int round = 0; round < 3; ++round) {
      b.add_limit(1, Bu, 40, 5, f);
      b.add_limit(2, Se, 60, 5, f);
      CHECK(b.size() == 2 && b.best_bid() == 40 && b.best_ask() == 60);
      b.clear();
      CHECK(b.size() == 0 && b.best_bid() == kNoBid && b.best_ask() == kNoAsk && b.open_qty(1) == 0 && b.depth(Bu, 40) == 0);
    }
    b.clear();
  }
  {  // odd ids, and prices at the ends of the type
    B lo(INT_MIN, INT_MIN + 3, 16), hi(INT_MAX - 3, INT_MAX, 16);
    for (OrderId id : {OrderId{0}, ~OrderId{0}, OrderId{1} << 63}) {
      CHECK(lo.add_limit(id, Bu, INT_MIN + 1, 1, f) == 0 && lo.open_qty(id) == 1);
      CHECK(hi.add_limit(id, Se, INT_MAX - 1, INT_MAX, f) == 0 && hi.open_qty(id) == INT_MAX);
      CHECK(hi.add_market(5, Bu, INT_MAX, f) == INT_MAX && hi.size() == 0);
    }
    CHECK(lo.best_bid() == INT_MIN + 1 && lo.size() == 3 && lo.depth(Bu, INT_MIN + 1) == 3);
    f.clear();
  }
  {  // a range with nothing in it rejects every limit order
    B b(5, 4, 16);
    CHECK(b.add_limit(1, Bu, 5, 1, f) == -1 && b.add_limit(1, Se, 4, 1, f) == -1 && b.size() == 0);
    CHECK(b.best_bid() == kNoBid && b.best_ask() == kNoAsk && b.add_market(1, Bu, 1, f) == 0);
  }
}

static void book_only() {
  Fills f;
  {  // a full fixed book rejects only orders that would have to rest without trading
    Book b(0, 100, 2);
    CHECK(b.add_limit(1, Side::Buy, 50, 5, f) == 0 && b.add_limit(2, Side::Sell, 60, 5, f) == 0);
    CHECK(b.add_limit(3, Side::Buy, 55, 1, f) == -1 && b.size() == 2 && b.best_bid() == 50 && b.open_qty(3) == 0);
    CHECK(b.add_limit(3, Side::Buy, 60, 2, f) == 2 && b.size() == 2);   // trades, nothing left to rest
    CHECK(b.add_limit(3, Side::Buy, 60, 10, f) == 3 && b.size() == 2);  // takes out 2, which makes room for 3
    CHECK(b.open_qty(3) == 7 && b.best_bid() == 60 && b.add_limit(4, Side::Sell, 70, 1, f) == -1);
    CHECK(b.cancel(1) && b.add_limit(4, Side::Sell, 70, 1, f) == 0);
    BookInspector::check(b);
  }
  {  // no limit by default
    Book b(0, 100);
    for (OrderId i = 0; i < 10000; ++i) CHECK(b.add_limit(i, Side::Buy, static_cast<Price>(i % 101), 1, f) == 0);
    CHECK(b.size() == 10000);
    BookInspector::check(b);
    Book c = b;  // copies are independent
    b.clear();
    BookInspector::check(b);
    BookInspector::check(c);
    CHECK(b.size() == 0 && c.size() == 10000 && c.best_bid() == 100);
  }
  {  // two different ids with the same 32-bit tag must not be mixed up
    std::unordered_map<std::uint32_t, OrderId> seen;
    int pairs = 0;
    std::uint64_t state = 1;
    for (int k = 0; k < 400000; ++k) {
      state = state * 6364136223846793005u + 1442695040888963407u;
      const OrderId id = state ^ state >> 29;
      auto [it, fresh] = seen.emplace(BookInspector::hash(id), id);
      if (fresh) continue;
      ++pairs;
      Book b(0, 100, 16);
      b.add_limit(it->second, Side::Buy, 10, 1, f);
      CHECK(b.open_qty(id) == 0 && !b.cancel(id) && b.add_limit(id, Side::Buy, 11, 2, f) == 0);
      CHECK(b.open_qty(it->second) == 1 && b.open_qty(id) == 2 && b.cancel(it->second) && b.open_qty(id) == 2);
      BookInspector::check(b);
    }
    // 18 pairs expected from a random hash. None would leave this untested, many would mean a poor hash.
    CHECK(pairs > 0 && pairs < 100);
  }
  {  // too large a price range is an error, not a hang
    bool threw = false;
    try { Book b(INT_MIN, INT_MAX, 16); } catch (const std::length_error&) { threw = true; }
    CHECK(threw);
  }
}

// ---- random flow ----
struct Rng {  // splitmix64
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
  }
  std::int64_t in(std::int64_t a, std::int64_t b) {  // both ends included
    return a + static_cast<std::int64_t>(next() % static_cast<std::uint64_t>(b - a + 1));
  }
  bool pct(int p) { return in(0, 99) < p; }
};

enum class Ids { Sequential, Random, Pool, HighBits, SameHome };
struct Shape {
  const char* name;
  int ops;            // per seed
  int seeds;
  Price lo, hi;
  int width;          // limit prices are within this of a wandering centre. 0: anywhere in the range, ends favoured
  int target;         // resting orders the flow aims for
  int cross;          // percent of limit orders priced on either side of the centre. The others stay on their own side
  int market, reduce; // percent of operations. The rest is split between adds and cancels to hold the target
  int bad;            // percent of operations made invalid on purpose
  Qty max_qty;
  Ids ids;
  int clear_every;    // average gap between clear() calls
  int state_every;    // gap between full state comparisons
  int cap;            // max_orders of a fixed book that is meant to fill up. 0: alternate growing and roomy fixed
};
static const Shape kShapes[] = {
    {"thin", 60000, 18, 0, 199, 6, 12, 25, 10, 5, 1, 20, Ids::Sequential, 400, 97, 0},
    {"deep", 50000, 9, 0, 2047, 30, 500, 8, 5, 5, 1, 100, Ids::Sequential, 20000, 2500, 0},
    {"crossing", 70000, 15, -500, 500, 4, 40, 45, 15, 3, 1, 200, Ids::Random, 5000, 301, 0},
    {"cancel_heavy", 70000, 15, 0, 1023, 40, 60, 10, 2, 20, 1, 50, Ids::HighBits, 3000, 301, 0},
    {"single_price", 60000, 12, 7, 7, 1, 25, 100, 10, 5, 1, 30, Ids::Sequential, 2000, 211, 0},
    {"price_limits", 60000, 12, INT_MIN, INT_MIN + 69, 0, 25, 25, 8, 5, 15, 30, Ids::Random, 2000, 211, 0},
    {"price_top", 60000, 12, INT_MAX - 64, INT_MAX, 0, 25, 25, 8, 5, 15, 30, Ids::Random, 2000, 211, 0},
    {"id_reuse", 70000, 15, 0, 127, 10, 30, 25, 15, 5, 2, 20, Ids::Pool, 2000, 211, 0},
    {"rejects", 60000, 12, 0, 99, 5, 30, 20, 10, 10, 50, 20, Ids::Pool, 2000, 211, 0},
    {"sparse", 60000, 12, 0, 299999, 0, 20, 15, 8, 3, 1, 20, Ids::Random, 1000, 2003, 0},
    {"full", 70000, 15, 0, 255, 30, 40, 8, 10, 5, 1, 20, Ids::Sequential, 2000, 211, 24},
    {"same_home", 60000, 12, 0, 255, 8, 60, 12, 10, 5, 1, 20, Ids::SameHome, 2000, 211, 0},
};

struct Tally { long ops = 0, fills = 0, rejects = 0, full_rejects = 0, misses = 0, clears = 0, states = 0, resting = 0, most = 0; };

static void compare_state(const Book& b, const NaiveBook& n, const Shape& s, const std::vector<OrderId>& ids, Rng& r) {
  BookInspector::check(b);
  const std::int64_t range = std::int64_t{s.hi} - s.lo + 1;
  const std::int64_t step = std::max<std::int64_t>(range / 4096, 1);
  for (Side side : {Side::Buy, Side::Sell})
    for (std::int64_t p = std::int64_t{s.lo} + r.in(0, step - 1); p <= s.hi; p += step)
      CHECK(b.depth(side, static_cast<Price>(p)) == n.depth(side, static_cast<Price>(p)));
  std::size_t live = 0;
  for (OrderId id : ids) {
    const Qty q = n.open_qty(id);
    live += q > 0;
    CHECK(b.open_qty(id) == q && b.qty_ahead(id) == n.qty_ahead(id));
  }
  CHECK(live == n.size());  // `ids` holds every resting id once, so every resting order was compared
}

static void differential(const Shape& s, std::uint64_t seed, int ops, const std::vector<OrderId>& same_home, Tally& t) {
  Rng r{seed * 1000003 + 17};
  const std::size_t cap = s.cap ? static_cast<std::size_t>(s.cap) : seed % 2 ? 0 : 4096;
  Book b(s.lo, s.hi, cap);
  NaiveBook n(s.lo, s.hi, cap);
  std::vector<OrderId> ids;  // may hold ids that have left, each id at most once
  Fills fb, fn;
  OrderId next_id = 1;
  double centre = (static_cast<double>(s.lo) + s.hi) / 2;
  bool filling = true;  // drifts between a full and a near-empty book so both ends get visited

  auto forget_dead = [&] { std::erase_if(ids, [&](OrderId id) { return n.open_qty(id) == 0; }); };
  auto new_id = [&]() -> OrderId {
    switch (s.ids) {
      case Ids::Sequential: return next_id++;
      case Ids::Random: return r.next();
      case Ids::Pool: return static_cast<OrderId>(r.in(0, 4 * s.target));
      case Ids::HighBits: return next_id++ << 44;
      case Ids::SameHome: return same_home[static_cast<std::size_t>(r.in(0, static_cast<std::int64_t>(same_home.size()) - 1))];
    }
    return 0;
  };
  auto some_id = [&]() -> OrderId {  // mostly resting, sometimes gone or never seen
    return ids.empty() || r.pct(3) ? new_id() : ids[static_cast<std::size_t>(r.in(0, static_cast<std::int64_t>(ids.size()) - 1))];
  };
  auto price = [&](Side side) -> std::int64_t {
    const bool own_side = !r.pct(s.cross);
    if (s.width == 0) {
      const std::int64_t k = r.in(0, 9), mid = (std::int64_t{s.lo} + s.hi) / 2;
      if (own_side) return side == Side::Buy ? (k < 2 ? s.lo : r.in(s.lo, mid)) : (k < 2 ? s.hi : r.in(mid + 1, s.hi));
      return k < 2 ? s.lo : k < 4 ? s.hi : r.in(s.lo, s.hi);
    }
    centre = std::clamp(centre + static_cast<double>(r.in(-1, 1)) * 0.3, static_cast<double>(s.lo), static_cast<double>(s.hi));
    std::int64_t d = r.in(-s.width, s.width);
    if (own_side) d = side == Side::Buy ? -std::abs(d) : std::abs(d) + 1;
    return std::clamp<std::int64_t>(static_cast<std::int64_t>(centre) + d, s.lo, s.hi);
  };

  for (int op = 0; op < ops; ++op) {
    g_where = std::string("shape ") + s.name + ", seed " + std::to_string(seed) + ", op " + std::to_string(op);
    ++t.ops;
    const Fill mark{static_cast<OrderId>(op), 0, 0, 0, Side::Buy, false};
    fb.assign(1, mark);
    fn.assign(1, mark);
    if (r.in(1, s.clear_every) == 1) {
      b.clear();
      n.clear();
      ids.clear();
      ++t.clears;
      BookInspector::check(b);
    }
    if (n.size() * 10 > static_cast<std::size_t>(s.target) * 13) filling = false;
    if (n.size() * 10 < static_cast<std::size_t>(s.target) * 3) filling = true;

    // At a single price every order trades with the other side, so take turns at which side is heavy to build queues.
    const Side side = r.pct(s.cross == 100 ? (op / 200 % 2 ? 93 : 7) : 50) ? Side::Buy : Side::Sell;
    const Qty qty = static_cast<Qty>(r.in(1, s.max_qty));
    const std::int64_t kind = r.in(0, 99);
    if (r.pct(s.bad)) {
      const OrderId id = r.pct(50) ? some_id() : new_id();
      const Qty bad_qty = r.pct(50) ? 0 : r.pct(50) ? -qty : INT_MIN;
      std::int64_t p = price(side);
      Qty rb = 0, rn = 0;
      switch (r.in(0, 4)) {
        case 0: rb = b.add_limit(id, side, static_cast<Price>(p), bad_qty, fb); rn = n.add_limit(id, side, static_cast<Price>(p), bad_qty, fn); break;
        case 1: rb = b.add_market(id, side, bad_qty, fb); rn = n.add_market(id, side, bad_qty, fn); break;
        case 2: {  // just outside the range, or as far out as the type goes
          p = r.pct(50) ? std::int64_t{s.lo} - 1 : std::int64_t{s.hi} + 1;
          if (r.pct(30) || p < INT_MIN || p > INT_MAX) p = s.lo == INT_MIN ? INT_MAX : INT_MIN;
          rb = b.add_limit(new_id(), side, static_cast<Price>(p), qty, fb);
          rn = -1;
          break;
        }
        case 3: {  // an id that is resting, at a price that may cross
          if (n.open_qty(id) == 0) break;
          rb = b.add_limit(id, side, static_cast<Price>(p), qty, fb);
          rn = n.add_limit(id, side, static_cast<Price>(p), qty, fn);
          CHECK(rn == -1);
          break;
        }
        case 4: rb = b.reduce(id, bad_qty); rn = n.reduce(id, bad_qty); break;
      }
      CHECK(rb == rn);
      t.rejects += rn == -1;
    } else if (kind < s.market) {
      const OrderId id = new_id();
      const Qty rb = b.add_market(id, side, qty, fb), rn = n.add_market(id, side, qty, fn);
      CHECK(rb == rn);
    } else if (kind < s.market + s.reduce) {
      const OrderId id = some_id();
      const Qty open = n.open_qty(id), to = static_cast<Qty>(r.in(1, std::int64_t{open} + 1));
      const bool rb = b.reduce(id, to), rn = n.reduce(id, to);
      CHECK(rb == rn);
      t.misses += !rn;
    } else if (r.pct(filling ? 70 : 35)) {
      const OrderId id = new_id();
      const Price p = static_cast<Price>(price(side));
      Qty rn;
      const bool crosses = side == Side::Buy ? n.best_ask() != kNoAsk && n.best_ask() <= p
                                             : n.best_bid() != kNoBid && n.best_bid() >= p;
      if (s.cap && n.size() == cap && !crosses && n.open_qty(id) == 0) {
        rn = -1;  // the one rule NaiveBook does not have
        ++t.full_rejects;
      } else {
        const bool was_resting = n.open_qty(id) > 0;
        rn = n.add_limit(id, side, p, qty, fn);
        CHECK(!was_resting || rn == -1);
        if (rn >= 0 && rn < qty && std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        t.rejects += rn == -1;
      }
      CHECK(b.add_limit(id, side, p, qty, fb) == rn);
    } else {
      const OrderId id = some_id();
      const bool rb = b.cancel(id), rn = n.cancel(id);
      CHECK(rb == rn);
      t.misses += !rn;
    }

    CHECK(fb == fn);
    t.resting += static_cast<long>(n.size());
    t.most = std::max(t.most, static_cast<long>(n.size()));
    t.fills += static_cast<long>(fn.size()) - 1;
    CHECK(b.size() == n.size() && b.best_bid() == n.best_bid() && b.best_ask() == n.best_ask());
    const OrderId q = some_id();
    CHECK(b.open_qty(q) == n.open_qty(q) && b.qty_ahead(q) == n.qty_ahead(q));
    if (ids.size() > n.size() + n.size() / 4 + 4) forget_dead();
    if (op % s.state_every == 0 || op == ops - 1) {
      compare_state(b, n, s, ids, r);
      ++t.states;
    }
  }
}

// ---- the hot path does not allocate ----
static void no_allocation() {
  std::size_t before = g_allocs;
  Book growing(0, 100);
  CHECK(g_allocs > before);  // the counter works
  Book b(0, 4095, 512);
  Fills f;
  f.reserve(4096);
  Rng r{5};
  long rejected_full = 0, fills = 0;
  before = g_allocs;
  for (int op = 0; op < 2000000; ++op) {
    f.clear();
    const OrderId id = static_cast<OrderId>(r.in(0, 3000)) * 0x100000001u;
    const Side side = r.pct(50) ? Side::Buy : Side::Sell;
    const std::int64_t k = r.in(0, 99);
    if (k < 60) {
      const Price p = static_cast<Price>(2048 + (side == Side::Buy ? -1 : 1) * r.in(-3, 300));
      const bool full = b.size() == 512;
      const Qty got = b.add_limit(id, side, p, static_cast<Qty>(r.in(1, 50)), f);
      rejected_full += full && got == -1;
    } else if (k < 85) {
      b.cancel(id);
    } else if (k < 90) {
      b.reduce(id, 1);
    } else {
      b.add_market(id, side, static_cast<Qty>(r.in(1, 200)), f);
    }
    fills += static_cast<long>(f.size());
    if (r.in(1, 20000) == 1) b.clear();
  }
  CHECK(g_allocs == before);
  CHECK(rejected_full > 0 && fills > 0);
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const char* only = argc > 2 ? argv[2] : nullptr;
  if (scale <= 0) {
    std::printf("usage: test_book [length, default 1] [shape]\n");
    return 2;
  }
  g_where = "hand-written cases, NaiveBook";
  rules<NaiveBook>();
  g_where = "hand-written cases, Book";
  rules<Book>();
  book_only();

  // Ids that all want the same 1/1024 of the table, so probe runs get long and wrap around the end of it.
  std::vector<OrderId> same_home;
  for (OrderId id = 1; same_home.size() < 240; ++id)
    if (BookInspector::hash(id) >> 22 == 1023) same_home.push_back(id);

  long total = 0;
  bool ran = false;
  for (const Shape& s : kShapes) {
    if (only && std::strcmp(only, s.name) != 0) continue;
    ran = true;
    Tally t;
    const int seeds = std::max(1, static_cast<int>(s.seeds * scale));
    for (int k = 0; k < seeds; ++k) differential(s, static_cast<std::uint64_t>(k + 1), s.ops, same_home, t);
    std::printf("%-13s %8ld ops, resting mean %4ld max %4ld  %7ld fills  %8ld rejects  %7ld full  %7ld misses  %6ld clears  %6ld states\n", s.name,
                t.ops, t.resting / t.ops, t.most, t.fills, t.rejects, t.full_rejects, t.misses, t.clears, t.states);
    CHECK(t.fills > 0);
    CHECK(!s.cap || t.full_rejects > 0);
    total += t.ops;
  }
  if (!ran) {
    std::printf("no such shape\n");
    return 2;
  }
  g_where = "allocation check";
  no_allocation();
  std::printf("ok: Book and NaiveBook agree on %ld operations\n", total);
}
