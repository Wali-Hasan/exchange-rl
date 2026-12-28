#pragma once
// Reference order book: slow, short, and written to be obviously right.
// The fast Book in book.hpp must behave exactly like this one, fill for fill. Owned by the lead.
//
// Semantics both books share:
//  - Price-time priority. A trade prints at the resting (maker) order's price.
//  - add_limit matches while the incoming price crosses, then rests what is left. Returns the quantity filled.
//  - add_market matches until filled or the other side is empty. The rest is dropped. Returns the quantity filled.
//  - Fills are appended to `out` in the order they happen. `out` is never cleared here.
//  - Orders are rejected (return -1, no state change) if qty <= 0, the price is outside [min_price, max_price],
//    or the id is already resting.
//  - cancel returns false if the id is not resting. reduce lowers the open quantity and keeps queue position:
//    it returns false if the id is not resting or new_qty is not in [1, open quantity].
#include <algorithm>
#include <list>
#include "exrl/types.hpp"

namespace exrl {

class NaiveBook {
 public:
  NaiveBook(Price min_price, Price max_price, std::size_t /*max_orders*/ = 0) : lo_(min_price), hi_(max_price) {}

  Qty add_limit(OrderId id, Side side, Price price, Qty qty, Fills& out) {
    if (qty <= 0 || price < lo_ || price > hi_ || find(id) != orders_.end()) return -1;
    Qty left = match(id, side, qty, out, [&](Price p) { return side == Side::Buy ? p <= price : p >= price; });
    if (left > 0) orders_.push_back({id, side, price, left});
    return qty - left;
  }
  Qty add_market(OrderId id, Side side, Qty qty, Fills& out) {
    if (qty <= 0) return -1;
    return qty - match(id, side, qty, out, [](Price) { return true; });
  }
  bool cancel(OrderId id) {
    auto it = find(id);
    if (it == orders_.end()) return false;
    orders_.erase(it);
    return true;
  }
  bool reduce(OrderId id, Qty new_qty) {
    auto it = find(id);
    if (it == orders_.end() || new_qty < 1 || new_qty > it->qty) return false;
    it->qty = new_qty;
    return true;
  }
  Price best_bid() const { auto it = best(Side::Buy); return it == orders_.end() ? kNoBid : it->price; }
  Price best_ask() const { auto it = best(Side::Sell); return it == orders_.end() ? kNoAsk : it->price; }
  Qty depth(Side side, Price price) const {
    Qty q = 0;
    for (auto& o : orders_) if (o.side == side && o.price == price) q += o.qty;
    return q;
  }
  Qty open_qty(OrderId id) const {  // 0 if not resting
    for (auto& o : orders_) if (o.id == id) return o.qty;
    return 0;
  }
  Qty qty_ahead(OrderId id) const {  // quantity in front of this order at its price, -1 if not resting
    auto it = find(id);
    if (it == orders_.end()) return -1;
    Qty q = 0;
    for (auto j = orders_.begin(); j != it; ++j) if (j->side == it->side && j->price == it->price) q += j->qty;
    return q;
  }
  std::size_t size() const { return orders_.size(); }
  void clear() { orders_.clear(); }

 private:
  struct Order { OrderId id; Side side; Price price; Qty qty; };
  std::list<Order> orders_;  // in arrival order
  Price lo_, hi_;

  std::list<Order>::iterator find(OrderId id) {
    return std::find_if(orders_.begin(), orders_.end(), [&](const Order& o) { return o.id == id; });
  }
  std::list<Order>::const_iterator find(OrderId id) const {
    return std::find_if(orders_.begin(), orders_.end(), [&](const Order& o) { return o.id == id; });
  }
  // Earliest order at the best price of a side.
  std::list<Order>::const_iterator best(Side s) const {
    auto b = orders_.end();
    for (auto it = orders_.begin(); it != orders_.end(); ++it) {
      if (it->side != s) continue;
      if (b == orders_.end() || (s == Side::Buy ? it->price > b->price : it->price < b->price)) b = it;
    }
    return b;
  }
  template <class Crosses>
  Qty match(OrderId taker, Side side, Qty left, Fills& out, Crosses crosses) {
    while (left > 0) {
      auto c = best(other(side));
      if (c == orders_.end() || !crosses(c->price)) break;
      auto it = find(c->id);
      Qty q = std::min(left, it->qty);
      left -= q;
      it->qty -= q;
      out.push_back({it->id, taker, it->price, q, side, it->qty == 0});
      if (it->qty == 0) orders_.erase(it);
    }
    return left;
  }
};

}  // namespace exrl
