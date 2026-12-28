#pragma once
// Market making against a full order book with synthetic flow. Prices are in ticks, one step is one unit of time.
//
// The market. A hidden fair value sits still until news moves it: a jump, uniform in +-news_size ticks. Everything
// arrives in continuous time (Poisson), and several things can happen between two decisions of the agent:
//   limit orders    `limit_rate` a step, either side. Priced half_spread behind the fair value, rounded away from it, plus
//                   a geometric number of ticks. After news these may cross the old quotes, and then they trade.
//   cancellations   every resting background order is cancelled at rate `cancel_rate`
//   noise orders    `noise_rate` a step, market orders of random side. They pay the spread: the agent's income.
//   informed orders `informed_rate` a step. The trader knows the fair value, takes everything priced better than it up to
//                   a random size, and does nothing if there is no such order. They are the agent's cost.
//
// The step. The agent sees the book (its own old quotes already gone) and picks (bid, ask). Index a means `a` ticks behind
// the best background quote on that side, at the back of the queue, and the last index means no quote. A side that could
// take inventory past +-cap is not quoted. Then a step's worth of events arrives, and what is left of the two quotes is
// cancelled. reward = change in (cash + inventory * fair value) - phi * inventory^2, the inventory after the step.
//
// The observation (12 numbers) is built from a PublicView, which has no fair value in it. See observe().
//
// The book never empties: a side with fewer than kMinPerSide background orders is topped up at once with orders that
// cannot trade on arrival, like a market maker with a duty to quote.
//
// Fair value and wealth are integers in 1/256 tick, so cash and inventory add up exactly and nothing depends on how a
// compiler rounds. pysim.py must make the same random draws in the same order.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "exrl/book.hpp"
#include "exrl/rng.hpp"
#include "exrl/types.hpp"

namespace exrl {

struct BookConfig {
  int T = 200;
  int n_actions = 6;          // 0..4 ticks behind the best quote, or none
  int size = 2;               // of each agent order
  int cap = 10;               // largest inventory, either way
  double phi = 0.01;          // inventory penalty per step
  double limit_rate = 8.0;    // events per step
  double noise_rate = 2.0;
  double informed_rate = 1.0;
  double news_rate = 0.5;
  double cancel_rate = 0.2;   // per resting order
  double half_spread = 1.0;   // ticks
  double depth_decay = 0.25;  // chance that a limit order stops at each tick, moving away from the fair value
  double news_size = 1.5;     // ticks
  int limit_size = 4;         // order sizes are uniform in 1..this
  int noise_size = 4;
  int informed_size = 8;
};

template <class BookT = Book>
class BookEnv {
 public:
  using Config = BookConfig;
  static constexpr int kObsDim = 12;
  static constexpr std::size_t kChunkAlign = 32;         // 32 rewards fill a cache line
  static constexpr std::size_t kMinSlotsPerThread = 32;  // about 25 us of work. Waking a thread takes 5 to 10

  static constexpr int kMaxPerSide = 32;  // background orders. A limit order that finds its side full is not sent
  static constexpr int kMinPerSide = 3;
  static constexpr int kStartPerSide = 12;
  static constexpr int kDepthTicks = 12;  // longest distance the geometric draw can give, plus one
  static constexpr Price kMaxPrice = 255;
  static constexpr std::int32_t kTick = 256;  // fair value units per tick
  static constexpr OrderId kAgentBid = 2 * kMaxPerSide, kAgentAsk = kAgentBid + 1, kTaker = kAgentBid + 2;
  static constexpr std::size_t kMaxOrders = kTaker + 1;

  // One side's background orders. live[0..count) are resting, the rest of live holds the free ones.
  struct Orders {
    std::array<std::uint8_t, kMaxPerSide> live, place;  // live[place[i]] == i
    int count = 0;
  };
  struct alignas(128) Slot {
    BookT book;
    Rng rng;
    std::int32_t fair = 0;       // hidden, in 1/kTick
    std::int32_t inventory = 0;
    std::int64_t cash = 0;       // ticks
    std::int32_t t = 0;
    std::int32_t mid2 = 0;       // twice the mid at the last observation
    std::int32_t flow = 0;       // units bought minus sold by takers this step
    std::int32_t bought = 0;     // net units the agent got this step
    double flow_avg = 0, move_avg = 0;
    std::array<Orders, 2> orders;
  };
  struct Scratch {
    Fills fills;
  };

  // All that the observation may use: the book, the tape of trades, and the agent's own position and clock.
  struct PublicView {
    const BookT& book;
    std::int32_t inventory, bought, flow, t, mid2, last_mid2;
    double flow_avg, move_avg;
  };

  explicit BookEnv(const Config& c) : cfg_(c) {
    const auto need = [](bool ok, const char* what) {
      if (!ok) throw std::invalid_argument(what);
    };
    const auto in = [](double x, double lo, double hi) { return std::isfinite(x) && x >= lo && x <= hi; };
    need(c.T >= 1 && c.T <= 1'000'000, "book: T must be in 1..1000000");
    need(c.n_actions >= 2 && c.n_actions <= 64, "book: n_actions must be in 2..64");
    need(c.cap >= 1 && c.cap <= 100'000, "book: cap must be in 1..100000");
    need(c.size >= 1 && c.size <= c.cap, "book: size must be in 1..cap");
    need(in(c.phi, 0, 1e9), "book: phi must be finite and >= 0");
    for (double r : {c.limit_rate, c.noise_rate, c.informed_rate, c.news_rate}) need(in(r, 0, 100), "book: rates must be in 0..100");
    need(in(c.cancel_rate, 1e-6, 1), "book: cancel_rate must be in 1e-6..1");
    need(in(c.half_spread, 0, 16) && in(c.news_size, 0, 16), "book: half_spread and news_size must be in 0..16 ticks");
    need(in(c.depth_decay, 1e-6, 1), "book: depth_decay must be in 1e-6..1");
    for (int s : {c.limit_size, c.noise_size, c.informed_size}) need(s >= 1 && s <= 1000, "book: order sizes must be in 1..1000");

    half_spread_ = static_cast<std::int32_t>(c.half_spread * kTick + 0.5);
    news_ = static_cast<std::int32_t>(c.news_size * kTick + 0.5);
    const std::int32_t margin = (kDepthTicks + 1) * kTick + half_spread_;
    fair_min_ = margin;
    fair_max_ = kMaxPrice * kTick - margin;

    // Cancellations are simulated at their largest possible rate, and one that picks an empty place does nothing. So the
    // number of events in a step is a plain Poisson draw, and every resting order still goes at rate cancel_rate.
    cancel_below_ = c.cancel_rate * (2 * kMaxPerSide);
    places_per_unit_ = 1.0 / c.cancel_rate;
    limit_below_ = cancel_below_ + c.limit_rate;
    noise_below_ = limit_below_ + c.noise_rate;
    informed_below_ = noise_below_ + c.informed_rate;
    total_rate_ = informed_below_ + c.news_rate;

    double term = std::exp(-total_rate_), sum = term;
    for (int k = 1; k <= total_rate_ || term > 1e-18; ++k) {
      events_cdf_.push_back(sum);
      term *= total_rate_ / k;
      sum += term;
    }
    events_cdf_.push_back(1.0);
    double beyond = 1.0;
    for (std::size_t k = 0; k < depth_cdf_.size(); ++k) {
      beyond *= 1.0 - c.depth_decay;
      depth_cdf_[k] = 1.0 - beyond;
    }
    for (int q = 0; q <= c.cap; ++q) penalty_.push_back(c.phi * (static_cast<double>(q) * q));
  }

  const Config& config() const { return cfg_; }
  int n_actions() const { return cfg_.n_actions; }
  int horizon() const { return cfg_.T; }

  Slot make_slot(Rng rng) const {
    Slot s{.book = BookT(0, kMaxPrice, kMaxOrders), .rng = rng, .orders = {}};
    for (auto& o : s.orders)
      for (std::uint8_t i = 0; i < kMaxPerSide; ++i) o.live[i] = o.place[i] = i;
    return s;
  }
  Scratch make_scratch() const {
    Scratch s;
    s.fills.reserve(kMaxOrders);  // one order cannot trade with more makers than can rest
    return s;
  }

  void reset(Slot& s, Scratch& scratch, float* obs) const {
    s.book.clear();
    s.orders[0].count = s.orders[1].count = 0;
    s.fair = (kMaxPrice + 1) / 2 * kTick + s.rng.below(kTick);
    s.inventory = s.t = s.flow = s.bought = 0;
    s.cash = 0;
    s.flow_avg = s.move_avg = 0;
    for (int i = 0; i < kStartPerSide; ++i) {
      add_passive(s, scratch.fills, Side::Buy);
      add_passive(s, scratch.fills, Side::Sell);
    }
    s.mid2 = s.book.best_bid() + s.book.best_ask();
    observe({s.book, 0, 0, 0, 0, s.mid2, s.mid2, 0, 0}, obs);
  }

  bool step(Slot& s, Scratch& scratch, const std::int32_t* action, float& reward, float* obs) const {
    Fills& fills = scratch.fills;
    const std::int64_t before = wealth(s);
    s.flow = s.bought = 0;
    quote(s, fills, action[0], action[1]);
    const auto events = std::upper_bound(events_cdf_.begin(), events_cdf_.end(), s.rng.uniform()) - events_cdf_.begin();
    for (std::ptrdiff_t i = 0; i < events; ++i) event(s, fills);
    s.book.cancel(kAgentBid);
    s.book.cancel(kAgentAsk);

    const double gain = static_cast<double>(wealth(s) - before) / kTick;
    reward = static_cast<float>(gain - penalty_[static_cast<std::size_t>(std::abs(s.inventory))]);
    if (++s.t == cfg_.T) {
      reset(s, scratch, obs);
      return true;
    }
    const std::int32_t last = s.mid2;
    s.mid2 = s.book.best_bid() + s.book.best_ask();
    s.flow_avg += (s.flow - s.flow_avg) * 0.25;  // times a power of two is exact, so a fused multiply-add changes nothing
    s.move_avg += ((s.mid2 - last) * 0.5 - s.move_avg) * 0.25;
    observe({s.book, s.inventory, s.bought, s.flow, s.t, s.mid2, last, s.flow_avg, s.move_avg}, obs);
    return false;
  }

  void observe(const PublicView& v, float* obs) const {
    const Price bid = v.book.best_bid(), ask = v.book.best_ask();
    const Qty bid0 = v.book.depth(Side::Buy, bid), ask0 = v.book.depth(Side::Sell, ask);
    const Qty bids = bid0 + v.book.depth(Side::Buy, bid - 1) + v.book.depth(Side::Buy, bid - 2);
    const Qty asks = ask0 + v.book.depth(Side::Sell, ask + 1) + v.book.depth(Side::Sell, ask + 2);
    const double x[kObsDim] = {
        static_cast<double>(v.inventory) / cfg_.cap,
        1.0 - static_cast<double>(v.t) / cfg_.T,           // time left
        (ask - bid) / 4.0,                                 // spread
        static_cast<double>(bid0 - ask0) / (bid0 + ask0),  // imbalance at the best quotes
        static_cast<double>(bids - asks) / (bids + asks),  // and over three ticks a side
        bid0 / 10.0,
        ask0 / 10.0,
        v.flow / 10.0,                                     // units takers bought minus sold in the last step
        v.flow_avg / 10.0,                                 // and its running average over about four steps
        (v.mid2 - v.last_mid2) / 4.0,                      // move of the mid in the last step, half ticks over 2
        v.move_avg,                                        // and its running average, ticks
        static_cast<double>(v.bought) / cfg_.size,         // what the agent itself traded in the last step
    };
    for (int i = 0; i < kObsDim; ++i) obs[i] = static_cast<float>(x[i]);
  }

 private:
  static std::int64_t wealth(const Slot& s) { return s.cash * kTick + std::int64_t{s.inventory} * s.fair; }
  static int side_index(Side side) { return static_cast<int>(side); }

  void quote(Slot& s, Fills& fills, std::int32_t bid, std::int32_t ask) const {
    const Price bid_price = s.book.best_bid() - bid, ask_price = s.book.best_ask() + ask;
    const int none = cfg_.n_actions - 1;
    if (bid != none && s.inventory + cfg_.size <= cfg_.cap) s.book.add_limit(kAgentBid, Side::Buy, bid_price, cfg_.size, fills);
    if (ask != none && s.inventory - cfg_.size >= -cfg_.cap) s.book.add_limit(kAgentAsk, Side::Sell, ask_price, cfg_.size, fills);
  }

  void event(Slot& s, Fills& fills) const {
    const double x = s.rng.uniform() * total_rate_;
    if (x < cancel_below_) {
      const int i = std::min(static_cast<int>(x * places_per_unit_), 2 * kMaxPerSide - 1);
      Orders& o = s.orders[static_cast<std::size_t>(i / kMaxPerSide)];
      const int place = i % kMaxPerSide;
      if (place >= o.count) return;
      const int order = o.live[static_cast<std::size_t>(place)];
      s.book.cancel(static_cast<OrderId>(i - place + order));
      drop(o, order);
    } else if (x < limit_below_) {
      add_limit(s, fills, random_side(s));
    } else if (x < noise_below_) {
      const Side side = random_side(s);
      s.book.add_market(kTaker, side, 1 + s.rng.below(cfg_.noise_size), fills);
    } else if (x < informed_below_) {
      informed(s, fills);
    } else {
      s.fair = std::clamp(s.fair + s.rng.below(2 * news_ + 1) - news_, fair_min_, fair_max_);
      return;
    }
    settle(s, fills);
    while (s.orders[0].count < kMinPerSide) add_passive(s, fills, Side::Buy);
    while (s.orders[1].count < kMinPerSide) add_passive(s, fills, Side::Sell);
  }

  static Side random_side(Slot& s) { return s.rng.uniform() < 0.5 ? Side::Buy : Side::Sell; }

  Price limit_price(Slot& s, Side side) const {
    const double u = s.rng.uniform();
    Price depth = 0;
    for (double p : depth_cdf_) depth += p <= u;  // no branch to mispredict, unlike a search
    // Shifting right rounds down, also below zero.
    return side == Side::Buy ? ((s.fair - half_spread_) >> 8) - depth : -(-(s.fair + half_spread_) >> 8) + depth;
  }
  void add_limit(Slot& s, Fills& fills, Side side) const {
    if (s.orders[static_cast<std::size_t>(side_index(side))].count == kMaxPerSide) return;
    const Price price = limit_price(s, side);
    rest(s, fills, side, price);
  }
  // A limit order moved back if needed so that it does not trade.
  void add_passive(Slot& s, Fills& fills, Side side) const {
    Price price = limit_price(s, side);
    price = side == Side::Buy ? std::min(price, s.book.best_ask() - 1) : std::max(price, s.book.best_bid() + 1);
    rest(s, fills, side, price);
  }
  void rest(Slot& s, Fills& fills, Side side, Price price) const {
    Orders& o = s.orders[static_cast<std::size_t>(side_index(side))];
    const OrderId id = static_cast<OrderId>(side_index(side) * kMaxPerSide + o.live[static_cast<std::size_t>(o.count)]);
    const Qty qty = 1 + s.rng.below(cfg_.limit_size);
    if (s.book.add_limit(id, side, price, qty, fills) < qty) ++o.count;
  }
  void informed(Slot& s, Fills& fills) const {
    const Price below = s.fair >> 8, above = -(-s.fair >> 8);  // the fair value rounded down and up
    const bool buy = s.book.best_ask() <= below;
    if (!buy && s.book.best_bid() < above) return;
    s.book.add_limit(kTaker, buy ? Side::Buy : Side::Sell, buy ? below : above, 1 + s.rng.below(cfg_.informed_size), fills);
    s.book.cancel(kTaker);
  }

  static void drop(Orders& o, int order) {
    const std::uint8_t place = o.place[static_cast<std::size_t>(order)];
    const std::uint8_t last = o.live[static_cast<std::size_t>(--o.count)];
    o.live[place] = last;
    o.place[last] = place;
    o.live[static_cast<std::size_t>(o.count)] = static_cast<std::uint8_t>(order);
    o.place[static_cast<std::size_t>(order)] = static_cast<std::uint8_t>(o.count);
  }
  static void settle(Slot& s, Fills& fills) {
    for (const Fill& f : fills) {
      s.flow += f.taker_side == Side::Buy ? f.qty : -f.qty;
      if (f.maker >= kAgentBid) {
        const Qty got = f.maker == kAgentBid ? f.qty : -f.qty;
        s.inventory += got;
        s.bought += got;
        s.cash -= std::int64_t{got} * f.price;
      } else if (f.maker_done) {
        drop(s.orders[f.maker / kMaxPerSide], static_cast<int>(f.maker % kMaxPerSide));
      }
    }
    fills.clear();
  }

  Config cfg_;
  std::int32_t half_spread_, news_, fair_min_, fair_max_;
  double cancel_below_, limit_below_, noise_below_, informed_below_, total_rate_, places_per_unit_;
  std::array<double, kDepthTicks - 1> depth_cdf_;
  std::vector<double> events_cdf_, penalty_;
};

}  // namespace exrl
