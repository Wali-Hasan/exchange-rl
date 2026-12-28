// Benchmark of the matching engine. Usage: bench_engine out.json [--smoke]
//
// Order flow: generated in advance from a fixed seed, so the timed loop only reads messages and calls the book.
//  - Percent of messages aimed for: 4 market orders, 3 limits priced to trade, 5 reduces, 1 cancels of ids that already
//    left. The other 87 are resting limits and cancels, balanced so the number of resting orders stays near 2000.
//  - Resting limits sit behind the best opposite price at a distance with a long tail (mean 12 ticks). Cancels pick any
//    resting order with equal chance, which is harder on the cache than real flow, where young orders die first.
//  - Ids count up, as an exchange hands them out. That is the easy case for a hash table, so throughput is also
//    measured with the same flow under scrambled ids.
//  - The JSON holds the mix that came out, and the range of resting orders over the measured part.
//
// Throughput: each run clears the book, replays the warm-up part untimed (it fills the book), then times the rest as one
// block. One whole run is thrown away first. NaiveBook gets a shorter piece of the same flow, and Book is timed on that
// same piece for the ratio. Both must return the same checksum over return values and fills.
//
// Latency: the clock on Apple Silicon ticks about every 41.7 ns, longer than most messages take. Two views:
//  - single_shot: one reading per message, interrupts and all. A reading of k ticks only says the time was between k-1
//    and k+1 ticks, so percentiles are given as that upper bound, and as a value only from 2 ticks up.
//  - replay_mean: the same messages are replayed many times and each message's readings are averaged. Where a message
//    falls relative to the ticks varies between replays, so the average resolves far below one tick (the standard error is
//    in the JSON). Percentiles are over messages: p99 is what the slowest 1% of messages cost typically. Readings over 2 us
//    are dropped as interrupts and counted; single_shot keeps them.
//  Both include the cost of reading the clock. It is not subtracted, because part of it overlaps with the work and
//  subtracting an empty timed section gives answers that are too low. `calibration` shows this on a chain of multiplies
//  timed both ways: the true cost lies between the averaged reading and that minus the empty section.
//  Timing each message alone stops the CPU overlapping it with its neighbours, so these are larger than 1 / throughput.
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_map>
#include <vector>
#include "exrl/book.hpp"
#include "exrl/naive_book.hpp"

using namespace exrl;

enum Kind : std::uint8_t { kRest, kCross, kMarket, kCancel, kCancelGone, kReduce, kKinds };
static const char* const kKindNames[kKinds] = {"resting_limit", "trading_limit", "market", "cancel", "cancel_gone", "reduce"};

struct Msg {
  OrderId id;
  Price price;
  Qty qty;
  Kind kind;
  Side side;
};

constexpr Price kLo = 0, kHi = 16383;
constexpr std::size_t kMaxOrders = 8192;
constexpr double kTargetResting = 2000;
constexpr std::uint64_t kSeed = 20261228;

struct Rng {  // splitmix64
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
  }
  double u() { return static_cast<double>(next() >> 11) * 0x1p-53; }
  std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }
};

struct Flow {
  std::vector<Msg> msgs;
  std::size_t warmup = 0;
  // over the messages after the warm-up
  double mix[kKinds] = {};
  std::size_t resting_min = 0, resting_median = 0, resting_max = 0;
  Price spread_median = 0, mid_min = 0, mid_max = 0;
  double fills_per_msg = 0;
};

static Flow make_flow(std::size_t warmup, std::size_t measured) {
  Flow flow;
  flow.warmup = warmup;
  Book book(kLo, kHi, kMaxOrders);
  Rng r{kSeed};
  std::vector<OrderId> live, gone(1024, 0);
  std::unordered_map<OrderId, std::size_t> where;
  Fills fills;
  std::vector<std::size_t> resting;
  std::vector<Price> spreads;
  OrderId next_id = 1;
  std::size_t n_gone = 0, n_fills = 0;
  const double centre = (kLo + kHi) / 2.0;
  double mid = centre;
  flow.mid_min = kHi;
  flow.mid_max = kLo;

  auto left_book = [&](OrderId id) {
    const std::size_t i = where.at(id);
    where[live[i] = live.back()] = i;
    live.pop_back();
    where.erase(id);
    gone[n_gone++ % gone.size()] = id;
  };
  auto lots = [&](int most) { return static_cast<Qty>(100 * (1 + r.below(static_cast<std::size_t>(most)))); };

  for (std::size_t k = 0; k < warmup + measured; ++k) {
    const Price bid = book.best_bid(), ask = book.best_ask();
    const bool two_sided = bid != kNoBid && ask != kNoAsk;
    if (two_sided) mid = (static_cast<double>(bid) + ask) / 2;
    const double n = static_cast<double>(book.size());
    Msg m{0, 0, 0, kRest, r.u() < 0.5 ? Side::Buy : Side::Sell};
    const double roll = r.u();
    if (two_sided && roll < 0.07) {
      m.kind = roll < 0.04 ? kMarket : kCross;
      // A slight pull back to the centre keeps the price inside the range for any length of run.
      m.side = r.u() < 0.5 - 0.2 * std::tanh((mid - centre) / 1000) ? Side::Buy : Side::Sell;
      m.id = next_id++;
      m.qty = lots(20);
      m.price = m.kind == kMarket ? 0 : m.side == Side::Buy ? std::min(ask + 1, kHi) : std::max(bid - 1, kLo);
    } else if (!live.empty() && roll < 0.12) {
      m.kind = kReduce;
      m.id = live[r.below(live.size())];
      m.qty = std::max(book.open_qty(m.id) / 2, 1);
    } else if (n_gone > gone.size() && roll < 0.13) {
      m.kind = kCancelGone;
      m.id = gone[r.below(gone.size())];
    } else if (!live.empty() && r.u() > 0.53 + 2 * (kTargetResting - n) / kTargetResting) {
      m.kind = kCancel;
      m.id = live[r.below(live.size())];
    } else {
      m.id = next_id++;
      m.qty = lots(10);
      const double back = 1 - 12 * std::log(1 - r.u());
      const double from = m.side == Side::Buy ? (ask != kNoAsk ? ask : mid + 1) - back : (bid != kNoBid ? bid : mid - 1) + back;
      m.price = static_cast<Price>(std::clamp(from, static_cast<double>(kLo), static_cast<double>(kHi)));
    }
    fills.clear();
    switch (m.kind) {
      case kRest: case kCross:
        if (const Qty got = book.add_limit(m.id, m.side, m.price, m.qty, fills); got >= 0 && got < m.qty) {
          where[m.id] = live.size();
          live.push_back(m.id);
        }
        break;
      case kMarket: book.add_market(m.id, m.side, m.qty, fills); break;
      case kReduce: book.reduce(m.id, m.qty); break;
      default: if (book.cancel(m.id)) left_book(m.id);
    }
    for (const Fill& f : fills) if (f.maker_done) left_book(f.maker);
    flow.msgs.push_back(m);
    if (k < warmup) continue;
    flow.mix[m.kind] += 100.0 / static_cast<double>(measured);
    n_fills += fills.size();
    resting.push_back(book.size());
    if (two_sided) spreads.push_back(ask - bid);
    flow.mid_min = std::min(flow.mid_min, static_cast<Price>(mid));
    flow.mid_max = std::max(flow.mid_max, static_cast<Price>(mid));
  }
  std::sort(resting.begin(), resting.end());
  std::sort(spreads.begin(), spreads.end());
  flow.resting_min = resting.front();
  flow.resting_median = resting[resting.size() / 2];
  flow.resting_max = resting.back();
  flow.spread_median = spreads.empty() ? -1 : spreads[spreads.size() / 2];
  flow.fills_per_msg = static_cast<double>(n_fills) / static_cast<double>(measured);
  return flow;
}

// One message through a book. The result goes into the checksum, so none of the work can be optimised away.
template <class BookT>
static inline std::uint64_t apply(BookT& book, const Msg& m, Fills& fills) {
  switch (m.kind) {
    case kRest: case kCross: {
      fills.clear();
      const Qty got = book.add_limit(m.id, m.side, m.price, m.qty, fills);
      return static_cast<std::uint64_t>(got) + fills.size() + (fills.empty() ? 0 : fills.back().maker);
    }
    case kMarket: {
      fills.clear();
      const Qty got = book.add_market(m.id, m.side, m.qty, fills);
      return static_cast<std::uint64_t>(got) + fills.size() + (fills.empty() ? 0 : fills.back().maker);
    }
    case kReduce: return book.reduce(m.id, m.qty);
    default: return book.cancel(m.id);
  }
}

static double g_ns_per_tick = 0;  // of mach_absolute_time
static inline std::uint64_t now() { return mach_absolute_time(); }

struct Spread { double median = 0, min = 0, max = 0, q1 = 0, q3 = 0; std::uint64_t checksum = 0; };

template <class BookT>
static Spread throughput(const std::vector<Msg>& msgs, std::size_t warmup, std::size_t count, int runs) {
  BookT book(kLo, kHi, kMaxOrders);
  Fills fills;
  fills.reserve(4096);
  std::vector<double> rate;
  Spread out;
  for (int run = -1; run < runs; ++run) {  // run -1 is thrown away
    book.clear();
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < warmup; ++i) sum += apply(book, msgs[i], fills);
    const std::uint64_t t0 = now();
    for (std::size_t i = warmup; i < warmup + count; ++i) sum += apply(book, msgs[i], fills) * (i | 1);
    const std::uint64_t t1 = now();
    out.checksum = sum + book.size();
    if (run >= 0) rate.push_back(static_cast<double>(count) / (static_cast<double>(t1 - t0) * g_ns_per_tick) * 1e9);
  }
  std::sort(rate.begin(), rate.end());
  const std::size_t n = rate.size();
  out.median = n % 2 ? rate[n / 2] : (rate[n / 2 - 1] + rate[n / 2]) / 2;
  out.min = rate.front();
  out.max = rate.back();
  out.q1 = rate[(n - 1) / 4];
  out.q3 = rate[(n - 1) * 3 / 4];
  return out;
}

template <class T>
static T percentile(const std::vector<T>& sorted, double p) {  // nearest rank
  const std::size_t rank = static_cast<std::size_t>(std::ceil(p / 100 * static_cast<double>(sorted.size())));
  return sorted[std::max<std::size_t>(rank, 1) - 1];
}

static inline void barrier() { asm volatile("isb" ::: "memory"); }  // the message may not start before the first reading

constexpr double kCutoffNs = 2000;

// A chain of n dependent multiplies: work of a fixed length that the CPU cannot shorten.
static inline void chain(std::uint64_t& x, int n) {
  for (int i = 0; i < n; ++i) {
    x = x * 0x9E3779B97F4A7C15u + 1;
    asm volatile("" : "+r"(x));
  }
}
// Average cost of the chain, timed one at a time with the coarse clock, exactly as the messages are.
static double averaged_ns(int n, int reps) {
  std::uint64_t x = 1, ticks = 0, kept = 0;
  for (int i = 0; i < reps; ++i) {
    const std::uint64_t t0 = now();
    barrier();
    chain(x, n);
    const std::uint64_t t = now() - t0;
    if (static_cast<double>(t) * g_ns_per_tick > kCutoffNs) continue;
    ticks += t;
    ++kept;
  }
  return static_cast<double>(ticks) * g_ns_per_tick / static_cast<double>(kept);
}
// The same chain timed as one long block, which the clock resolves easily.
static double block_ns(int n, int reps) {
  std::uint64_t x = 1;
  const std::uint64_t t0 = now();
  for (int i = 0; i < reps; ++i) chain(x, n);
  return static_cast<double>(now() - t0) * g_ns_per_tick / reps;
}

struct Latency {
  std::size_t messages = 0;
  int replays = 0;
  double std_error_median = 0, std_error_p99 = 0;
  std::uint64_t dropped = 0;      // readings over the interrupt cut-off
  std::vector<std::uint32_t> shots;  // all single readings of a few replays, in ticks, sorted
  std::vector<double> mean;       // per message, ns, sorted
  std::vector<double> by_kind[kKinds];
};

static Latency latency(const Flow& flow, std::size_t count, int replays) {
  Latency out;
  out.messages = count;
  out.replays = replays;
  Book book(kLo, kHi, kMaxOrders);
  Fills fills;
  fills.reserve(4096);
  std::vector<std::uint32_t> ticks(count);
  std::vector<double> sum(count), sum_sq(count);
  std::vector<std::uint32_t> kept(count);
  const double cutoff = kCutoffNs / g_ns_per_tick;
  const int shot_replays = std::min(replays, 10);
  std::uint64_t sink = 0;

  for (int rep = -1; rep < replays; ++rep) {  // replay -1 is thrown away
    book.clear();
    for (std::size_t i = 0; i < flow.warmup; ++i) sink += apply(book, flow.msgs[i], fills);
    for (std::size_t i = 0; i < count; ++i) {
      const Msg& m = flow.msgs[flow.warmup + i];
      const std::uint64_t t0 = now();
      barrier();
      sink += apply(book, m, fills);
      const std::uint64_t t1 = now();
      ticks[i] = static_cast<std::uint32_t>(std::min<std::uint64_t>(t1 - t0, UINT32_MAX));
    }
    if (rep < 0) continue;
    if (rep < shot_replays) out.shots.insert(out.shots.end(), ticks.begin(), ticks.end());
    for (std::size_t i = 0; i < count; ++i) {
      const double t = ticks[i];
      if (t > cutoff) { ++out.dropped; continue; }
      sum[i] += t;
      sum_sq[i] += t * t;
      ++kept[i];
    }
  }
  asm volatile("" : : "r"(sink));
  std::sort(out.shots.begin(), out.shots.end());
  std::vector<double> err;
  for (std::size_t i = 0; i < count; ++i) {
    if (kept[i] < 2) continue;
    const double n = kept[i], mean = sum[i] / n;
    const double var = std::max(0.0, (sum_sq[i] / n - mean * mean) * n / (n - 1));
    const double ns = mean * g_ns_per_tick;
    err.push_back(std::sqrt(var / n) * g_ns_per_tick);
    out.mean.push_back(ns);
    out.by_kind[flow.msgs[flow.warmup + i].kind].push_back(ns);
  }
  std::sort(out.mean.begin(), out.mean.end());
  std::sort(err.begin(), err.end());
  for (auto& v : out.by_kind) std::sort(v.begin(), v.end());
  out.std_error_median = percentile(err, 50);
  out.std_error_p99 = percentile(err, 99);
  return out;
}

// clear() on many small books, as the simulator uses it. All books are filled first, then all clears are timed together.
static double clear_ns(int orders, int runs) {
  std::vector<Book> books;
  for (int i = 0; i < 1000; ++i) books.emplace_back(0, 255, 256);
  Fills fills;
  std::vector<double> ns;
  for (int run = -1; run < runs; ++run) {
    for (Book& b : books)
      for (int k = 0; k < orders; ++k)
        b.add_limit(static_cast<OrderId>(k + 1), k % 2 ? Side::Buy : Side::Sell, k % 2 ? 127 - k / 4 : 128 + k / 4, 1, fills);
    const std::uint64_t t0 = now();
    for (Book& b : books) b.clear();
    const std::uint64_t t1 = now();
    if (run >= 0) ns.push_back(static_cast<double>(t1 - t0) * g_ns_per_tick / static_cast<double>(books.size()));
  }
  std::sort(ns.begin(), ns.end());
  return ns[ns.size() / 2];
}

static std::string sysctl_string(const char* name) {
  char buf[256] = {};
  std::size_t n = sizeof buf - 1;
  return sysctlbyname(name, buf, &n, nullptr, 0) == 0 ? buf : "unknown";
}

int main(int argc, char** argv) {
  const char* path = nullptr;
  bool smoke = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--smoke") == 0) smoke = true;
    else if (argv[i][0] != '-' && !path) path = argv[i];
    else path = nullptr, i = argc;
  }
  if (!path) {
    std::fprintf(stderr, "usage: bench_engine out.json [--smoke]\n");
    return 2;
  }
  mach_timebase_info_data_t tb;
  mach_timebase_info(&tb);
  g_ns_per_tick = static_cast<double>(tb.numer) / tb.denom;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // asks for a performance core
  double load[1] = {-1};
  getloadavg(load, 1);

  const std::size_t warmup = 100000;
  const std::size_t measured = smoke ? 200000 : 2000000;
  const std::size_t naive_count = smoke ? 10000 : 100000;
  const std::size_t lat_count = smoke ? 50000 : 200000;
  const int runs = smoke ? 3 : 21, naive_runs = smoke ? 1 : 5, replays = smoke ? 20 : 200, cal_reps = smoke ? 200000 : 3000000;

  const Flow flow = make_flow(warmup, measured);
  if (static_cast<double>(flow.resting_min) < 0.5 * kTargetResting || flow.resting_max > kMaxOrders / 2) {
    std::fprintf(stderr, "order flow drifted: resting orders between %zu and %zu\n", flow.resting_min, flow.resting_max);
    return 1;
  }
  std::vector<Msg> scrambled = flow.msgs;
  for (Msg& m : scrambled) m.id = Rng{m.id}.next();  // one to one, so ids stay distinct

  const Spread full = throughput<Book>(flow.msgs, warmup, measured, runs);
  const Spread full_scrambled = throughput<Book>(scrambled, warmup, measured, runs);
  const Spread same_piece = throughput<Book>(flow.msgs, warmup, naive_count, runs);
  const Spread naive = throughput<NaiveBook>(flow.msgs, warmup, naive_count, naive_runs);
  if (same_piece.checksum != naive.checksum) {
    std::fprintf(stderr, "Book and NaiveBook gave different results\n");
    return 1;
  }
  const Latency lat = latency(flow, lat_count, replays);
  const int clear_orders[] = {10, 40, 160};

  std::FILE* f = std::fopen(path, "w");
  if (!f) {
    std::perror(path);
    return 1;
  }
  char date[64];
  const std::time_t now_s = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S%z", std::localtime(&now_s));
  auto spread = [&](const char* name, const Spread& s, std::size_t n, int k) {
    std::fprintf(f, "    \"%s\": {\"median\": %.0f, \"min\": %.0f, \"q1\": %.0f, \"q3\": %.0f, \"max\": %.0f, \"messages\": %zu, \"runs\": %d},\n",
                 name, s.median, s.min, s.q1, s.q3, s.max, n, k);
  };
  auto quantiles = [&](const std::vector<double>& v) {
    std::fprintf(f, "{\"p50\": %.1f, \"p99\": %.1f, \"p99_9\": %.1f, \"messages\": %zu}", percentile(v, 50), percentile(v, 99),
                 percentile(v, 99.9), v.size());
  };
  std::fprintf(f, "{\n  \"benchmark\": \"engine\",\n  \"smoke\": %s,\n  \"date\": \"%s\",\n", smoke ? "true" : "false", date);
  std::fprintf(f, "  \"machine\": {\"cpu\": \"%s\", \"macos\": \"%s\", \"compiler\": \"%s\", \"load_average_at_start\": %.2f},\n",
               sysctl_string("machdep.cpu.brand_string").c_str(), sysctl_string("kern.osproductversion").c_str(), __VERSION__, load[0]);
  std::fprintf(f, "  \"flow\": {\n    \"seed\": %llu, \"warmup_messages\": %zu, \"messages\": %zu, \"price_range\": [%d, %d], \"max_orders\": %zu,\n",
               static_cast<unsigned long long>(kSeed), warmup, measured, kLo, kHi, kMaxOrders);
  std::fprintf(f, "    \"mix_percent\": {");
  for (int k = 0; k < kKinds; ++k) std::fprintf(f, "%s\"%s\": %.2f", k ? ", " : "", kKindNames[k], flow.mix[k]);
  std::fprintf(f, "},\n    \"resting_orders\": {\"min\": %zu, \"median\": %zu, \"max\": %zu},\n", flow.resting_min, flow.resting_median, flow.resting_max);
  std::fprintf(f, "    \"median_spread_ticks\": %d, \"mid_range\": [%d, %d], \"fills_per_message\": %.3f\n  },\n", flow.spread_median,
               flow.mid_min, flow.mid_max, flow.fills_per_msg);
  std::fprintf(f, "  \"throughput_msgs_per_sec\": {\n");
  spread("book", full, measured, runs);
  spread("book_scrambled_ids", full_scrambled, measured, runs);
  spread("book_same_piece_as_naive", same_piece, naive_count, runs);
  spread("naive_book", naive, naive_count, naive_runs);
  std::fprintf(f, "    \"book_over_naive\": %.1f\n  },\n", same_piece.median / naive.median);
  std::fprintf(f, "  \"latency_ns\": {\n    \"clock_tick\": %.2f,\n    \"empty_timed_section\": %.1f,\n", g_ns_per_tick, averaged_ns(0, cal_reps));
  std::fprintf(f, "    \"calibration\": [");
  for (int n : {8, 32, 64})
    std::fprintf(f, "%s{\"block\": %.1f, \"averaged\": %.1f}", n == 8 ? "" : ", ", block_ns(n, cal_reps), averaged_ns(n, cal_reps));
  std::fprintf(f, "],\n");
  std::fprintf(f, "    \"single_shot\": {\"readings\": %zu", lat.shots.size());
  for (auto [name, p] : {std::pair{"p50", 50.0}, {"p99", 99.0}, {"p99_9", 99.9}}) {
    const std::uint32_t k = percentile(lat.shots, p);
    std::fprintf(f, ", \"%s\": {\"ticks\": %u, \"value\": ", name, k);
    if (k >= 2) std::fprintf(f, "%.0f", k * g_ns_per_tick);
    else std::fprintf(f, "null");
    std::fprintf(f, ", \"at_most\": %.0f}", (k + 1) * g_ns_per_tick);
  }
  std::fprintf(f, "},\n    \"replay_mean\": {\"replays\": %d, \"std_error_median\": %.2f, \"std_error_p99\": %.2f, \"dropped_over_2us\": %llu,\n",
               lat.replays, lat.std_error_median, lat.std_error_p99, static_cast<unsigned long long>(lat.dropped));
  std::fprintf(f, "      \"all\": ");
  quantiles(lat.mean);
  for (int k = 0; k < kKinds; ++k) {
    if (lat.by_kind[k].empty()) continue;
    std::fprintf(f, ",\n      \"%s\": ", kKindNames[k]);
    quantiles(lat.by_kind[k]);
  }
  std::fprintf(f, "\n    }\n  },\n  \"clear_ns_per_book\": {");
  for (int n : clear_orders) std::fprintf(f, "%s\"%d_orders\": %.0f", n == clear_orders[0] ? "" : ", ", n, clear_ns(n, smoke ? 5 : 51));
  std::fprintf(f, "}\n}\n");
  if (std::fclose(f) != 0) {
    std::perror(path);
    return 1;
  }
  std::printf("Book %.1f M msgs/s (scrambled ids %.1f), NaiveBook %.3f M msgs/s. Wrote %s\n", full.median / 1e6,
              full_scrambled.median / 1e6, naive.median / 1e6, path);
}
