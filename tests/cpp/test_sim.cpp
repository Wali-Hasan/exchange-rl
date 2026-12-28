// The simulator in C++: thread-count invariance, sharding, the thread pool under stress, no allocation in step(),
// bad input, and the order book environment run on an auditing book that checks every operation.
// Also meant to be run under the thread and address sanitizers.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <random>
#include <vector>
#include "exrl/book_env.hpp"
#include "exrl/naive_book.hpp"
#include "exrl/toy_env.hpp"
#include "exrl/vec_sim.hpp"

using namespace exrl;

static std::atomic<long> g_allocations{0};
void* operator new(std::size_t n) {
  ++g_allocations;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new(std::size_t n, std::align_val_t a) {
  ++g_allocations;
  void* p = nullptr;
  if (posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1) == 0) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

#define CHECK(x) \
  do { if (!(x)) { std::printf("%s:%d: %s failed\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
constexpr int kScale = 1;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
constexpr int kScale = 1;
#else
constexpr int kScale = 5;
#endif
#else
constexpr int kScale = 5;
#endif

template <class Env>
static std::vector<std::int32_t> random_actions(const VecSim<Env>& sim, std::mt19937& gen) {
  std::vector<std::int32_t> a(2 * sim.n());
  for (auto& x : a) x = static_cast<std::int32_t>(gen() % static_cast<unsigned>(sim.env().n_actions()));
  return a;
}
template <class Env>
static bool same_output(VecSim<Env>& a, VecSim<Env>& b, std::size_t offset = 0) {  // b holds slots offset.. of a
  return std::equal(b.obs(), b.obs() + b.n() * Env::kObsDim, a.obs() + offset * Env::kObsDim) &&
         std::equal(b.reward(), b.reward() + b.n(), a.reward() + offset) &&
         std::equal(b.done(), b.done() + b.n(), a.done() + offset);
}

template <class Env>
static void threads_and_shards(std::int64_t n, int steps) {
  VecSim<Env> one(n, 1, 7, 0);
  VecSim<Env> two(n, 2, 7, 0), four(n, 4, 7, 0), ten(n, 10, 7, 0);
  CHECK(two.threads() == 2 && four.threads() == 4 && ten.threads() == 10);
  VecSim<Env> left(n / 4, 1, 7, 0), right(n - n / 4, 3, 7, static_cast<std::uint64_t>(n / 4));
  VecSim<Env>* all[] = {&one, &two, &four, &ten, &left, &right};
  for (auto* s : all) s->reset();
  std::mt19937 gen(1);
  for (int t = 0; t < steps; ++t) {
    const auto a = random_actions(one, gen);
    for (auto* s : all) s->step(a.data() + (s == &right ? 2 * (n / 4) : 0));
    CHECK(same_output(one, two) && same_output(one, four) && same_output(one, ten));
    CHECK(same_output(one, left) && same_output(one, right, static_cast<std::size_t>(n / 4)));
  }
  VecSim<Env> other_seed(n, 1, 8, 0);
  other_seed.reset();
  other_seed.step(random_actions(one, gen).data());
  CHECK(!same_output(one, other_seed));
}

// Every job must run each chunk exactly once, whether the threads are awake, asleep, or caught in between.
static void pool_stress() {
  std::mt19937 gen(3);
  for (int round = 0; round < 40 * kScale; ++round) {
    const auto chunks = 1 + gen() % 50;
    std::vector<int> count(chunks, 0);  // not atomic: the pool itself must order the writes
    long expected = 0;
    ThreadPool pool(1 + static_cast<int>(gen() % 8), chunks);
    for (int job = 0; job < 200; ++job) {
      const int add = job + 1;
      pool.run([&](std::uint32_t c, int) { count[c] += add; });
      expected += add;
      for (int c : count) CHECK(c == expected);
      if (gen() % 50 == 0) std::this_thread::sleep_for(std::chrono::microseconds(gen() % 100));
    }
  }
  for (int i = 0; i < 100 * kScale; ++i) ThreadPool unused(4, 3);
}

template <class Env>
static void no_allocation(std::int64_t n, int threads) {
  VecSim<Env> sim(n, threads, 1, 0);
  std::mt19937 gen(2);
  const auto a = random_actions(sim, gen);
  sim.reset();
  const long before = g_allocations;
  for (int t = 0; t < 2 * sim.env().horizon() + 5; ++t) sim.step(a.data());  // through two resets
  CHECK(g_allocations == before);
}

// Runs the fast and the reference book side by side and keeps accounts of its own.
struct AuditBook {
  static constexpr OrderId kBid = BookEnv<>::kAgentBid, kAsk = BookEnv<>::kAgentAsk;
  Book fast;
  NaiveBook naive;
  std::int64_t sent = 0, traded = 0, cancelled = 0, cash = 0;
  std::int64_t inventory = 0;
  Fills a, b;

  AuditBook(Price lo, Price hi, std::size_t n) : fast(lo, hi, n), naive(lo, hi, n) {}

  Qty finish(Qty want, Qty x, Qty y, bool rests, Fills& out) {
    CHECK(x == y && a == b && x >= 0);  // the environment never sends an order that is refused
    sent += want;
    if (!rests) cancelled += want - x;
    Qty sum = 0;
    for (const Fill& f : a) {
      sum += f.qty;
      if (f.maker == kBid) inventory += f.qty, cash -= std::int64_t{f.qty} * f.price;
      if (f.maker == kAsk) inventory -= f.qty, cash += std::int64_t{f.qty} * f.price;
      CHECK(f.taker != kBid && f.taker != kAsk);  // quotes behind the best price never trade on arrival
    }
    CHECK(sum == x);
    traded += sum;
    out.insert(out.end(), a.begin(), a.end());
    a.clear();
    b.clear();
    agree();
    return x;
  }
  void agree() const {
    CHECK(fast.size() == naive.size() && fast.best_bid() == naive.best_bid() && fast.best_ask() == naive.best_ask());
    CHECK(fast.best_bid() < fast.best_ask());
  }
  Qty add_limit(OrderId id, Side s, Price p, Qty q, Fills& out) {
    const Qty x = fast.add_limit(id, s, p, q, a), y = naive.add_limit(id, s, p, q, b);
    return finish(q, x, y, true, out);
  }
  Qty add_market(OrderId id, Side s, Qty q, Fills& out) {
    const Qty x = fast.add_market(id, s, q, a), y = naive.add_market(id, s, q, b);
    return finish(q, x, y, false, out);
  }
  bool cancel(OrderId id) {
    cancelled += naive.open_qty(id);
    const bool x = fast.cancel(id), y = naive.cancel(id);
    CHECK(x == y);
    agree();
    return x;
  }
  Price best_bid() const { return fast.best_bid(); }
  Price best_ask() const { return fast.best_ask(); }
  Qty depth(Side s, Price p) const {
    CHECK(fast.depth(s, p) == naive.depth(s, p));
    return fast.depth(s, p);
  }
  std::size_t size() const { return fast.size(); }
  void clear() {
    fast.clear();
    naive.clear();
    sent = traded = cancelled = cash = inventory = 0;
  }
  std::int64_t resting() const {
    std::int64_t q = 0;
    for (Price p = 0; p <= BookEnv<>::kMaxPrice; ++p) q += depth(Side::Buy, p) + depth(Side::Sell, p);
    return q;
  }
};

static void audit(const BookConfig& c, int steps) {
  VecSim<BookEnv<AuditBook>> sim(6, 1, 5, 0, c);
  std::mt19937 gen(4);
  sim.reset();
  for (int t = 0; t < steps; ++t) {
    sim.step(random_actions(sim, gen).data());
    for (std::size_t i = 0; i < sim.n(); ++i) {
      const auto& s = sim.slot(i);
      const AuditBook& b = s.book;
      CHECK(b.sent == 2 * b.traded + b.cancelled + b.resting());  // a trade uses up a unit on both sides
      CHECK(b.cash == s.cash && b.inventory == s.inventory);
      CHECK(std::abs(s.inventory) <= c.cap);
      CHECK(s.orders[0].count >= 3 && s.orders[1].count >= 3);
      CHECK(b.size() == static_cast<std::size_t>(s.orders[0].count + s.orders[1].count));  // the agent's quotes are gone
    }
  }
}

template <class E>
static void throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const E&) {
    return;
  }
  CHECK(!"expected an exception");
}

static void bad_input() {
  using Toy = VecSim<ToyEnv>;
  using Bk = VecSim<BookEnv<>>;
  const auto toy = [](auto change) { ToyConfig c; change(c); return [c] { Toy(1, 1, 0, 0, c); }; };
  const auto book = [](auto change) { BookConfig c; change(c); return [c] { Bk(1, 1, 0, 0, c); }; };
  using Bad = std::invalid_argument;
  throws<Bad>([] { Toy(0, 1, 0, 0); });
  throws<Bad>([] { Toy(-1, 1, 0, 0); });
  throws<Bad>([] { Toy(1, 0, 0, 0); });
  throws<Bad>([] { Toy(1, 257, 0, 0); });
  throws<Bad>(toy([](auto& c) { c.T = 0; }));
  throws<Bad>(toy([](auto& c) { c.A = NAN; }));
  throws<Bad>(toy([](auto& c) { c.dt = -1; }));
  throws<Bad>(book([](auto& c) { c.size = 11; }));
  throws<Bad>(book([](auto& c) { c.cancel_rate = 0; }));
  throws<Bad>(book([](auto& c) { c.news_size = 1000; }));
  throws<Bad>(book([](auto& c) { c.noise_rate = INFINITY; }));
  throws<Bad>(book([](auto& c) { c.n_actions = 1; }));

  Toy a(3, 1, 0, 0), b(3, 1, 0, 0);
  const std::int32_t good[6] = {0, 1, 2, 3, 4, 5}, high[6] = {0, 0, 0, 0, 0, 21}, negative[6] = {0, 0, -1, 0, 0, 0};
  throws<std::logic_error>([&] { a.step(good); });
  a.reset();
  b.reset();
  throws<Bad>([&] { a.step(high); });
  throws<Bad>([&] { a.step(negative); });
  a.step(good);
  b.step(good);
  CHECK(same_output(a, b));  // the refused calls changed nothing
}

int main() {
  pool_stress();
  threads_and_shards<ToyEnv>(40'960, 50 * kScale);
  threads_and_shards<BookEnv<>>(330, 50 * kScale);
  no_allocation<ToyEnv>(8'192, 2);
  no_allocation<BookEnv<>>(128, 4);
  audit({}, 100 * kScale);
  audit({.T = 50, .n_actions = 3, .size = 7, .cap = 20, .noise_rate = 20, .noise_size = 50}, 50 * kScale);  // sweeps
  audit({.T = 80, .news_rate = 20, .half_spread = 0, .news_size = 16}, 50 * kScale);  // the fair value hits its limits
  audit({.limit_rate = 40, .informed_rate = 10, .cancel_rate = 0.01, .depth_decay = 1, .informed_size = 60}, 50 * kScale);  // full sides
  audit({.limit_rate = 0, .noise_rate = 5, .cancel_rate = 1, .half_spread = 16}, 50 * kScale);  // only the top-up rule
  bad_input();
  std::puts("simulator: all checks passed");
}
