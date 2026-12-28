#pragma once
// N independent episodes of one environment, stepped together by a persistent pool of threads.
//
// Why results do not depend on the thread count: a slot owns all of its state, its random generator included, and
// writes only its own rows of the output. Which thread runs it, and when, cannot matter.
//
// How work is split: slots are cut into chunks, about 8 per thread, and threads take the next free chunk until none are
// left. A slow (efficiency) core simply takes fewer. The calling thread works too, so n_threads = 1 starts no thread.
//
// False sharing: buffers start on a 128-byte line (Apple silicon) and chunk edges fall on line edges. The one
// exception is `done` in environments with small chunks. It is written only when it changes, which is twice an episode.
//
// Small batches: waking a thread costs microseconds. Each environment states how many slots are worth a thread
// (kMinSlotsPerThread), and fewer threads than asked for are used below that. See threads().
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "exrl/rng.hpp"

namespace exrl {

constexpr std::size_t kLine = 128;

template <class T>
struct LineAllocator {
  using value_type = T;
  LineAllocator() = default;
  template <class U>
  LineAllocator(const LineAllocator<U>&) {}
  T* allocate(std::size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{kLine})); }
  void deallocate(T* p, std::size_t) { ::operator delete(p, std::align_val_t{kLine}); }
  bool operator==(const LineAllocator&) const { return true; }
};
template <class T>
using LineVector = std::vector<T, LineAllocator<T>>;

inline void cpu_relax() {
#if defined(__aarch64__)
  __asm__ __volatile__("isb");  // about 10 ns, where `yield` does nothing on Apple cores
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

// Runs job(chunk, thread) for chunk = 0..chunks-1. One caller at a time.
//
// ticket_ holds the job number (high half) and the next free chunk (low half) in one word. A thread takes a chunk by
// compare-and-swap on the whole word, so a thread that wakes late cannot take a chunk of a job it has not seen: the job
// number would differ. left_ counts unfinished chunks. The caller returns, and may start the next job, only at zero.
class ThreadPool {
 public:
  ThreadPool(int threads, std::uint32_t chunks) : chunks_(chunks), ticket_(chunks) {
    try {
      for (int i = 1; i < threads; ++i) workers_.emplace_back([this, i] { work(i); });
    } catch (...) {
      stop();
      throw;
    }
  }
  ~ThreadPool() { stop(); }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  template <class Job>
  void run(const Job& job) {
    call_ = [](const void* ctx, std::uint32_t chunk, int thread) noexcept {
      (*static_cast<const Job*>(ctx))(chunk, thread);
    };
    ctx_ = &job;
    left_.store(chunks_, std::memory_order_relaxed);
    ticket_.store(((ticket_.load(std::memory_order_relaxed) >> 32) + 1) << 32, std::memory_order_release);
    ticket_.notify_all();
    take_chunks(0);
    for (int i = 0; i < kSpins && left_.load(std::memory_order_acquire) != 0; ++i) cpu_relax();
    for (std::uint32_t n; (n = left_.load(std::memory_order_acquire)) != 0;) left_.wait(n, std::memory_order_acquire);
  }

 private:
  static constexpr int kSpins = 1000;  // about 10 us of polling before sleeping: back-to-back steps stay awake

  bool drained(std::uint64_t t) const { return static_cast<std::uint32_t>(t) >= chunks_; }

  void take_chunks(int thread) {
    std::uint64_t t = ticket_.load(std::memory_order_acquire);
    while (!drained(t)) {
      if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
      call_(ctx_, static_cast<std::uint32_t>(t), thread);
      if (left_.fetch_sub(1, std::memory_order_acq_rel) == 1) left_.notify_one();
      t = ticket_.load(std::memory_order_acquire);
    }
  }
  void work(int thread) {
    for (;;) {
      std::uint64_t t = ticket_.load(std::memory_order_acquire);
      for (int i = 0; i < kSpins && drained(t); ++i) {
        cpu_relax();
        t = ticket_.load(std::memory_order_acquire);
      }
      if (stopping_.load(std::memory_order_acquire)) return;
      if (drained(t)) ticket_.wait(t, std::memory_order_acquire);
      else take_chunks(thread);
    }
  }
  void stop() {
    stopping_.store(true, std::memory_order_release);
    ticket_.fetch_add(std::uint64_t{1} << 32, std::memory_order_release);  // still drained, but a new value to wake on
    ticket_.notify_all();
    for (auto& w : workers_) w.join();
  }

  const std::uint32_t chunks_;
  void (*call_)(const void*, std::uint32_t, int) noexcept = nullptr;
  const void* ctx_ = nullptr;
  std::vector<std::thread> workers_;
  std::atomic<bool> stopping_{false};
  alignas(kLine) std::atomic<std::uint64_t> ticket_;
  alignas(kLine) std::atomic<std::uint32_t> left_{0};
};

template <class Env>
class VecSim {
 public:
  using Config = typename Env::Config;
  static constexpr int kObsDim = Env::kObsDim;

  VecSim(std::int64_t n, int n_threads, std::uint64_t seed, std::uint64_t first_slot, const Config& cfg = {})
      : env_(cfg), n_(checked(n, n_threads)) {
    slots_.reserve(n_);
    for (std::size_t i = 0; i < n_; ++i) slots_.push_back(env_.make_slot(Rng(seed, first_slot + i)));
    obs_.resize(n_ * kObsDim);
    reward_.resize(n_);
    done_.resize(n_);
    threads_ = static_cast<int>(std::clamp<std::size_t>(n_ / Env::kMinSlotsPerThread, 1, static_cast<std::size_t>(n_threads)));
    const std::size_t pieces = threads_ == 1 ? 1 : static_cast<std::size_t>(threads_) * 8;
    chunk_ = (n_ / pieces + Env::kChunkAlign) / Env::kChunkAlign * Env::kChunkAlign;
    for (int i = 0; i < threads_; ++i) scratch_.push_back({env_.make_scratch()});
    if (threads_ > 1) pool_ = std::make_unique<ThreadPool>(threads_, static_cast<std::uint32_t>((n_ + chunk_ - 1) / chunk_));
  }

  // Starts a new episode in every slot. The random streams carry on, so a second reset gives different episodes.
  void reset() {
    std::fill(reward_.begin(), reward_.end(), 0.0f);
    std::fill(done_.begin(), done_.end(), std::uint8_t{0});
    for_slots([this](std::size_t i, typename Env::Scratch& sc) { env_.reset(slots_[i], sc, &obs_[i * kObsDim]); });
    ready_ = true;
  }

  // actions: n rows of (bid index, ask index). Throws, with nothing changed, if any is out of range.
  void step(const std::int32_t* actions) {
    if (!ready_) throw std::logic_error("call reset() before step()");
    const auto limit = static_cast<std::uint32_t>(env_.n_actions());
    std::uint32_t worst = 0;
    for (std::size_t i = 0; i < 2 * n_; ++i) worst = std::max(worst, static_cast<std::uint32_t>(actions[i]));
    if (worst >= limit) throw std::invalid_argument("actions must be in 0.." + std::to_string(limit - 1));
    for_slots([this, actions](std::size_t i, typename Env::Scratch& sc) {
      const std::uint8_t done = env_.step(slots_[i], sc, actions + 2 * i, reward_[i], &obs_[i * kObsDim]);
      if (done_[i] != done) done_[i] = done;
    });
  }

  std::size_t n() const { return n_; }
  int threads() const { return threads_; }  // threads in use, at most n_threads
  const Env& env() const { return env_; }
  const typename Env::Slot& slot(std::size_t i) const { return slots_.at(i); }
  typename Env::Slot& slot(std::size_t i) { return slots_.at(i); }
  float* obs() { return obs_.data(); }
  float* reward() { return reward_.data(); }
  std::uint8_t* done() { return done_.data(); }

 private:
  struct alignas(kLine) PaddedScratch {
    typename Env::Scratch s;
  };

  static std::size_t checked(std::int64_t n, int n_threads) {
    if (n < 1 || n > (std::int64_t{1} << 28)) throw std::invalid_argument("n must be in 1..2^28");
    if (n_threads < 1 || n_threads > 256) throw std::invalid_argument("n_threads must be in 1..256");
    return static_cast<std::size_t>(n);
  }
  template <class F>
  void for_slots(const F& f) {
    const auto range = [&](std::size_t begin, std::size_t end, int thread) {
      auto& sc = scratch_[static_cast<std::size_t>(thread)].s;
      for (std::size_t i = begin; i < end; ++i) f(i, sc);
    };
    if (!pool_) return range(0, n_, 0);
    pool_->run([&](std::uint32_t c, int thread) { range(c * chunk_, std::min(n_, (c + 1) * chunk_), thread); });
  }

  Env env_;
  std::size_t n_, chunk_ = 0;
  int threads_ = 1;
  bool ready_ = false;
  LineVector<typename Env::Slot> slots_;
  LineVector<float> obs_, reward_;
  LineVector<std::uint8_t> done_;
  std::vector<PaddedScratch> scratch_;
  std::unique_ptr<ThreadPool> pool_;  // last, so its threads stop before anything they use goes away
};

}  // namespace exrl
