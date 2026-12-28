#pragma once
// The toy market-making problem of SPEC.md (Avellaneda-Stoikov in discrete time). Its exact optimum is known.
//
// An environment type (ToyEnv, BookEnv) holds the config and lookup tables, shared read-only by all threads. The state
// of one episode is a Slot. Slot and Scratch are what VecSim allocates per episode and per thread.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "exrl/rng.hpp"

namespace exrl {

struct ToyConfig {
  double A = 1.5, k = 1.5, dt = 0.1;
  int T = 100, Q = 5;
  double phi = 0.05, d = 0.1;
  int n_actions = 21;
};

class ToyEnv {
 public:
  using Config = ToyConfig;
  struct Slot {
    Rng rng;
    std::int32_t q = 0, t = 0;
  };
  struct Scratch {};
  static constexpr int kObsDim = 2;
  static constexpr std::size_t kChunkAlign = 128;         // 128 slots fill whole cache lines in every buffer
  static constexpr std::size_t kMinSlotsPerThread = 4096;  // about 25 us of work. Waking a thread takes 5 to 10

  explicit ToyEnv(const Config& c) : cfg_(c) {
    const auto ok = [](double x) { return std::isfinite(x) && x >= 0; };
    if (!ok(c.A) || !ok(c.k) || !ok(c.dt) || !ok(c.phi) || !ok(c.d))
      throw std::invalid_argument("toy: A, k, dt, phi and d must be finite and >= 0");
    if (c.T < 1 || c.Q < 1 || c.n_actions < 1) throw std::invalid_argument("toy: T, Q and n_actions must be >= 1");
    if (c.T > 1'000'000 || c.Q > 1'000'000 || c.n_actions > 1'000'000)
      throw std::invalid_argument("toy: T, Q and n_actions must be <= 1000000");
    for (int a = 0; a < c.n_actions; ++a) {
      delta_.push_back(a * c.d);
      fill_.push_back(1.0 - std::exp(-c.A * std::exp(-c.k * delta_.back()) * c.dt));
    }
    for (int q = 0; q <= c.Q; ++q) penalty_.push_back(c.phi * (static_cast<double>(q) * q) * c.dt);
  }

  const Config& config() const { return cfg_; }
  int n_actions() const { return cfg_.n_actions; }
  int horizon() const { return cfg_.T; }

  Slot make_slot(Rng rng) const { return {rng}; }
  Scratch make_scratch() const { return {}; }

  void reset(Slot& s, Scratch&, float* obs) const {
    s.q = s.t = 0;
    observe(s, obs);
  }

  // Always two draws, bid first, so a slot's random numbers do not depend on its actions. Returns true at the end.
  bool step(Slot& s, Scratch& scratch, const std::int32_t* action, float& reward, float* obs) const {
    const auto bid = static_cast<std::size_t>(action[0]), ask = static_cast<std::size_t>(action[1]);
    const bool buy = (s.rng.uniform() < fill_[bid]) & (s.q < cfg_.Q);
    const bool sell = (s.rng.uniform() < fill_[ask]) & (s.q > -cfg_.Q);
    const double gain = (buy ? delta_[bid] : 0.0) + (sell ? delta_[ask] : 0.0);
    reward = static_cast<float>(gain - penalty_[static_cast<std::size_t>(s.q < 0 ? -s.q : s.q)]);
    s.q += buy - sell;
    if (++s.t == cfg_.T) {
      reset(s, scratch, obs);
      return true;
    }
    observe(s, obs);
    return false;
  }

 private:
  void observe(const Slot& s, float* obs) const {
    obs[0] = static_cast<float>(static_cast<double>(s.q) / cfg_.Q);
    obs[1] = static_cast<float>(1.0 - static_cast<double>(s.t) / cfg_.T);
  }
  Config cfg_;
  std::vector<double> delta_, fill_, penalty_;
};

}  // namespace exrl
