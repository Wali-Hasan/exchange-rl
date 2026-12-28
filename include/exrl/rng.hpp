#pragma once
// SplitMix64: a counter run through a mixing function. One 64-bit word of state per episode slot, and pysim.py can
// make the same numbers in blocks with numpy because draw i depends only on state + i * step.
#include <cstdint>

namespace exrl {

class Rng {
 public:
  Rng() = default;
  // mix is a bijection, so two slots of one seed never start from the same state.
  Rng(std::uint64_t seed, std::uint64_t slot) : state_(mix(mix(seed + kStep) + slot * 0xD1342543DE82EF95u)) {}

  std::uint64_t next() { return mix(state_ += kStep); }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1p-53; }  // in [0, 1), a multiple of 2^-53
  int below(int n) { return static_cast<int>(uniform() * n); }              // in 0..n-1

 private:
  static constexpr std::uint64_t kStep = 0x9E3779B97F4A7C15u;
  static std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
  }
  std::uint64_t state_ = 0;
};

}  // namespace exrl
