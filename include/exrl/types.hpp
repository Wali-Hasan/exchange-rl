#pragma once
// Shared types. Owned by the lead: do not change without asking.
#include <cstdint>
#include <limits>
#include <vector>

namespace exrl {

using OrderId = std::uint64_t;
using Price = std::int32_t;  // in ticks
using Qty = std::int32_t;

enum class Side : std::uint8_t { Buy = 0, Sell = 1 };
constexpr Side other(Side s) { return s == Side::Buy ? Side::Sell : Side::Buy; }

constexpr Price kNoBid = std::numeric_limits<Price>::min();
constexpr Price kNoAsk = std::numeric_limits<Price>::max();

struct Fill {
  OrderId maker;
  OrderId taker;
  Price price;      // always the maker's price
  Qty qty;
  Side taker_side;
  bool maker_done;  // the maker order left the book with this fill
  bool operator==(const Fill&) const = default;
};
using Fills = std::vector<Fill>;

}  // namespace exrl
