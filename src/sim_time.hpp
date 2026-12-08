#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace hbf_hybrid {

using Time = std::uint64_t;
constexpr Time fs_per_ns = 1'000'000;
constexpr Time no_deadline = std::numeric_limits<Time>::max();

inline Time add_time(Time first, Time second) {
    if (second >= no_deadline - first)
        throw std::overflow_error("Hybrid event exceeds the simulated time range");
    return first + second;
}

// Convert a cumulative cycle boundary. Round up once, at the boundary.
inline Time cycle_time(Time cycles, std::uint64_t hz) {
    if (!hz) throw std::invalid_argument("A simulated clock must have a positive frequency");
    const auto scaled = static_cast<unsigned __int128>(cycles) * 1'000'000'000'000'000ULL;
    const auto ticks = (scaled + hz - 1) / hz;
    if (ticks >= no_deadline) throw std::overflow_error("Hybrid cycle time exceeds the simulated time range");
    return static_cast<Time>(ticks);
}

}  // namespace hbf_hybrid
