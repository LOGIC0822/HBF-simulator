#pragma once

#include "sim_time.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace hbf_hybrid {

enum class SmEngine { issue, shared, scalar, special, tensor };

struct SmWindow {
    Time begin, end;
};

// One service timeline per physical SM resource. A dependency can consume an
// operation only after its result is ready. Other engines retain their own time.
class SmService {
public:
    Time prefix_cycles(SmEngine engine, Time eligible) const {
        const auto& port=ports_[static_cast<unsigned>(engine)];
        return eligible>port.free ? 0 : port.cycles;
    }

    SmWindow reserve(SmEngine engine, Time eligible, std::uint64_t cycles, std::uint64_t clock) {
        if (!cycles) return {eligible, eligible};
        auto& port = ports_[static_cast<unsigned>(engine)];
        const auto begin = std::max(eligible, port.free);
        if (begin > port.free) {
            port.origin = begin;
            port.cycles = 0;
        }
        if (cycles > std::numeric_limits<std::uint64_t>::max() - port.cycles)
            throw std::overflow_error("SM service cycle counter overflow");
        port.cycles += cycles;
        port.free = add_time(port.origin, cycle_time(port.cycles, clock));
        return {begin, port.free};
    }

private:
    struct Port {
        Time origin = 0, free = 0;
        std::uint64_t cycles = 0;
    };
    std::array<Port, 5> ports_{};
};

inline std::uint64_t resource_cycles(std::uint64_t work, unsigned throughput) {
    if (!throughput) throw std::invalid_argument("SM service rate must be positive");
    return work / throughput + (work % throughput != 0);
}

inline std::uint64_t panel_work(std::uint64_t work, unsigned panel, unsigned panels) {
    return work / panels + ((panel + 1) * (work % panels) / panels) - (panel * (work % panels) / panels);
}

}  // namespace hbf_hybrid
