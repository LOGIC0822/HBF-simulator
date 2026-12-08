#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace hbf_hybrid {

// Each pool has one owner and one accounting unit. Tickets are returned
// by the component that accepted responsibility for the corresponding work.
class CreditPool {
public:
    struct Ticket {
        std::uint64_t id;
        std::uint64_t owner;
        std::uint64_t units;
        const CreditPool* pool;
    };

    explicit CreditPool(std::uint64_t capacity) : capacity_(capacity) {}
    CreditPool(const CreditPool&) = delete;
    CreditPool& operator=(const CreditPool&) = delete;

    std::optional<Ticket> reserve(std::uint64_t units, std::uint64_t owner) {
        if (!units || units > capacity_)
            throw std::invalid_argument("Unsatisfiable Hybrid credit reservation");
        if (units > available()) return {};
        if (next_ == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Hybrid credit ticket IDs exhausted");
        const Ticket ticket{next_++, owner, units, this};
        live_.emplace(ticket.id, ticket);
        used_ += units;
        return ticket;
    }

    void release(Ticket ticket) {
        const auto found = live_.find(ticket.id);
        if (ticket.pool != this || found == live_.end() || found->second.owner != ticket.owner || found->second.units != ticket.units)
            throw std::logic_error("Invalid or duplicate Hybrid credit release");
        used_ -= ticket.units;
        live_.erase(found);
    }

    std::uint64_t available() const { return capacity_ - used_; }
    std::uint64_t used() const { return used_; }

private:
    const std::uint64_t capacity_;
    std::uint64_t used_ = 0;
    std::uint64_t next_ = 1;
    std::unordered_map<std::uint64_t, Ticket> live_;
};

}  // namespace hbf_hybrid
