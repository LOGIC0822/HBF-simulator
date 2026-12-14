#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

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
        std::size_t slot;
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
        // Slot indices survive vector growth. The monotone id distinguishes
        // a stale ticket from a new reservation that reused the same slot.
        const auto slot = free_;
        if (slot == live_.size()) {
            live_.push_back({});
            ++free_;
        } else {
            free_ = live_[slot].next;
        }
        const Ticket ticket{next_++, owner, units, this, slot};
        live_[slot] = {ticket.id, owner, units, 0};
        used_ += units;
        return ticket;
    }

    void release(Ticket ticket) {
        if (ticket.pool != this || ticket.slot>=live_.size() || !ticket.id)
            throw std::logic_error("Invalid Hybrid credit ticket");
        auto& slot=live_[ticket.slot];
        if (slot.id!=ticket.id || slot.owner!=ticket.owner || slot.units!=ticket.units)
            throw std::logic_error("Invalid or duplicate Hybrid credit release");
        used_ -= ticket.units;
        slot = {0,0,0,free_};
        free_=ticket.slot;
    }

    std::uint64_t available() const { return capacity_ - used_; }
    std::uint64_t used() const { return used_; }

private:
    const std::uint64_t capacity_;
    std::uint64_t used_ = 0;
    std::uint64_t next_ = 1;
    struct Entry {
        std::uint64_t id, owner, units;
        std::size_t next;
    };
    std::vector<Entry> live_;
    std::size_t free_=0;
};

}  // namespace hbf_hybrid
