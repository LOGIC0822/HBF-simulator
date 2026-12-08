#pragma once

#include "memory.hpp"

#include <algorithm>
#include <list>
#include <stdexcept>
#include <unordered_map>

namespace hbf_hybrid {

// One SM's data-cache tags. Global reads can occupy space alongside local
// sectors without changing how the replay serves global reads.
class GpuLocalL1 {
public:
    explicit GpuLocalL1(Address bytes) : capacity_(bytes / line_bytes) {
        if (!capacity_ || bytes % line_bytes) throw std::invalid_argument("Invalid local L1 capacity");
        tags_.reserve(capacity_);
    }

    GpuLocalL1(const GpuLocalL1&) = delete;
    GpuLocalL1& operator=(const GpuLocalL1&) = delete;
    GpuLocalL1(GpuLocalL1&&) = default;
    GpuLocalL1& operator=(GpuLocalL1&&) = default;

    bool hit(Address sector, bool prefer_evict) {
        const auto base = sector - sector % line_bytes;
        const auto found = tags_.find(base);
        if (found == tags_.end() || !(found->second.valid & bit(sector))) return false;
        order_.splice(prefer_evict ? order_.end() : order_.begin(), order_, found->second.position);
        return true;
    }

    void fill(GpuAccess access, bool prefer_evict = false) { update(access, true, prefer_evict); }
    void discard(GpuAccess access) { update(access, false, false); }

    void clear() {
        tags_.clear();
        order_.clear();
    }

private:
    static constexpr Address sector_bytes = 32, line_bytes = 128;
    static unsigned bit(Address address) { return 1u << (address % line_bytes / sector_bytes); }

    void update(GpuAccess access, bool insert, bool prefer_evict) {
        for (unsigned row = 0; row < access.spans; ++row) {
            auto begin = access.address + row * access.stride;
            const auto end = begin + access.span_bytes;
            while (begin < end) {
                const auto base = begin - begin % line_bytes;
                const auto limit = std::min(end, base + line_bytes);
                const auto mask = (2 * bit(limit - 1) - bit(begin));
                if (auto existing = tags_.find(base); existing != tags_.end()) {
                    auto& tag = existing->second;
                    if (insert) {
                        tag.valid |= mask;
                        order_.splice(prefer_evict ? order_.end() : order_.begin(), order_, tag.position);
                    } else if (!(tag.valid &= ~mask)) {
                        order_.erase(tag.position);
                        tags_.erase(existing);
                    }
                } else if (insert) {
                    if (tags_.size() == capacity_) {
                        tags_.erase(order_.back());
                        order_.pop_back();
                    }
                    const auto position = order_.insert(prefer_evict ? order_.end() : order_.begin(), base);
                    tags_.emplace(base, Tag{mask, position});
                }
                begin = limit;
            }
        }
    }

    struct Tag { unsigned valid; std::list<Address>::iterator position; };
    std::size_t capacity_;
    std::list<Address> order_;
    std::unordered_map<Address, Tag> tags_;
};

}  // namespace hbf_hybrid
