#pragma once

#include "memory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace hbf_hybrid {

enum class HbmDirection : unsigned { read, write };

class HbmTopology {
public:
    static constexpr Address burst_bytes = 32;

    using Action = std::function<void()>;
    using Schedule = std::function<void(Time, EventPhase, Action)>;
    using Trace = Memory::Observer;
    using Horizon = std::function<Time()>;

    HbmTopology(HbmTopologyConfig config, PortTiming port, const Time& now, Counters& counters,
                Schedule schedule, Trace trace, Horizon horizon = {})
        : config_(std::move(config)), now_(now), counters_(counters), schedule_(std::move(schedule)),
          trace_(std::move(trace)), horizon_(std::move(horizon)), propagation_(port.propagation) {
        const auto stripe = config_.stripe_bytes;
        if (!config_.channels || config_.channels > 40 || !stripe || stripe < burst_bytes ||
            stripe > page_bytes || stripe % burst_bytes || page_bytes % stripe ||
            !config_.read_queue_bursts || !config_.write_queue_bursts || !config_.read_batch_bursts ||
            !config_.max_contiguous_bursts || (config_.max_contiguous_bursts > 1 && !horizon_) ||
            config_.command_interval == no_deadline || config_.read_to_write == no_deadline ||
            config_.write_to_read == no_deadline || port.max_in_flight ||
            !std::isfinite(port.bytes_per_ns) || port.bytes_per_ns <= 0 || port.propagation == no_deadline) {
            throw std::invalid_argument("Invalid HBM controller, stripe, queue or timing configuration");
        }
        unsigned lane_count = 2 * config_.channels;
        Address last_end = 0;
        for (const auto& window : config_.windows) {
            if (window.begin < last_end || window.begin >= window.end ||
                window.begin % stripe || window.end % stripe ||
                window.first_pseudo_channel >= lane_count || !window.pseudo_channels ||
                window.pseudo_channels > lane_count - window.first_pseudo_channel) {
                throw std::invalid_argument("Invalid HBM address window");
            }
            last_end = window.end;
        }
        channels_.resize(config_.channels);
        for (unsigned i = 0; i < channels_.size(); ++i) channels_[i].id = i;
        const double lane_rate = port.bytes_per_ns / lane_count;
        const auto ticks = std::ceil(static_cast<long double>(burst_bytes) * fs_per_ns / lane_rate);
        if (!std::isfinite(ticks) || ticks >= no_deadline) throw std::overflow_error("HBM burst is too slow");
        full_burst_ = static_cast<Time>(ticks);
    }

    void enqueue(HbmDirection direction, Route route, Address address, Address bytes, Action done,
                 std::function<bool()> background, std::optional<ReplicaLocation> replica, bool gpu_read,
                 std::optional<FragmentRef> link) {
        const auto end = address + bytes;
        auto mapping = map(address, end);
        const auto stripe = config_.stripe_bytes;
        if (mapping.end == end && (mapping.lanes == 1 || bytes <= stripe - address % stripe)) {
            submit(lane_of(address, mapping), direction,
                   {route, address, bytes, stripe * mapping.lanes, std::move(done), std::move(background), replica, gpu_read, link});
            return;
        }
        auto parts = std::make_shared<std::size_t>(0);
        const auto arrived = [parts, done = std::move(done)] { if (--*parts == 0) done(); };
        while (address < end) {
            const Address start = address - address % stripe;
            const Address period = stripe * mapping.lanes;
            const auto stripes = (mapping.end - 1 - start) / stripe + 1;
            for (unsigned i = 0; i < std::min<Address>(mapping.lanes, stripes); ++i) {
                const Address first_stripe = start + i * stripe;
                const Address first = std::max(address, first_stripe);
                const Address cycles = (mapping.end - 1 - first_stripe) / period;
                const Address last_stripe = first_stripe + cycles * period;
                const Address size = cycles * stripe + std::min(stripe, mapping.end - last_stripe) -
                                     (first - first_stripe);
                const unsigned lane = lane_of(first_stripe, mapping);
                ++*parts;
                submit(lane, direction, {route, first, size, period, arrived, background, replica, gpu_read, link});
            }
            address = mapping.end;
            if (address < end) mapping = map(address, end);
        }
    }

private:
    struct Mapping {
        Address end, origin;
        unsigned first_lane, lanes;
        unsigned rotation = 0;
    };

    struct Span {
        Route route;
        Address address, bytes, period;
        Action done;
        std::function<bool()> background;
        std::optional<ReplicaLocation> replica;
        bool gpu_read;
        std::optional<FragmentRef> link;
    };

    struct Queue {
        // Only the admitted bursts can issue. Completion credits, when enabled,
        // stay occupied through data service and propagation.
        std::deque<Span> spans;
        std::deque<Time> completions;
        Address outstanding = 0;
        unsigned admitted = 0;
    };

    struct Lane {
        std::array<Queue, 2> queues;
        Time free = 0;
        std::optional<HbmDirection> last;
        unsigned reads_while_writes_wait = 0;
        bool gpu_read_on_wire = false;
        bool waiting_for_credit = false;
    };

    struct Channel {
        std::array<Lane, 2> lanes;
        unsigned id = 0;
        unsigned next_lane = 0;
        Time command_free = 0;
        Time wake_at = no_deadline;
    };

    struct Candidate {
        HbmDirection direction;
        Time ready_at;
    };

    static Time add(Time first, Time second) {
        if (second >= no_deadline - first) throw std::overflow_error("HBM timing overflow");
        return first + second;
    }

    Mapping map(Address address, Address end) const {
        const auto next = std::upper_bound(config_.windows.begin(), config_.windows.end(), address,
                                           [](Address at, const HbmAddressWindow& w) { return at < w.begin; });
        if (next != config_.windows.begin()) {
            const auto& window = *std::prev(next);
            if (address < window.end)
                return {std::min(end, window.end), window.begin, window.first_pseudo_channel, window.pseudo_channels};
        }
        const auto stop = next == config_.windows.end() ? end : std::min(end, next->begin);
        const auto lanes = 2 * config_.channels;
        if (!config_.page_interleave) return {stop, 0, 0, lanes};
        // The optional rotation only changes at 4 KiB boundaries. Explicit
        // address windows retain their declared mappings.
        constexpr Address large_page = 64 * 1024;
        const auto bytes = std::min(stop - address, page_bytes - address % page_bytes);
        const auto rotation = (address / page_bytes + address / large_page) % lanes;
        return {address + bytes, 0, 0, lanes, static_cast<unsigned>(rotation)};
    }

    unsigned lane_of(Address address, const Mapping& mapping) const {
        return mapping.first_lane +
            (((address - mapping.origin) / config_.stripe_bytes) % mapping.lanes + mapping.rotation) % mapping.lanes;
    }

    unsigned depth(HbmDirection direction) const {
        return direction == HbmDirection::read ? config_.read_queue_bursts : config_.write_queue_bursts;
    }

    void refresh(Queue& queue, HbmDirection direction) const {
        while (!queue.completions.empty() && queue.completions.front() <= now_)
            queue.completions.pop_front();
        queue.admitted = std::min<Address>(queue.outstanding, depth(direction) - queue.completions.size());
    }

    void submit(unsigned id, HbmDirection direction, Span span) {
        auto& channel = channels_[id / 2];
        auto& queue = channel.lanes[id % 2].queues[static_cast<unsigned>(direction)];
        if (config_.credit_until_completion) refresh(queue, direction);
        const Address bursts = span.bytes / burst_bytes +
            (span.address % burst_bytes + span.bytes % burst_bytes + burst_bytes - 1) / burst_bytes;
        const auto available = depth(direction) - queue.admitted - queue.completions.size();
        const auto admitted = std::min<Address>(bursts, available);
        queue.admitted += admitted;
        queue.outstanding += bursts;
        counters_.hbm_upstream_wait_bursts += bursts - admitted;
        auto& peak = direction == HbmDirection::read ? counters_.peak_hbm_read_queue : counters_.peak_hbm_write_queue;
        peak = std::max(peak, queue.admitted);
        queue.spans.push_back(std::move(span));
        arm(channel);
    }

    Candidate candidate(const Lane& lane) const {
        const bool read = lane.queues[0].admitted;
        const bool write = lane.queues[1].admitted;
        if (!read && !write) return {HbmDirection::read, no_deadline};
        const auto direction = read && (!write || lane.reads_while_writes_wait < config_.read_batch_bursts)
                                   ? HbmDirection::read : HbmDirection::write;
        const auto turn = direction == HbmDirection::read ? config_.write_to_read : config_.read_to_write;
        return {direction, lane.last && *lane.last != direction ? add(lane.free, turn) : lane.free};
    }

    void arm(Channel& channel) {
        auto first = no_deadline;
        for (auto& lane : channel.lanes) {
            auto credit = no_deadline;
            if (config_.credit_until_completion) {
                for (const auto& queue : lane.queues) {
                    if (queue.outstanding && !queue.admitted)
                        credit = std::min(credit, queue.completions.front());
                }
                const bool blocked = credit != no_deadline && candidate(lane).ready_at == no_deadline &&
                                     credit > std::max(lane.free, channel.command_free);
                if (blocked && !lane.waiting_for_credit) ++counters_.hbm_credit_wait_intervals;
                lane.waiting_for_credit = blocked;
            }
            first = std::min({first, credit, candidate(lane).ready_at});
        }
        if (first == no_deadline) return;
        const auto at = std::max({first, channel.command_free, now_});
        if (at >= channel.wake_at) return;
        channel.wake_at = at;
        schedule_(at, EventPhase::arbitrate, [this, &channel] {
            if (channel.wake_at != now_) return;
            channel.wake_at = no_deadline;
            issue(channel);
        });
    }

    void issue(Channel& channel) {
        if (config_.credit_until_completion) {
            for (auto& lane : channel.lanes) {
                refresh(lane.queues[0], HbmDirection::read);
                refresh(lane.queues[1], HbmDirection::write);
                if (lane.queues[0].admitted || lane.queues[1].admitted) lane.waiting_for_credit = false;
            }
        }
        if (channel.command_free <= now_) {
            unsigned index = channel.next_lane;
            auto chosen = candidate(channel.lanes[index]);
            const auto other = candidate(channel.lanes[1 - index]);
            if (other.ready_at <= now_ && (chosen.ready_at > now_ ||
                (background(channel.lanes[index], chosen.direction) &&
                 !background(channel.lanes[1 - index], other.direction)))) {
                index = 1 - index;
                chosen = other;
            }
            if (chosen.ready_at <= now_) {
                const auto count = contiguous_grant(channel, index, chosen.direction);
                burst(channel.id * 2 + index, channel.lanes[index], chosen.direction, count);
                channel.next_lane = 1 - index;
                channel.command_free = add(channel.lanes[index].free - full_burst_, config_.command_interval);
            }
        }
        arm(channel);
    }

    static bool background(const Lane& lane, HbmDirection direction) {
        const auto& predicate = lane.queues[static_cast<unsigned>(direction)].spans.front().background;
        return predicate && predicate();
    }

    unsigned contiguous_grant(const Channel& channel, unsigned index, HbmDirection direction) const {
        if (config_.max_contiguous_bursts == 1 || config_.command_interval > full_burst_) return 1;
        const auto& lane = channel.lanes[index];
        const auto& peer = channel.lanes[1 - index];
        const auto d = static_cast<unsigned>(direction);
        if (peer.queues[0].outstanding || peer.queues[1].outstanding || lane.queues[1 - d].outstanding) return 1;
        const auto& queue = lane.queues[d];
        const auto& span = queue.spans.front();
        if (queue.admitted <= 1 || span.address % burst_bytes || span.background) return 1;
        const auto next_event = horizon_();
        if (next_event <= now_) return 1;
        const Address contiguous = std::min(span.bytes, config_.stripe_bytes - span.address % config_.stripe_bytes);
        const auto before_event = (next_event - now_ - 1) / full_burst_ + 1;
        return std::max<Address>(1, std::min<Address>({before_event, queue.admitted, config_.max_contiguous_bursts,
                                                      contiguous / burst_bytes}));
    }

    void account_overlap(Lane& lane, bool gpu_read, bool staged_write) {
        lane.gpu_read_on_wire = gpu_read;
        auto& overlap = counters_.hbm_gpu_read_overlaps_staged_fs;
        if (lane.gpu_read_on_wire) {
            counters_.hbm_gpu_read_wire_fs += lane.free - now_;
            if (staged_wire_end_ > now_) overlap += std::min(lane.free, staged_wire_end_) - now_;
        } else if (staged_write) {
            // Add only the extension to the union of staged data intervals.
            // A concurrent GPU burst can overlap multiple writes, but counts once.
            const auto extension = std::max(now_, staged_wire_end_);
            for (const auto& channel : channels_) {
                for (const auto& other : channel.lanes) {
                    const auto end = std::min(other.free, lane.free);
                    if (other.gpu_read_on_wire && end > extension) overlap += end - extension;
                }
            }
            staged_wire_end_ = lane.free;
        }
    }

    void burst(unsigned id, Lane& lane, HbmDirection direction, unsigned count) {
        const bool read = direction == HbmDirection::read;
        auto& queue = lane.queues[static_cast<unsigned>(direction)];
        auto& span = queue.spans.front();
        const Address bytes = count > 1 ? count * burst_bytes : std::min(span.bytes, burst_bytes - span.address % burst_bytes);
        if (full_burst_ > (no_deadline - now_ - 1) / count)
            throw std::overflow_error("HBM grant duration overflow");
        lane.free = add(now_, count * full_burst_);
        const auto completed_at = add(lane.free, !read && config_.write_data_completion ? 0 : propagation_);
        account_overlap(lane, span.gpu_read, !read && span.route == Route::staged);
        if (lane.last && *lane.last != direction) ++counters_.hbm_direction_switches;
        lane.last = direction;
        lane.reads_while_writes_wait = read && lane.queues[1].admitted ? lane.reads_while_writes_wait + 1 : 0;
        ++counters_.hbm_topology_grants;
        if (read) counters_.hbm_read_bursts += count;
        else {
            counters_.hbm_write_bursts += count;
            if (span.route == Route::staged) counters_.hbm_staged_write_bursts += count;
        }
        if (config_.trace_bursts && trace_) {
            trace_({now_, read ? "hbm_pseudo_read_start" : "hbm_pseudo_write_start",
                    span.route, span.address, bytes, id, span.replica, {}, {}, span.link});
            const TraceEvent end{lane.free, read ? "hbm_pseudo_read_end" : "hbm_pseudo_write_end",
                                 span.route, span.address, bytes, id, span.replica, {}, {}, span.link};
            schedule_(lane.free, EventPhase::publish, [this, end] { trace_(end); });
        }
        queue.outstanding -= count;
        if (config_.credit_until_completion) {
            // Preserve every credit's own completion timestamp.
            for (unsigned i = count; i; --i)
                queue.completions.push_back(completed_at - (i - 1) * full_burst_);
            refresh(queue, direction);
        } else {
            queue.admitted = std::min<Address>(queue.outstanding, depth(direction));
        }
        span.bytes -= bytes;
        if (span.bytes) {
            span.address += bytes;
            if (span.address % config_.stripe_bytes == 0)
                span.address += span.period - config_.stripe_bytes;
        } else {
            schedule_(completed_at, EventPhase::publish, std::move(span.done));
            queue.spans.pop_front();
        }
    }

    HbmTopologyConfig config_;
    const Time& now_;
    Counters& counters_;
    Schedule schedule_;
    Trace trace_;
    Horizon horizon_;
    Time propagation_;
    Time full_burst_ = 0;
    Time staged_wire_end_ = 0;
    std::vector<Channel> channels_;
};

}  // namespace hbf_hybrid
