#pragma once

#include "sim_time.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hbf_hybrid {

struct GpuIssueSource {
    unsigned sm;
    std::uint64_t stream;
    bool cadence_already_charged = false;
};

struct GpuMemoryIssueConfig {
    unsigned sms;
    unsigned stream_credits;
    unsigned sm_credits;
    Time stream_gap;
    Time sm_gap;
    std::uint64_t packet_bytes;
};

struct GpuMemoryIssueStats {
    std::uint64_t enqueued = 0, issued = 0, completed = 0, backpressure_intervals = 0;
    unsigned peak_stream_in_flight = 0, peak_sm_in_flight = 0;
    Time queue_wait = 0;
};

// The consumer owns dependencies and the operand address. The issue port only
// holds eligible work and its credits. Return completion wakes blocked producers.
class GpuMemoryIssue {
public:
    using Completion = std::function<void()>;
    using Dispatch = std::function<void(Completion)>;
    using Schedule = std::function<void(Time, Completion)>;

    GpuMemoryIssue(GpuMemoryIssueConfig config, const std::function<Time()>& now,
                   Schedule schedule)
        : config_(config), now_(now), schedule_(std::move(schedule)), sms_(config.sms) {
        if (!config.sms || !config.stream_credits || !config.sm_credits || !now_ || !schedule_)
            throw std::invalid_argument("Invalid GPU memory issue configuration");
    }

    void enqueue(GpuIssueSource source, Time earliest, Dispatch dispatch) {
        if (source.sm >= sms_.size() || !dispatch || earliest < now_())
            throw std::invalid_argument("Invalid GPU issue request");
        auto& sm = sms_[source.sm];
        const auto key = source.stream;
        auto& stream = sm.streams[key];
        if (stream.pending.empty()) sm.active.push_back(key);
        stream.pending.push_back({earliest, source.cadence_already_charged, std::move(dispatch)});
        ++stats_.enqueued;
        arm(source.sm, now_());
    }

    const GpuMemoryIssueConfig& config() const { return config_; }
    const GpuMemoryIssueStats& counters() const { return stats_; }
    bool idle() const { return stats_.enqueued == stats_.completed; }

private:
    struct Request {
        Time earliest;
        bool cadence_already_charged;
        Dispatch dispatch;
    };

    struct Stream {
        std::deque<Request> pending;
        unsigned in_flight = 0;
        Time next_issue = 0;
    };

    struct Sm {
        std::unordered_map<std::uint64_t, Stream> streams;
        std::deque<std::uint64_t> active;
        unsigned in_flight = 0;
        Time next_issue = 0, armed_at = no_deadline;
        bool blocked = false;
    };

    void arm(unsigned sm_id, Time at) {
        auto& sm = sms_[sm_id];
        if (sm.active.empty() || at >= sm.armed_at) return;
        sm.armed_at = at;
        schedule_(at, [this, sm_id, at] {
            auto& selected = sms_[sm_id];
            if (selected.armed_at != at) return;
            selected.armed_at = no_deadline;
            progress(sm_id);
        });
    }

    void release(unsigned sm_id, std::uint64_t key) {
        auto& sm = sms_[sm_id];
        auto& stream = sm.streams.at(key);
        if (!stream.in_flight || !sm.in_flight)
            throw std::logic_error("GPU issue completion released an empty credit");
        --stream.in_flight;
        --sm.in_flight;
        ++stats_.completed;
        // A short-lived producer does not leave state after its cadence expires.
        if (stream.pending.empty() && !stream.in_flight && stream.next_issue <= now_())
            sm.streams.erase(key);
        arm(sm_id, now_());
    }

    void progress(unsigned sm_id) {
        auto& sm = sms_[sm_id];
        const auto now = now_();
        auto next = no_deadline;
        bool credit_blocked = false;
        while (!sm.active.empty() && sm.in_flight < config_.sm_credits) {
            const auto active = sm.active.size();
            bool granted = false;
            for (std::size_t scanned = 0; scanned < active; ++scanned) {
                const auto key = sm.active.front();
                sm.active.pop_front();
                auto& stream = sm.streams.at(key);
                if (stream.in_flight == config_.stream_credits) {
                    credit_blocked = true;
                    sm.active.push_back(key);
                    continue;
                }
                auto& front = stream.pending.front();
                const auto ready = front.cadence_already_charged
                                   ? front.earliest : std::max({front.earliest, stream.next_issue, sm.next_issue});
                if (ready > now) {
                    next = std::min(next, ready);
                    sm.active.push_back(key);
                    continue;
                }
                auto request = std::move(front);
                stream.pending.pop_front();
                if (!stream.pending.empty()) sm.active.push_back(key);
                if (!request.cadence_already_charged) {
                    stream.next_issue = add_time(now, config_.stream_gap);
                    sm.next_issue = add_time(now, config_.sm_gap);
                }
                stats_.peak_sm_in_flight = std::max(stats_.peak_sm_in_flight, ++sm.in_flight);
                stats_.peak_stream_in_flight = std::max(stats_.peak_stream_in_flight, ++stream.in_flight);
                const auto waited = now - request.earliest;
                stats_.queue_wait += std::min(waited, no_deadline - stats_.queue_wait);
                ++stats_.issued;
                request.dispatch([this, sm_id, key] { release(sm_id, key); });
                granted = true;
                break;
            }
            if (!granted) break;
        }
        const bool waiting = !sm.active.empty() && (credit_blocked || sm.in_flight == config_.sm_credits);
        if (waiting && !sm.blocked) ++stats_.backpressure_intervals;
        sm.blocked = waiting;
        arm(sm_id, next);
    }

    GpuMemoryIssueConfig config_;
    std::function<Time()> now_;
    Schedule schedule_;
    std::vector<Sm> sms_;
    GpuMemoryIssueStats stats_;
};

}  // namespace hbf_hybrid
