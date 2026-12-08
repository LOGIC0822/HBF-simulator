#pragma once

#include "sim_time.hpp"

#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hbf_hybrid {

enum class WarpStep { compute, load, store, consume };

struct WarpOperation {
    WarpStep kind;
    unsigned value = 0; // Read/write ordinal or mask of results consumed.
    Time work = 0;     // Elapsed local compute work.
};

struct WarpDependencyStats {
    Time waiting_for_result = 0;
    unsigned waits = 0;
};

// The template keeps the order of memory instructions in one Warp. A LOAD
// advances at issue, while a consumer waits for its actual result mask.
class WarpDependency {
public:
    using Action = std::function<void()>;
    using Schedule = std::function<void(Time, Action)>;
    using Issue = std::function<void(unsigned, unsigned, bool, Action, Action)>;
    using Floor = std::function<Time(unsigned)>;

    WarpDependency(const std::vector<WarpOperation>& program, unsigned rounds,
                   std::function<Time()> now, Schedule schedule, Issue issue, Floor floor, Action done)
        : program_(program), rounds_(rounds), now_(std::move(now)), schedule_(std::move(schedule)),
          issue_(std::move(issue)), floor_(std::move(floor)), done_(std::move(done)) {
        if (program.empty() || !rounds) throw std::invalid_argument("Empty Warp dependency template");
    }

    void start() { arm(now_()); }
    const WarpDependencyStats& stats() const { return stats_; }

private:
    void arm(Time at) {
        if (armed_ || paused_ || finished_) return;
        armed_ = true;
        schedule_(at, [this] {
            armed_ = false;
            resume();
        });
    }

    void resume() {
        while (true) {
            if (waiting_) {
                if ((ready_ & waiting_) != waiting_) return;
                stats_.waiting_for_result += now_() - wait_started_;
                waiting_ = 0;
            }
            if (pc_ == program_.size()) {
                if (pending_ || ready_) throw std::logic_error("Warp round left unread results");
                if (round_ + 1 == rounds_ && stores_in_flight_) return;
                pc_ = 0;
                if (++round_ == rounds_) {
                    finished_ = true;
                    done_();
                    return;
                }
            }
            if (pc_ == 0 && floor_(round_) > now_()) {
                arm(floor_(round_));
                return;
            }
            const auto op = program_[pc_];
            if (op.kind == WarpStep::compute) {
                ++pc_;
                if (op.work) {
                    arm(add_time(now_(), op.work));
                    return;
                }
                continue;
            }
            if (op.kind == WarpStep::consume) {
                if (op.value & ~(ready_ | pending_)) throw std::logic_error("Missing Warp producer");
                if ((ready_ & op.value) != op.value) {
                    waiting_ = op.value;
                    wait_started_ = now_();
                    ++stats_.waits;
                    return;
                }
                ready_ &= ~op.value;
                ++pc_;
                continue;
            }
            const auto reads = op.kind == WarpStep::load;
            if (reads && (op.value >= 32 || ((pending_ | ready_) & (1u << op.value))))
                throw std::logic_error("Invalid Warp result slot reuse");
            const auto bit = reads ? 1u << op.value : 0u;
            pending_ |= bit;
            if (!reads) ++stores_in_flight_;
            ++pc_;
            paused_ = true;
            issue_(round_, op.value, reads, [this] {
                paused_ = false;
                arm(now_());
            }, [this,bit] {
                if (bit) {
                    if (!(pending_ & bit)) throw std::logic_error("Repeated load completion");
                    pending_ &= ~bit;
                    ready_ |= bit;
                    if (waiting_) arm(now_());
                } else {
                    if (!stores_in_flight_) throw std::logic_error("Unexpected store completion");
                    --stores_in_flight_;
                    if (!stores_in_flight_ && pc_ == program_.size() && round_ + 1 == rounds_)
                        arm(now_());
                }
            });
            return;
        }
    }

    const std::vector<WarpOperation>& program_;
    unsigned rounds_;
    std::function<Time()> now_;
    Schedule schedule_;
    Issue issue_;
    Floor floor_;
    Action done_;

    unsigned round_ = 0, pc_ = 0, ready_ = 0, pending_ = 0, waiting_ = 0;
    unsigned stores_in_flight_ = 0;
    bool armed_ = false, paused_ = false, finished_ = false;
    Time wait_started_ = 0;
    WarpDependencyStats stats_{};
};

}  // namespace hbf_hybrid
