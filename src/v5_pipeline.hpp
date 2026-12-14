#pragma once

#include "gpu_sm.hpp"
#include <array>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hbf_hybrid {

// Per-CTA operations are in topological order. A segment starts at a ready
// compute node and ends BEFORE the first unresolved input or competing user.
// Memory operations are never pre-issued, even when a segment spans a load.
class ComputePipeline {
public:
    static constexpr unsigned none = ~0u;
    struct Step {
        unsigned next = none;
        SmEngine engine = SmEngine::tensor;
        Time cycles = 0;
        bool silent = false;
    };
    struct Window {
        unsigned op;
        Time end; // Relative to the member's first service boundary.
    };
    struct Group {
        unsigned last = none, live = 0;
        Time phase = 0, cycles = 0;
        std::vector<Window> windows;
    };
    struct Cursor {
        Group* group = nullptr;
        Time begin = 0;
        unsigned position = 0;
        Time single_end = 0;
        Time start() const {
            return position ? add_time(begin,group->windows[position-1].end) : begin;
        }
        Time end() const {
            return group ? add_time(begin,group->windows[position].end) : single_end;
        }
        unsigned op() const { return group->windows[position].op; }
    };
    struct Stats {
        Time compute = 0, grants = 0, segments = 0, staged_ops = 0, joined = 0;
        Time dependency_cuts = 0, contention = 0, max_steps = 0, max_members = 0;
    } stats;

    template<class Plan>
    ComputePipeline(const Plan& plan, unsigned tensor, unsigned scalar, Time hz)
        : hz_(hz), period_(hz/std::gcd(hz,Time(1000000000000000ULL))),
          steps_(plan.ops.size()), groups_(plan.ops.size()) {
        // A fork into two independent users of the same engine invalidates
        // lookahead for that engine in this partition. A side load does not.
        for (const auto& ops:plan.by_z) {
            std::array<unsigned,2> prev{none,none};
            std::array<bool,2> serial{true,true};
            for (auto i:ops) {
                const auto& op=plan.ops[i];
                if (!op.runs.empty()) continue;
                const bool dot=op.kind=="MATMUL";
                auto& step=steps_[i];
                step.engine=dot ? SmEngine::tensor : SmEngine::scalar;
                step.cycles=op.dot_cycles ? op.dot_cycles : resource_cycles(op.work,dot ? tensor : scalar);
                if (op.sfu) {
                    step.engine=SmEngine::special;
                    step.cycles=op.sfu;
                    serial[0]=false;
                }
                step.cycles=add_time(step.cycles,op.tree);
                // Shared operands require a fresh arbitration at consumption.
                if (op.ldsm) serial[1]=false;
                const auto last=prev[dot];
                if (last!=none) {
                    const auto& edges=plan.ops[last].successors;
                    if (std::count(edges.begin(),edges.end(),i)!=1) serial[dot]=false;
                    else {
                        steps_[last].next=i;
                        steps_[last].silent=edges.size()==1;
                    }
                }
                prev[dot]=i;
            }
            for (auto i:ops) {
                auto& step=steps_[i];
                if (!serial[step.engine==SmEngine::tensor]) step.next=none;
            }
        }
    }

    const Step& step(unsigned i) const { return steps_[i]; }

    // The timing profile may be shared across staggered CTAs. The physical
    // port, origin and release cursor are always private to the SM/member.
    template<class Pending>
    Time begin(Cursor& cursor, SmService& sm, unsigned first, Time now, bool exclusive, Pending pending) {
        const auto& head=steps_[first];
        ++stats.grants;
        if (!exclusive) ++stats.contention;
        unsigned last=first;
        if (exclusive) {
            while (steps_[last].next!=none) {
                const unsigned next=steps_[last].next;
                if (pending(next)!=1) { ++stats.dependency_cuts; break; }
                last=next;
            }
        }
        if (last==first)
            return reserve_one(cursor,sm,head,now);

        const auto phase=sm.prefix_cycles(head.engine,now)%period_;
        auto& g=groups_[first];
        if (g.last!=last || g.phase!=phase) {
            // A differently stalled CTA must neither overwrite an active
            // calendar nor wait for the others. It may join at a later step.
            if (g.live) return reserve_one(cursor,sm,head,now);
            build(g,first,last,phase);
        }
        const auto w=sm.reserve(head.engine,now,g.cycles,hz_);
        if (w.end-w.begin!=g.windows.back().end)
            throw std::logic_error("Analytical SM calendar drift");
        if (g.live++) ++stats.joined;
        ++stats.segments;
        stats.staged_ops+=g.windows.size();
        stats.max_steps=std::max<Time>(stats.max_steps,g.windows.size());
        stats.max_members=std::max<Time>(stats.max_members,g.live);
        cursor={&g,w.begin,0};
        return w.begin;
    }

    static void advance(Cursor& cursor) {
        if (++cursor.position==cursor.group->windows.size()) {
            --cursor.group->live;
            cursor.group=nullptr;
        }
    }

private:
    Time hz_,period_;
    std::vector<Step> steps_;
    std::vector<Group> groups_;

    Time reserve_one(Cursor& cursor, SmService& sm, const Step& step, Time now) {
        const auto w=sm.reserve(step.engine,now,step.cycles,hz_);
        cursor={nullptr,w.begin,0,w.end};
        return w.begin;
    }

    void build(Group& g,unsigned first,unsigned last,Time phase) const {
        g.last=last;
        g.phase=phase;
        g.cycles=0;
        g.windows.clear();
        const auto base=cycle_time(phase,hz_);
        for (auto i=first;;i=steps_[i].next) {
            g.cycles=add_time(g.cycles,steps_[i].cycles);
            // Round cumulative cycles once at each visible boundary.
            const auto at=cycle_time(add_time(phase,g.cycles),hz_)-base;
            g.windows.push_back({i,at});
            if (i==last) break;
        }
    }
};

} // namespace hbf_hybrid
