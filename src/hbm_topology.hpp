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
    static constexpr unsigned pseudo_channel_bytes_per_beat = 8;

    using Action = std::function<void()>;
    using Schedule = std::function<void(Time, Action)>;
    using Trace = Memory::Observer;

    HbmTopology(HbmTopologyConfig config, PortTiming port, const Time& now, Counters& counters,
                Schedule schedule, Trace trace)
        : config_(std::move(config)), now_(now), counters_(counters), schedule_(std::move(schedule)),
          trace_(std::move(trace)), propagation_(port.propagation) {
        const auto stripe = config_.stripe_bytes;
        const auto data_bus_gbps = config_.data_bus_gbps.value_or(port.bytes_per_ns);
        const auto lane_count = 2 * config_.channels;
        const auto lane_rate = config_.data_pin_gbps ? *config_.data_pin_gbps * pseudo_channel_bytes_per_beat :
                               data_bus_gbps / lane_count;
        if (!config_.channels || config_.channels > 40 || !stripe || stripe < burst_bytes ||
            stripe > page_bytes || stripe % burst_bytes || page_bytes % stripe ||
            !config_.read_queue_bursts || !config_.write_queue_bursts || !config_.read_batch_bursts ||
            config_.command_interval == no_deadline || config_.read_to_write == no_deadline ||
            config_.write_to_read == no_deadline || port.max_in_flight ||
            (config_.data_pin_gbps && config_.data_bus_gbps) || !std::isfinite(lane_rate) || lane_rate <= 0 ||
            port.propagation == no_deadline) {
            throw std::invalid_argument("Invalid HBM controller, stripe, queue or timing configuration");
        }
        if (config_.device_data_completion && !config_.column_timing)
            throw std::invalid_argument("HBM device-data-completion requires column-data-latency");
        if (config_.column_command_turnaround && !config_.column_timing)
            throw std::invalid_argument("HBM column command turnaround requires column-data-latency");
        if (const auto timing = config_.column_timing) {
            if (timing->read_to_data == no_deadline || timing->write_to_data == no_deadline)
                throw std::invalid_argument("Invalid HBM column timing");
            if (config_.device_data_completion) {
                // The HBM device completes at its last data beat. The GPU return is modeled separately.
                propagation_ = 0;
            } else {
                if (!config_.write_data_completion || timing->read_to_data > propagation_)
                    throw std::invalid_argument("HBM column timing requires a read latency budget and write-data-completion");
                // The legacy sensitivity mode keeps its original isolated-read budget.
                propagation_ -= timing->read_to_data;
            }
        }
        if (const auto& timing = config_.bank_timing) {
            if (!config_.device_data_completion || config_.page_interleave || !config_.command_interval ||
                timing->banks < banks_per_group || timing->banks > 32 || (timing->banks & (timing->banks - 1)) ||
                !timing->row_bytes || timing->row_bytes % burst_bytes || !timing->rcd || !timing->rp ||
                !timing->ras || !timing->faw || timing->rrd_short > timing->rrd_long ||
                timing->ccd_short > timing->ccd_long)
                throw std::invalid_argument("HBM bank timing requires linear routing, explicit device completion and valid geometry");
        }
        if (config_.bank_row_lookahead && !config_.bank_timing)
            throw std::invalid_argument("HBM bank row lookahead requires bank timing");
        if (config_.bank_group_interleave && (!config_.bank_timing || config_.bank_timing->banks < 2 * banks_per_group))
            throw std::invalid_argument("HBM bank group interleave requires at least two groups per die");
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
        const auto ticks = std::ceil(static_cast<long double>(burst_bytes) * fs_per_ns / lane_rate);
        if (!std::isfinite(ticks) || ticks >= no_deadline) throw std::overflow_error("HBM burst is too slow");
        full_burst_ = static_cast<Time>(ticks);
        if (const auto refresh = config_.refresh_window) {
            if (!config_.device_data_completion || config_.bank_timing || !refresh->unavailable ||
                refresh->interval == no_deadline || refresh->unavailable >= refresh->interval ||
                add(full_burst_, std::max(column_latency(HbmDirection::read), column_latency(HbmDirection::write))) >
                    refresh->interval - refresh->unavailable) {
                throw std::invalid_argument("HBM channel refresh needs an explicit, bank-free data path and a usable interval");
            }
            for (auto& channel : channels_) {
                const auto count = channels_.size();
                channel.refresh_phase = refresh->interval / count * channel.id +
                                        refresh->interval % count * channel.id / count;
            }
        }
    }

    void enqueue(HbmDirection direction, Route route, Address address, Address bytes, Action done,
                 std::function<bool()> background, std::optional<ReplicaLocation> replica, bool gpu_read) {
        const auto end = address + bytes;
        auto mapping = map(address, end);
        const auto stripe = config_.stripe_bytes;
        if (mapping.end == end && (mapping.lanes == 1 || bytes <= stripe - address % stripe)) {
            submit(lane_of(address, mapping), direction,
                   {route, address, bytes, stripe * mapping.lanes, std::move(done), std::move(background), replica,
                    gpu_read, mapping.origin});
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
                submit(lane, direction, {route, first, size, period, arrived, background, replica, gpu_read, mapping.origin});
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
        Address origin;
    };

    struct Queue {
        // Only the admitted bursts can issue. Completion credits, when enabled,
        // stay occupied through data service and propagation.
        std::deque<Span> spans;
        std::deque<Time> completions;
        Address outstanding = 0;
        unsigned admitted = 0;
    };

    static constexpr unsigned banks_per_group = 4;
    using Row = std::array<Address, 3>;

    struct Bank {
        std::optional<Row> open;
        Time column_at = 0, precharge_at = 0, activate_at = 0;
        bool first_column = true;
    };

    struct DataBeat {
        bool read, gpu_read, staged_write;
    };

    struct Lane {
        std::array<Queue, 2> queues;
        Time free = 0;
        Time last_column = 0;
        Time active_data_end = 0;
        std::optional<HbmDirection> last;
        unsigned reads_while_writes_wait = 0;
        bool gpu_read_on_wire = false;
        bool waiting_for_credit = false;
        std::array<Bank, 32> banks{};
        std::array<Time, 8> group_activate{}, group_column{};
        std::array<Time, 4> last_activations{};
        unsigned next_activation = 0, activation_count = 0;
        Time next_activate = 0, next_column = 0;
    };

    struct Channel {
        std::array<Lane, 2> lanes;
        unsigned id = 0;
        unsigned next_lane = 0;
        Time command_free = 0;
        Time row_command_free = 0;
        Time wake_at = no_deadline;
        Time refresh_phase = 0;
    };

    enum class Command { column, activate, precharge };

    struct Candidate {
        HbmDirection direction;
        Time ready_at;
        Command command = Command::column;
        unsigned bank = 0;
        Row row{};
        const Span* span = nullptr;
        Address address = 0;
        bool early = false;
    };

    struct BankAddress {
        unsigned index;
        Row row;
        Address remaining_in_row;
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
        // In FIFO mode appending behind an admitted head cannot change the
        // next command. Bank lookahead and completion credits can change it.
        const bool head_already_armed = !config_.bank_timing && !config_.credit_until_completion &&
                                        queue.admitted && channel.wake_at != no_deadline;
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
        if (!head_already_armed) arm(channel);
    }

    Time column_latency(HbmDirection direction) const {
        if (!config_.column_timing) return 0;
        const auto& timing = *config_.column_timing;
        return direction == HbmDirection::read ? timing.read_to_data : timing.write_to_data;
    }

    BankAddress bank_address(const Span& span, Address address) const {
        const auto& timing = *config_.bank_timing;
        const auto offset = address - span.origin;
        const auto lane_bytes = (offset / span.period) * config_.stripe_bytes + offset % config_.stripe_bytes;
        // The AMD PG276 interleave places BG0 just above the burst byte offset.
        // Remove that bit before decoding row, bank and column.
        const auto burst = lane_bytes / burst_bytes;
        const auto column_bytes = config_.bank_group_interleave ?
            (burst / 2) * burst_bytes + lane_bytes % burst_bytes : lane_bytes;
        const auto row_block = column_bytes / timing.row_bytes;
        // Row/bank/column mapping within a pseudo-channel. In a two-die
        // reference stack the SID bit is above the 15 DRAM row bits.
        const auto banks_per_die = std::min(timing.banks, 16u);
        const auto bank_codes = config_.bank_group_interleave ? banks_per_die / 2 : banks_per_die;
        const auto row_number = row_block / bank_codes;
        unsigned index = row_block % bank_codes;
        if (config_.bank_group_interleave) {
            const auto group = (index / banks_per_group) * 2 + burst % 2;
            index = group * banks_per_group + index % banks_per_group;
        }
        index += ((row_number >> 15) % (timing.banks / banks_per_die)) * banks_per_die;
        const auto remaining = config_.bank_group_interleave ?
            burst_bytes - lane_bytes % burst_bytes : timing.row_bytes - lane_bytes % timing.row_bytes;
        return {index, {span.origin, span.period, row_number}, remaining};
    }

    Time activate_at(const Channel& channel, const Lane& lane, unsigned index) const {
        const auto& timing = *config_.bank_timing;
        const auto window = lane.activation_count == lane.last_activations.size() ?
            add(lane.last_activations[lane.next_activation], timing.faw) : 0;
        return std::max({channel.row_command_free, lane.banks[index].activate_at, lane.next_activate,
                         lane.group_activate[index / banks_per_group], window});
    }

    Candidate bank_candidate(const Channel& channel, const Lane& lane, HbmDirection direction, Time column_at) const {
        const auto& queue = lane.queues[static_cast<unsigned>(direction)];
        const auto& span = queue.spans.front();
        const auto [index, row, remaining] = bank_address(span, span.address);
        const auto& bank = lane.banks[index];
        const auto group = index / banks_per_group;
        Candidate head{direction, column_at, Command::column, index, row, &span, span.address};
        if (bank.open && *bank.open != row)
            head = {direction, std::max(channel.row_command_free, bank.precharge_at), Command::precharge,
                    index, row, &span, span.address};
        else if (!bank.open)
            head = {direction, activate_at(channel, lane, index), Command::activate, index, row, &span, span.address};
        else
            head.ready_at = std::max({column_at, bank.column_at, lane.next_column, lane.group_column[group]});
        return head;
    }

    Candidate earlier_row_command(const Channel& channel, const Lane& lane, Candidate best) const {
        const auto direction = static_cast<unsigned>(best.direction);
        const auto& queue = lane.queues[direction];
        const bool allow_precharge = !lane.queues[1 - direction].outstanding;
        auto left = static_cast<Address>(queue.admitted);
        std::uint32_t seen = 0;
        const auto stripe = config_.stripe_bytes;
        // Inspect the bank at each row boundary, within the admitted window.
        // The oldest request for a bank owns activation. Columns stay FIFO.
        for (const auto& span : queue.spans) {
            if (!left) break;
            const auto first = span.address - span.address % burst_bytes;
            const auto stripe_offset = first % stripe;
            const auto count = std::min(left, (span.address % burst_bytes + span.bytes - 1) / burst_bytes + 1);
            for (Address i = 0; i < count;) {
                const auto offset = stripe_offset + i * burst_bytes;
                const auto address = first - stripe_offset + offset / stripe * span.period + offset % stripe;
                const auto [index, row, remaining] = bank_address(span, address);
                const auto bit = std::uint32_t{1} << index;
                const auto& bank = lane.banks[index];
                if (!(seen & bit) && (!bank.open || (allow_precharge && *bank.open != row))) {
                    const auto command = bank.open ? Command::precharge : Command::activate;
                    const auto ready = bank.open ? std::max(channel.row_command_free, bank.precharge_at) :
                                                   activate_at(channel, lane, index);
                    if (ready < best.ready_at)
                        best = {best.direction, ready, command, index, row, &span, address, true};
                    if (best.ready_at <= now_) return best;
                }
                seen |= bit;
                i += remaining / burst_bytes;
            }
            left -= count;
        }
        return best;
    }

    Candidate candidate(const Channel& channel, const Lane& lane) const {
        const bool read = lane.queues[0].admitted;
        const bool write = lane.queues[1].admitted;
        if (!read && !write) return {HbmDirection::read, no_deadline};
        const auto direction = read && (!write || lane.reads_while_writes_wait < config_.read_batch_bursts)
                                   ? HbmDirection::read : HbmDirection::write;
        const auto turn = direction == HbmDirection::read ? config_.write_to_read : config_.read_to_write;
        const bool switching = lane.last && *lane.last != direction;
        const auto wire_ready = switching && !config_.column_command_turnaround ? add(lane.free, turn) : lane.free;
        const auto latency = column_latency(direction);
        // The command can issue while data from an earlier command is still on the wire.
        auto column_at = std::max(channel.command_free, wire_ready > latency ? wire_ready - latency : 0);
        // tRTW/tWTR from GPGPU-Sim already include parts of the data pipeline.
        // Enforce their command spacing independently of the data reservation.
        if (switching && config_.column_command_turnaround)
            column_at = std::max(column_at, add(lane.last_column, turn));
        const auto& span = lane.queues[static_cast<unsigned>(direction)].spans.front();
        if (!config_.bank_timing) {
            if (const auto refresh = config_.refresh_window) {
                column_at = std::max(column_at, now_);
                const auto pos = column_at % refresh->interval;
                const auto since = pos >= channel.refresh_phase ? pos - channel.refresh_phase :
                                       refresh->interval - (channel.refresh_phase - pos);
                if (since < refresh->unavailable) {
                    // A refresh blocks the two pseudo-channels of this physical channel.
                    column_at = add(column_at, refresh->unavailable - since);
                } else if (full_burst_ + latency > refresh->interval - since) {
                    // The last beat of an issued burst must clear before the refresh.
                    column_at = add(column_at, refresh->interval - since + refresh->unavailable);
                }
            }
            return {direction, column_at, Command::column, 0, {}, &span, span.address};
        }
        const auto head = bank_candidate(channel, lane, direction, column_at);
        // Limit the search to waits for row commands or activation. A data-bus
        // or column-slot delay by itself does not trigger a queue scan.
        const bool row_pending = head.command != Command::column || lane.banks[head.bank].column_at > now_;
        return config_.bank_row_lookahead && row_pending && head.ready_at > now_ && channel.row_command_free < head.ready_at ?
            earlier_row_command(channel, lane, head) : head;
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
                const bool blocked = credit != no_deadline && candidate(channel, lane).ready_at == no_deadline &&
                                     credit > std::max(lane.free, channel.command_free);
                if (blocked && !lane.waiting_for_credit) ++counters_.hbm_credit_wait_intervals;
                lane.waiting_for_credit = blocked;
            }
            first = std::min({first, credit, candidate(channel, lane).ready_at});
        }
        if (first == no_deadline) return;
        const auto at = config_.bank_timing ? std::max(first, now_) : std::max({first, channel.command_free, now_});
        if (at >= channel.wake_at) return;
        channel.wake_at = at;
        schedule_(at, [this, &channel] {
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
        if (config_.bank_timing || channel.command_free <= now_) {
            unsigned index = channel.next_lane;
            auto chosen = candidate(channel, channel.lanes[index]);
            const auto other = candidate(channel, channel.lanes[1 - index]);
            if (other.ready_at <= now_ && (chosen.ready_at > now_ ||
                (background(chosen) && !background(other)))) {
                index = 1 - index;
                chosen = other;
            }
            if (chosen.ready_at <= now_) {
                if (chosen.command == Command::column) {
                    burst(channel.id * 2 + index, channel.lanes[index], chosen);
                    channel.command_free = add(now_, config_.command_interval);
                } else {
                    issue_row(channel, index, chosen);
                }
                channel.next_lane = 1 - index;
            }
        }
        arm(channel);
    }

    void issue_row(Channel& channel, unsigned index, const Candidate& candidate) {
        const auto& timing = *config_.bank_timing;
        auto& lane = channel.lanes[index];
        auto& bank = lane.banks[candidate.bank];
        const auto second_cycle = add(now_, config_.command_interval);
        const bool activate = candidate.command == Command::activate;
        if (activate) {
            // ACT uses two cycles, with ACT-related timing measured from the second.
            channel.row_command_free = add(second_cycle, config_.command_interval);
            bank.open = candidate.row;
            bank.column_at = add(second_cycle, timing.rcd);
            bank.precharge_at = add(second_cycle, timing.ras);
            bank.first_column = true;
            lane.next_activate = add(second_cycle, timing.rrd_short);
            lane.group_activate[candidate.bank / banks_per_group] = add(second_cycle, timing.rrd_long);
            lane.last_activations[lane.next_activation] = second_cycle;
            lane.next_activation = (lane.next_activation + 1) % lane.last_activations.size();
            lane.activation_count = std::min<unsigned>(lane.activation_count + 1, lane.last_activations.size());
            ++counters_.hbm_bank_activations;
            if (candidate.early) ++counters_.hbm_bank_early_activations;
        } else {
            channel.row_command_free = second_cycle;
            bank.open.reset();
            bank.activate_at = add(now_, timing.rp);
            ++counters_.hbm_bank_precharges;
            if (candidate.early) ++counters_.hbm_bank_early_precharges;
        }
        if (config_.trace_bursts && trace_) {
            const auto& span = *candidate.span;
            trace_({now_, activate ? "hbm_bank_activate" : "hbm_bank_precharge", span.route,
                    candidate.address, 0, channel.id * 2 + index, span.replica});
        }
    }

    static bool background(const Candidate& candidate) {
        return candidate.span && candidate.span->background && candidate.span->background();
    }

    void account_overlap(Lane& lane, Time end, bool gpu_read, bool staged_write) {
        lane.active_data_end = end;
        lane.gpu_read_on_wire = gpu_read;
        auto& overlap = counters_.hbm_gpu_read_overlaps_staged_fs;
        if (lane.gpu_read_on_wire) {
            counters_.hbm_gpu_read_wire_fs += full_burst_;
            if (staged_wire_end_ > now_) overlap += std::min(end, staged_wire_end_) - now_;
        } else if (staged_write) {
            // Add only the extension to the union of staged data intervals.
            // A concurrent GPU burst can overlap multiple writes, but counts once.
            const auto extension = std::max(now_, staged_wire_end_);
            for (const auto& channel : channels_) {
                for (const auto& other : channel.lanes) {
                    const auto shared_end = std::min(other.active_data_end, end);
                    if (other.gpu_read_on_wire && shared_end > extension) overlap += shared_end - extension;
                }
            }
            staged_wire_end_ = end;
        }
    }

    void account_data(Lane& lane, DataBeat beat, Time end) {
        account_overlap(lane, end, beat.gpu_read, beat.staged_write);
        if (beat.read) ++counters_.hbm_read_bursts;
        else {
            ++counters_.hbm_write_bursts;
            if (beat.staged_write) ++counters_.hbm_staged_write_bursts;
        }
    }

    void trace_data(Lane& lane, DataBeat beat, const TraceEvent& data, Time end) {
        account_data(lane, beat, end);
        trace_(data);
        const TraceEvent done{end, beat.read ? "hbm_pseudo_read_end" : "hbm_pseudo_write_end",
                              data.route, data.address, data.bytes, data.request_id, data.replica};
        schedule_(end, [this, done] { trace_(done); });
    }

    void burst(unsigned id, Lane& lane, const Candidate& command) {
        const auto direction = command.direction;
        const bool read = direction == HbmDirection::read;
        auto& queue = lane.queues[static_cast<unsigned>(direction)];
        auto& span = queue.spans.front();
        const Address bytes = std::min(span.bytes, burst_bytes - span.address % burst_bytes);
        const auto latency = column_latency(direction);
        const auto start = add(now_, latency);
        lane.free = add(start, full_burst_);
        if (const auto& timing = config_.bank_timing) {
            auto& bank = lane.banks[command.bank];
            if (!bank.first_column) ++counters_.hbm_bank_row_hits;
            bank.first_column = false;
            bank.precharge_at = std::max(bank.precharge_at, read ? add(now_, timing->rtp) : add(lane.free, timing->wr));
            lane.next_column = add(now_, timing->ccd_short);
            lane.group_column[command.bank / banks_per_group] = add(now_, timing->ccd_long);
        }
        const auto completed_at = add(lane.free, !read && config_.write_data_completion ? 0 : propagation_);
        if (lane.last && *lane.last != direction) ++counters_.hbm_direction_switches;
        lane.last = direction;
        lane.last_column = now_;
        lane.reads_while_writes_wait = read && lane.queues[1].admitted ? lane.reads_while_writes_wait + 1 : 0;
        const DataBeat beat{read, span.gpu_read, !read && span.route == Route::staged};
        if (config_.trace_bursts && trace_) {
            const TraceEvent data{start, read ? "hbm_pseudo_read_start" : "hbm_pseudo_write_start",
                                  span.route, span.address, bytes, id, span.replica};
            if (config_.column_timing)
                trace_({now_, read ? "hbm_column_read" : "hbm_column_write", span.route, span.address, bytes, id, span.replica});
            if (latency) {
                schedule_(start, [this, &lane, beat, data, end = lane.free] { trace_data(lane, beat, data, end); });
            } else {
                trace_data(lane, beat, data, lane.free);
            }
        } else if (latency) {
            // The no-trace callback needs only the lane and its accounting flags.
            schedule_(start, [this, id, beat] {
                account_data(channels_[id / 2].lanes[id % 2], beat, now_ + full_burst_);
            });
        } else {
            account_data(lane, beat, lane.free);
        }
        --queue.outstanding;
        if (config_.credit_until_completion) {
            queue.completions.push_back(completed_at);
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
            schedule_(completed_at, std::move(span.done));
            queue.spans.pop_front();
        }
    }

    HbmTopologyConfig config_;
    const Time& now_;
    Counters& counters_;
    Schedule schedule_;
    Trace trace_;
    Time propagation_;
    Time full_burst_ = 0;
    Time staged_wire_end_ = 0;
    std::vector<Channel> channels_;
};

}  // namespace hbf_hybrid
