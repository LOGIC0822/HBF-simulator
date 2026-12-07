#include "memory.hpp"
#include "systemc_device.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <string_view>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <systemc>

namespace {
using namespace hbf_hybrid;

template <typename T>
T field(std::istream& input) {
    T value{};
    if (!(input >> value)) throw std::runtime_error("Incomplete scenario replay plan");
    return value;
}

PortTiming port(std::istream& input) {
    const auto rate = field<double>(input);
    const auto latency = field<Time>(input);
    return {rate, latency, field<std::uint32_t>(input)};
}

// Legacy DDR and PCIe SSD read baselines share the page admission and staging queues.
class BaselineDevice final : public ReadDevice {
public:
    BaselineDevice(Address capacity, PortTiming media, PortTiming link, Time issue)
        : capacity_(capacity), timing_{media, link}, issue_(issue) {
        for (const auto specification : timing_)
            if (!std::isfinite(specification.bytes_per_ns) || specification.bytes_per_ns <= 0)
                throw std::invalid_argument("Invalid baseline link or media bandwidth");
    }

    Address capacity() const override { return capacity_; }
    Submit submit(std::uint64_t id, Address, Time at) override {
        const auto start = std::max(at, next_issue_);
        next_issue_ = start + issue_;
        completions_.emplace(transfer(1, transfer(0, start)), id);
        return Submit::accepted;
    }
    std::vector<DeviceCompletion> advance(Time deadline) override {
        std::vector<DeviceCompletion> result;
        if (completions_.empty() || completions_.top().first > deadline) return result;
        const auto at = completions_.top().first;
        while (!completions_.empty() && completions_.top().first == at) {
            result.push_back({completions_.top().second, at, true});
            completions_.pop();
        }
        return result;
    }

private:
    Time transfer(std::size_t index, Time at) {
        const auto& timing = timing_[index];
        const auto duration = static_cast<Time>(std::ceil(
            static_cast<long double>(page_bytes) * fs_per_ns / timing.bytes_per_ns));
        available_[index] = std::max(at, available_[index]) + duration;
        return available_[index] + timing.propagation;
    }

    Address capacity_;
    std::array<PortTiming, 2> timing_;
    Time issue_;
    Time next_issue_ = 0;
    std::array<Time, 2> available_{};
    using Completion = std::pair<Time, std::uint64_t>;
    std::priority_queue<Completion, std::vector<Completion>, std::greater<Completion>> completions_;
};

struct Job {
    char operation;
    Time earliest;
    std::size_t pending;
    std::vector<std::size_t> dependents;
    std::vector<ReadSpan> spans;
    Address local = 0;
    Address bytes = 0;
    std::size_t next_span = 0;
    Address span_offset = 0;
    unsigned in_flight = 0;
    Time duration = 0;
    Time start = 0;
    Time ready = 0;
};

class Replay {
public:
    Replay(Config config, ReadDevice* device, Route route, Address mapped, Address object, bool stream_remote,
           std::vector<Job> jobs)
        : memory_(config, device, [this](const TraceEvent& e) { observe(e); }),
          route_(route), stream_remote_(stream_remote), jobs_(std::move(jobs)) {
        for (Address base = 0; device && base < mapped;) {
            const Address size = object ? std::min(object, mapped - base) : mapped;
            memory_.register_source(base, size);
            base += size;
        }
    }

    void run(std::ostream& output, std::ostream& totals) {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < jobs_.size(); ++i)
            if (!jobs_[i].pending) schedule(i);
        memory_.run();
        const auto sim_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - begin).count();
        if (completed_ != jobs_.size() || in_flight_) throw std::runtime_error("Unfinished replay work");
        output << "group,op,start_fs,ready_fs,wait_after_overlap_fs,requested_bytes\n";
        for (std::size_t i = 0; i < jobs_.size(); ++i) {
            const auto& job = jobs_[i];
            output << i << ',' << job.operation << ',' << job.start << ',' << job.ready << ','
                   << job.ready - job.start << ',' << job.bytes << '\n';
        }
        const auto& c = memory_.counters();
        std::uint64_t requests = 0;
        Address bytes = 0;
        for (std::size_t i = 1; i < histogram_.size(); ++i) {
            requests += histogram_[i];
            bytes += histogram_[i] * i * page_bytes;
        }
        if (c.sdk_failures || requests != c.hbf_sdk_read_requests || bytes != c.hbf_read_bytes ||
            c.hbf_read_bytes != c.hbf_submitted * page_bytes ||
            c.gpu_return != c.hbm_local_read + c.hbm_replica_read + c.lhb_read)
            throw std::runtime_error("Replay device transfers failed byte accounting");
        totals << "hbf_pages,hbf_bytes,sdk_requests,hbm_local_read,hbm_local_write,"
                  "staged_write_bytes,staged_read_bytes,lhb_write_bytes,lhb_read_bytes,gpu_return_bytes,"
                  "peak_staging_bytes,peak_lhb_bytes,sdk_busy,sdk_failures,peak_device_reads,"
                  "prefetch_pages,prefetch_ready_hits,prefetch_late_hits,sdk_active_fs,last_sdk_fs,ready_fs";
        for (std::size_t pages = 1; pages < histogram_.size(); ++pages)
            totals << ",sdk_" << pages * page_bytes / 1024 << "kib";
        totals << '\n' << c.hbf_submitted << ',' << c.hbf_read_bytes << ',' << requests
               << ',' << c.hbm_local_read << ',' << c.hbm_local_write << ',' << c.hbm_replica_write
               << ',' << c.hbm_replica_read << ',' << c.lhb_write << ',' << c.lhb_read
               << ',' << c.gpu_return << ',' << c.peak_replica_bytes << ',' << c.peak_lhb_bytes
               << ',' << c.sdk_busy << ',' << c.sdk_failures << ',' << c.peak_device_reads
               << ',' << c.prefetch_issued << ',' << c.prefetch_hit << ',' << c.prefetch_late
               << ',' << sdk_active_ << ',' << last_sdk_ << ',' << memory_.now();
        for (std::size_t pages = 1; pages < histogram_.size(); ++pages) totals << ',' << histogram_[pages];
        totals << '\n';
        std::cout << "groups=" << completed_ << " sdk_requests=" << requests
                  << " sdk_4kib=" << histogram_.at(1) << " sdk_16kib=" << histogram_.at(4)
                  << " sdk_64kib=" << histogram_.at(16) << " sdk_128kib=" << histogram_.at(32)
                  << " hbf_bytes=" << bytes << " prefetch_pages=" << c.prefetch_issued
                  << " prefetch_ready_hits=" << c.prefetch_hit << " prefetch_late_hits=" << c.prefetch_late
                  << " completion_fs=" << memory_.now() << '\n';
        std::cerr << "sim_only_us=" << sim_us << '\n';
    }

private:
    void schedule(std::size_t index) {
        const auto at = std::max(memory_.now(), jobs_[index].earliest);
        memory_.schedule(at, [this, index] { start(index); });
    }
    void start(std::size_t index) {
        auto& job = jobs_[index];
        job.start = memory_.now();
        switch (job.operation) {
        case 'C':
            if (job.duration >= no_deadline - job.start) throw std::overflow_error("Scenario time overflow");
            memory_.schedule(job.start + job.duration, [this, index] { finish(index, true); });
            break;
        case 'P':
            if (stream_remote_) {
                job.spans.push_back({job.local, job.bytes});
                prefetch_queue_.push_back(index);
                issue_windows();
                break;
            }
            memory_.prefetch_pages(route_, job.local, job.bytes,
                                   [this, index](Time, bool ok) { finish(index, ok); });
            break;
        case 'D':
            for (const auto& span : job.spans) memory_.discard_pages(route_, span.address, span.bytes);
            finish(index, true);
            break;
        case 'B':
            memory_.write_local(job.local, job.bytes, [this, index](Time, bool ok) { finish(index, ok); });
            break;
        case 'L':
        case 'R':
            if (stream_remote_ && job.operation == 'R') {
                demand_queue_.push_back(index);
                issue_windows();
                break;
            }
            memory_.read_ranges(job.operation == 'L' ? Route::hbm : route_, std::move(job.spans),
                                [this, index](Time, bool ok, auto) { finish(index, ok); });
            break;
        default:
            throw std::invalid_argument("Unknown scenario job operation");
        }
    }

    void issue_windows() {
        // Reserve application slots for demand. Completing a window releases one slot
        // only after every constituent page reaches its actual consumer.
        constexpr unsigned window_slots = 64;
        constexpr unsigned prefetch_slots = 16;
        constexpr Address window = hbf_default_read_bytes;
        while (active_windows_ < window_slots) {
            const bool speculative = demand_queue_.empty();
            auto& queue = speculative ? prefetch_queue_ : demand_queue_;
            if (queue.empty() || (speculative && active_prefetch_ >= prefetch_slots)) return;
            const auto index = queue.front();
            queue.pop_front();
            auto& job = jobs_[index];
            const auto span = job.spans.at(job.next_span);
            const Address base = span.address + job.span_offset;
            const Address bytes = std::min(span.bytes - job.span_offset, window - base % window);
            job.span_offset += bytes;
            if (job.span_offset == span.bytes) {
                job.span_offset = 0;
                ++job.next_span;
            }
            if (job.next_span < job.spans.size()) queue.push_back(index);
            ++job.in_flight;
            ++active_windows_;
            if (speculative) ++active_prefetch_;
            const auto done = [this, index, speculative](Time time, bool ok) {
                if (!ok) throw std::runtime_error("Expert window did not complete");
                memory_.schedule(time, [this, index, speculative] {
                    auto& job = jobs_[index];
                    --active_windows_;
                    if (speculative) --active_prefetch_;
                    if (!--job.in_flight && job.next_span == job.spans.size()) finish(index, true);
                    issue_windows();
                });
            };
            if (speculative) memory_.prefetch_pages(route_, base, bytes, done);
            else memory_.read(route_, base, bytes, done);
        }
    }
    void finish(std::size_t index, bool ok) {
        if (!ok) throw std::runtime_error("Scenario read did not complete");
        auto& job = jobs_[index];
        job.ready = memory_.now();
        ++completed_;
        for (const auto next : job.dependents)
            if (!--jobs_[next].pending) schedule(next);
    }

    void observe(const TraceEvent& event) {
        const std::string_view name = event.event;
        if (name == "sdk_read_transaction_accept") {
            ++histogram_.at(event.bytes / page_bytes);
        } else if (name == "sdk_accept") {
            if (!in_flight_++) sdk_start_ = event.time;
        } else if (name == "sdk_complete") {
            if (!in_flight_) throw std::logic_error("Device completed an uncounted page");
            if (!--in_flight_) sdk_active_ += event.time - sdk_start_;
            last_sdk_ = event.time;
        }
    }

    std::array<std::uint64_t, hbf_default_read_bytes / page_bytes + 1> histogram_{};
    std::size_t in_flight_ = 0;
    Time sdk_start_ = 0, sdk_active_ = 0, last_sdk_ = 0;
    Memory memory_;
    Route route_;
    bool stream_remote_;
    std::vector<Job> jobs_;
    std::deque<std::size_t> demand_queue_, prefetch_queue_;
    unsigned active_windows_ = 0, active_prefetch_ = 0;
    std::size_t completed_ = 0;
};

void replay(std::istream& input, std::ostream& output, std::ostream& totals) {
    if (field<std::string>(input) != "HBF_REPLAY_V1") throw std::invalid_argument("Unknown replay plan version");
    const auto kind = field<std::string>(input);
    const auto mapped = field<Address>(input);
    const auto object = field<Address>(input);
    if (object % page_bytes) throw std::invalid_argument("Unaligned remote objects");
    Config config{};
    config.hbm_capacity = field<Address>(input);
    config.hbm_local_bytes = field<Address>(input);
    config.hbm_local_reserved = field<Address>(input);
    config.max_replica_bytes = field<Address>(input);
    config.lhb_capacity = field<Address>(input);
    config.device_credits = field<std::uint32_t>(input);
    config.hbf_read_max_bytes = field<Address>(input);
    config.hbf_rx_prime = field<bool>(input);
    const bool stream_remote = field<bool>(input);
    config.rx_capacity = 2 * config.device_credits * page_bytes;
    config.sram_capacity = config.lhb_capacity + config.rx_capacity;
    config.hbm = port(input);
    config.sram = port(input);
    config.gpu_return = port(input);
    config.rx = port(input);
    const auto egress = port(input);
    if (egress.bytes_per_ns) config.hbf_return = egress;
    std::unique_ptr<ReadDevice> device;
    if (kind == "staged" || kind == "direct") {
        device = std::make_unique<SystemCDevice>();
    } else if (kind == "ddr" || kind == "ssd") {
        const auto capacity = field<Address>(input);
        const auto read = port(input);
        const auto link_read = port(input);
        device = std::make_unique<BaselineDevice>(capacity, read, link_read, field<Time>(input));
    } else if (kind != "hbm") {
        throw std::invalid_argument("Unknown scenario memory profile");
    }
    std::vector<Job> jobs(field<std::size_t>(input));
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        auto& job = jobs[i];
        job.operation = field<char>(input);
        job.earliest = field<Time>(input);
        job.pending = field<std::size_t>(input);
        for (std::size_t d = 0; d < job.pending; ++d) {
            const auto dependency = field<std::size_t>(input);
            if (dependency >= i) throw std::invalid_argument("Scenario dependencies must precede their consumers");
            jobs[dependency].dependents.push_back(i);
        }
        if (job.operation == 'C') {
            job.duration = field<Time>(input);
        } else if (job.operation == 'B' || job.operation == 'P') {
            job.local = field<Address>(input);
            job.bytes = field<Address>(input);
        } else if (job.operation == 'D' || job.operation == 'R' || job.operation == 'L') {
            auto count = field<std::size_t>(input);
            if (!count) throw std::invalid_argument("Scenario reads require at least one span");
            while (count--) {
                const auto address = field<Address>(input);
                const auto bytes = field<Address>(input);
                job.spans.push_back({address, bytes});
                job.bytes += bytes;
            }
        } else {
            throw std::invalid_argument("Unknown scenario job operation");
        }
    }
    std::string extra;
    if (input >> extra) throw std::invalid_argument("Unexpected data after the last scenario job");
    Replay(config, device.get(), kind == "direct" ? Route::direct : Route::staged, mapped, object, stream_remote,
           std::move(jobs)).run(output, totals);
}
}  // namespace

int sc_main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("Usage: hbf_scenario_replay PLAN NATIVE_CSV COUNTERS_CSV");
        std::ifstream plan(argv[1]);
        std::ofstream output(argv[2]), totals(argv[3]);
        if (!plan || !output || !totals) throw std::runtime_error("Cannot open scenario replay files");
        replay(plan, output, totals);
        if (!output.flush() || !totals.flush()) throw std::runtime_error("Cannot write scenario replay results");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
