#include "credits.hpp"
#include "systemc_device.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <systemc>

using namespace hbf_hybrid;

namespace {

void check(bool success, const char* failure) {
    if (!success) throw std::runtime_error(failure);
}

template<class Error, class Operation>
void expect_error(Operation operation, const char* failure) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(failure);
}

Config configuration(Address receive = 32) {
    Config c{};
    c.hbm = {32, 7};
    c.sram = {1024, 0};
    c.gpu_return = {0, 0};
    c.hbm_local_bytes = 2 * page_bytes;
    c.hbm_capacity = 4 * page_bytes;
    c.lhb_capacity = 2 * page_bytes;
    c.rx_capacity = page_bytes;
    c.sram_capacity = c.lhb_capacity + c.rx_capacity;
    c.device_credits = 2;
    c.address_receive_bytes = receive;
    c.address_fragment_bytes = 32;
    return c;
}

class ControlledDevice final : public ReadDevice {
public:
    Address capacity() const override { return 4 * page_bytes; }
    Submit submit(std::uint64_t id, Address page, Time now) override {
        clock = now;
        if (unlock && now < *unlock && (!busy_page || *busy_page == page)) return Submit::busy;
        if (reject) return Submit::rejected;
        completions.push_back({id, add_time(now, page ? delay + 3 : delay), !fail || page != 0});
        return Submit::accepted;
    }
    Submit submit_write(std::uint64_t id, Address page, Time now) override {
        return submit(id, page, now);
    }
    std::optional<Time> retry_at() override {
        if (unlock && clock < *unlock) return unlock;
        return {};
    }
    std::vector<DeviceCompletion> advance(Time deadline) override {
        const auto next = std::min_element(completions.begin(), completions.end(),
                                           [](auto a, auto b) { return a.time < b.time; });
        if (next == completions.end() || next->time > deadline) {
            if (deadline != no_deadline) clock = deadline;
            return {};
        }
        clock = next->time;
        std::vector<DeviceCompletion> ready;
        for (const auto completion : completions) if (completion.time == clock) ready.push_back(completion);
        completions.erase(std::remove_if(completions.begin(), completions.end(),
                                        [this](auto completion) { return completion.time == clock; }),
                          completions.end());
        return ready;
    }

    Time clock = 0;
    Time delay = 19;
    std::optional<Time> unlock;
    std::optional<Address> busy_page;
    bool fail = false;
    bool reject = false;
    std::vector<DeviceCompletion> completions;
};

void sram_ports(const Memory::Observer& observe, bool split) {
    auto c = configuration();
    c.sram = {4, 0};
    if (split) c.sram_write = PortTiming{4, 0};
    c.tx_capacity = page_bytes;
    c.sram_capacity += c.tx_capacity;
    ControlledDevice device;
    auto oversized = c;
    oversized.sram_capacity -= page_bytes;
    expect_error<std::invalid_argument>([&] { Memory invalid(oversized, &device); },
                                        "SRAM accepted partitions larger than its capacity");
    Memory local_only(c, nullptr);
    expect_error<std::invalid_argument>([&] {
        local_only.writeback_page(0, 0, [](Time, bool) {});
    }, "Reserved TX capacity enabled writeback without a device");

    std::array<std::optional<Time>, 2> active;
    std::array<std::vector<std::pair<Time, Time>>, 2> intervals;
    std::array<Address, 2> transferred{};
    Memory m(c, &device, [&](const TraceEvent& event) {
        observe(event);
        const std::string_view name(event.event);
        const bool start = name == "sram_port_start" || name == "sram_read_start" || name == "sram_write_start";
        const bool end = name == "sram_port_end" || name == "sram_read_end" || name == "sram_write_end";
        if (!start && !end) return;
        const auto direction = name == "sram_write_start" || name == "sram_write_end" ? 1 : 0;
        if (start) {
            check(!active[direction], "Two SRAM transfers overlapped on one port");
            active[direction] = event.time;
        } else {
            check(active[direction].has_value(), "SRAM transfer ended without starting");
            intervals[direction].emplace_back(*active[direction], event.time);
            active[direction].reset();
            transferred[direction] += event.bytes;
        }
    });
    m.register_source(0, 3 * page_bytes);
    unsigned reads = 0, writes = 0;
    const auto read = [&](Time, bool ok) { check(ok, "SRAM read failed"); ++reads; };
    m.read(Route::direct, 0, page_bytes, read);
    m.run();
    check(reads == 1, "LHB warmup did not finish");
    m.read(Route::direct, 0, page_bytes, read);
    m.read(Route::direct, page_bytes, page_bytes, read);
    m.read(Route::staged, 2 * page_bytes, page_bytes, read);
    m.writeback_page(0, 3 * page_bytes, [&](Time, bool ok) { check(ok, "TX writeback failed"); ++writes; });
    m.run();
    const auto& counts = m.counters();
    check(reads == 4 && writes == 1 && counts.lhb_read == 3 * page_bytes && counts.lhb_write == 2 * page_bytes &&
          counts.rx_read == page_bytes && counts.rx_write == page_bytes &&
          counts.tx_read == page_bytes && counts.tx_write == page_bytes, "SRAM buffer traffic differs");
    check(transferred == (split ? std::array<Address, 2>{5 * page_bytes, 4 * page_bytes}
                                : std::array<Address, 2>{9 * page_bytes, 0}), "Incorrect SRAM port accounting");
    bool overlap = false;
    for (const auto& [read_start, read_end] : intervals[0]) {
        for (const auto& [write_start, write_end] : intervals[1])
            overlap |= std::max(read_start, write_start) < std::min(read_end, write_end);
    }
    check(overlap == split, "SRAM did not provide the configured read/write concurrency");
}

void timeline() {
    const auto run_at = [](Time origin) {
        Memory m(configuration(), nullptr);
        m.run(origin);
        std::vector<std::pair<Time, int>> seen;
        m.schedule(origin, EventPhase::arbitrate, [&] {
            seen.emplace_back(m.now() - origin, 3);
            m.schedule(m.now(), EventPhase::publish, [&] { seen.emplace_back(m.now() - origin, 4); });
        });
        m.schedule(origin, [&] { seen.emplace_back(m.now() - origin, 2); });
        m.schedule(origin, EventPhase::publish, [&] { seen.emplace_back(m.now() - origin, 1); });
        m.schedule(origin + 1, [&] { seen.emplace_back(m.now() - origin, 5); });
        m.run();
        return seen;
    };
    const std::vector<std::pair<Time, int>> expected{{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 5}};
    check(run_at(0) == expected && run_at((Time{1} << 53) + 1) == expected,
          "Same-tick phases or 1 fs interval changed under translation");
    check(cycle_time(1, 3'000'000'000ULL) == 333334 && cycle_time(3, 3'000'000'000ULL) == 1'000'000,
          "Cycle rounding should use cumulative cycles");
    expect_error<std::overflow_error>([] { add_time(no_deadline - 1, 1); }, "Clock accepted its sentinel");
    expect_error<std::overflow_error>([] { cycle_time(no_deadline, 1); }, "Cycle conversion overflow was lost");
    Memory m(configuration(), nullptr);
    m.run(5);
    expect_error<std::invalid_argument>([&] { m.schedule(4, [] {}); }, "Past event accepted");
    expect_error<std::invalid_argument>([&] { m.schedule(no_deadline, [] {}); }, "Event used the deadline sentinel");

    CreditPool first(2), second(2);
    const auto ticket = *first.reserve(2, 1);
    check(!first.reserve(1, 2), "Exhausted resource handed out a new ticket");
    expect_error<std::logic_error>([&] { second.release(ticket); }, "Foreign credit accepted");
    first.release(ticket);
    expect_error<std::logic_error>([&] { first.release(ticket); }, "Double release accepted");
    check(first.used() == 0 && second.used() == 0, "Credit leaked");
}

void fragmented(const Memory::Observer& observer) {
    std::vector<ReadSpan> delivered;
    std::vector<Time> arrival;
    std::vector<Time> accept;
    Time wire = 0, visible = 0;
    Memory m(configuration(), nullptr, [&](const auto& event) {
        if (observer) observer(event);
        const std::string_view name = event.event;
        if (name == "address_accept" && event.fragment && event.fragment->identity.consumer == 3)
            accept.push_back(event.time);
        if (event.link && name == "hbm_bus_end" && event.address == 200) wire = event.time;
        if (event.link && name == "hbm_write_visible") visible = event.time;
    });

    unsigned terminals = 0;
    const auto parent = m.submit({Route::hbm, AccessOperation::read, 0x9000, page_bytes - 16, 64, {2, 3, 7, 19}},
        [&](const AddressFragment& fragment, Time time) {
            check(fragment.fragment_id == delivered.size() && fragment.identity.version == 19 &&
                  fragment.identity.allocation == 7 && fragment.physical_address == fragment.backend.address,
                  "Read lost fragment identity or original version");
            delivered.push_back(fragment.logical);
            arrival.push_back(time);
        }, [&](Time time, RequestStatus status) {
            check(status == RequestStatus::completed && time == arrival.back(), "Unexpected read terminal");
            ++terminals;
        });
    m.submit({Route::hbm, AccessOperation::write, 0xa000, 200, 16},
        [&](const AddressFragment& fragment, Time time) {
            check(fragment.backend.address == 200 && wire < time && time == visible,
                  "Write was delivered before visibility");
        }, [&](Time, RequestStatus status) {
            check(status == RequestStatus::completed, "Write did not finish");
            ++terminals;
        });
    m.run();
    check(terminals == 2 && !m.cancel(parent) && delivered.size() == 3 &&
          delivered[0].bytes == 16 && delivered[1].bytes == 32 && delivered[2].bytes == 16 &&
          delivered[1].address == 0x9010 && delivered[2].address == 0x9030 &&
          accept.size() == 3 && accept[1] >= arrival[0] && accept[2] >= arrival[1] &&
          m.counters().hbm_local_read == 64 && m.counters().hbm_local_write == 16, "Partial handoff did not progress");
}

void partial_mask(const Memory::Observer& observer) {
    Memory m(configuration(), nullptr, observer);
    const AddressRequest masked{Route::hbm, AccessOperation::read, 0x5000, 256, 32,
                                {2, 1, 1, 3}, {{0, 8}, {16, 16}}};
    std::vector<ReadSpan> parts;
    unsigned terminal = 0;
    m.submit(masked, [&](const auto& part, Time) { parts.push_back(part.logical); },
        [&](Time, RequestStatus status) {
            check(status == RequestStatus::completed, "Masked request did not complete");
            ++terminal;
        });
    m.run();
    check(parts.size() == 2 && parts[0].address == 0x5000 && parts[0].bytes == 8 &&
          parts[1].address == 0x5010 && parts[1].bytes == 16 && terminal == 1 &&
          m.counters().hbm_local_read == 24, "Masked hole was read or delivered");
    auto invalid = masked;
    invalid.valid_ranges[1].address = 4;
    expect_error<std::invalid_argument>(
        [&] { m.submit(invalid, [](auto&, Time) {}, [](Time, RequestStatus) {}); },
        "An overlapping byte mask was accepted");
}

void shared_cancel(const Memory::Observer& observer) {
    ControlledDevice device;
    Memory m(configuration(64), &device, observer);
    m.register_source(0, page_bytes);
    unsigned delivered = 0, cancelled = 0, completed = 0;
    const AddressRequest request{Route::direct, AccessOperation::read, 0x4000, 64, 32};
    const auto a = m.submit(request, [](auto&, Time) { throw std::runtime_error("Cancelled share was delivered"); },
                            [&](Time, RequestStatus status) {
        check(status == RequestStatus::cancelled, "Missing cancellation terminal");
        ++cancelled;
    });
    m.submit(request, [&](const auto& fragment, Time) {
        check(fragment.replica && fragment.physical_address == fragment.replica->target_page + 64,
              "Merged consumer lost its replica location");
        ++delivered;
    }, [&](Time, RequestStatus status) {
        check(status == RequestStatus::completed, "Shared page was wrongly cancelled");
        ++completed;
    });
    m.schedule(1, [&] { check(m.cancel(a) && !m.cancel(a), "Cancellation not idempotent"); });
    m.run();
    check(cancelled == 1 && completed == 1 && delivered == 1 &&
          m.counters().hbf_submitted == 1 && m.counters().page_merges == 1,
          "Shared cancellation changed physical service");
    const auto pre_admission = m.submit(request,
        [](auto&, Time) { throw std::runtime_error("Pre-admission cancellation was delivered"); },
        [&](Time, RequestStatus status) {
            check(status == RequestStatus::cancelled, "Pre-admission request did not cancel");
            ++cancelled;
        });
    check(m.cancel(pre_admission), "Request could not be cancelled before admission");
    m.run();
    check(cancelled == 2 && m.counters().hbf_submitted == 1, "Pre-admission cancellation used device service");
}

void failure(const Memory::Observer& observer) {
    ControlledDevice device;
    device.fail = true;
    Memory m(configuration(64), &device, observer);
    m.register_source(0, 2 * page_bytes);
    unsigned terminals = 0;
    m.submit({Route::direct, AccessOperation::read, 100, page_bytes - 32, 96},
        [](auto&, Time) { throw std::runtime_error("Fragment was delivered after failure"); },
        [&](Time, RequestStatus status) {
            check(status == RequestStatus::failed && device.completions.empty(), "Failed request did not drain");
            ++terminals;
        });
    m.run();
    check(terminals == 1 && m.counters().hbf_submitted == 2 && m.counters().sdk_failures == 1,
          "Failure created extra work or terminal");
    device.fail = false;
    m.submit({Route::direct, AccessOperation::read, 500, 0, 32}, [](auto&, Time) {},
        [&](Time, RequestStatus status) {
            check(status == RequestStatus::completed, "Retry after a failed request did not succeed");
            ++terminals;
        });
    m.run();
    check(terminals == 2 && m.counters().hbf_submitted == 3, "Credit leaked after failure");
}

void busy_and_same_time(const Memory::Observer& observer) {
    ControlledDevice device;
    device.unlock = 3;
    bool outer_published = false, sdk_published = false, ready = false;
    Memory m(configuration(), &device, [&](const auto& event) {
        if (observer) observer(event);
        if (std::string_view(event.event) == "sdk_complete") sdk_published = true;
    });
    m.register_source(0, page_bytes);
    m.submit({Route::direct, AccessOperation::read, 0, 0, 32}, [](auto&, Time) {},
        [&](Time, RequestStatus status) { ready = status == RequestStatus::completed; });
    m.schedule(22, EventPhase::publish, [&] { outer_published = true; });
    m.schedule(22, EventPhase::notify, [&] {
        check(outer_published && sdk_published, "Notification ran before same-tick SDK/host publish");
    });
    m.run();
    check(ready && m.counters().sdk_busy == 1, "Busy with no accepted request did not retry");

    ControlledDevice concurrent;
    concurrent.unlock = 3;
    concurrent.busy_page = page_bytes;
    Time second_accept = 0;
    Memory parallel(configuration(64), &concurrent, [&](const auto& event) {
        if (std::string_view(event.event) == "sdk_accept" && event.address == page_bytes)
            second_accept = event.time;
    });
    parallel.register_source(0, 2 * page_bytes);
    parallel.read(Route::direct, 0, 32, [](Time, bool ok) { check(ok, "First accepted page failed"); });
    parallel.read(Route::direct, page_bytes, 32, [](Time, bool ok) { check(ok, "Second accepted page failed"); });
    parallel.run();
    check(second_accept == 3 && parallel.counters().sdk_busy == 1,
          "Busy retry waited for an unrelated accepted transaction");

    ControlledDevice stalled;
    stalled.unlock = no_deadline - 1;
    Memory inactive(configuration(), &stalled);
    inactive.register_source(0, page_bytes);
    inactive.read(Route::direct, 0, 32, [](Time, bool) {});
    inactive.run(9);
    stalled.unlock.reset();
    expect_error<std::logic_error>([&] { inactive.run(); }, "Permanently Busy request did not diagnose a stall");
}

void real_device(const Memory::Observer& observer) {
    SystemCDevice device;
    const auto cutoff = device.submission_cutoff();
    Memory m(configuration(64), &device, observer);
    m.register_source(0, 3 * page_bytes);
    unsigned finished = 0;
    bool rejected = false;
    m.submit({Route::direct, AccessOperation::read, 0x10000, 0, 32}, [](auto&, Time) {},
        [&](Time, RequestStatus status) { check(status == RequestStatus::completed, "SDK page failed"); ++finished; });
    m.run();
    m.schedule(cutoff - 1, [&] {
        m.submit({Route::direct, AccessOperation::read, 0x11000, page_bytes, 32}, [](auto&, Time) {},
            [&](Time time, RequestStatus status) {
                check(time > cutoff && status == RequestStatus::completed, "Accepted SDK page did not drain");
                ++finished;
            });
    });
    m.schedule(cutoff, [&] {
        m.submit({Route::direct, AccessOperation::read, 0x12000, 2 * page_bytes, 32}, [](auto&, Time) {},
            [&](Time time, RequestStatus status) {
                check(time == cutoff && status == RequestStatus::failed, "SDK did not enforce exclusive cutoff");
                rejected = true;
            });
    });
    m.run();
    check(finished == 2 && rejected && m.counters().hbf_submitted == 2, "SDK threshold test counts differ");
}

}  // namespace

int sc_main(int argc, char** argv) {
    check(argc == 2 || argc == 3, "Expected a scenario and optional CSV output");
    std::ofstream log;
    if (argc == 3) {
        log.open(argv[2]);
        check(bool(log), "Cannot write trace");
        log << "time_fs,round,phase,event,route,request_or_resource,address,bytes,parent,fragment,credit_pool,ticket,used\n";
    }
    const auto observe = [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "sdk_failure")
            check(event.phase == EventPhase::publish, "SDK rejection was published in the wrong phase");
        if (argc != 3) return;
        log << event.time << ',' << event.round << ',' << static_cast<unsigned>(event.phase) << ','
            << event.event << ',' << static_cast<unsigned>(event.route) << ',' << event.request_id << ','
            << event.address << ',' << event.bytes << ',';
        if (event.link) log << event.link->request_id << ',' << event.link->fragment_id;
        else log << ',';
        log << ',';
        if (event.credit) log << static_cast<unsigned>(event.credit->resource) << ',' << event.credit->ticket
                              << ',' << event.credit->occupied;
        else log << ",,";
        log << '\n';
    };
    const std::string_view mode(argv[1]);
    if (mode == "time") timeline();
    else if (mode == "fragments") fragmented(observe);
    else if (mode == "mask") partial_mask(observe);
    else if (mode == "cancel") shared_cancel(observe);
    else if (mode == "failure") failure(observe);
    else if (mode == "busy") busy_and_same_time(observe);
    else if (mode == "sdk") real_device(observe);
    else if (mode == "sram-shared" || mode == "sram-1r1w") sram_ports(observe, mode == "sram-1r1w");
    else throw std::invalid_argument("Unknown contract test");
    return 0;
}
