#include "memory.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace hbf_hybrid;

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Config setup(bool grouped) {
    Config config{};
    config.hbm = {10, 0};
    config.sram = {10, 0};
    config.hbm_capacity = config.hbm_local_bytes = page_bytes;
    if (grouped) config.hbm_channels = HbmChannelConfig{2, 256, 11 * fs_per_ns, 7 * fs_per_ns};
    return config;
}

std::array<Time, 2> mixed(bool grouped, Address write_address) {
    Memory memory(setup(grouped), nullptr);
    std::array<Time, 2> finish{};
    memory.write_local(write_address, 256, [&](Time at, bool ok) {
        check(ok && !finish[0], "Local write did not complete exactly once");
        finish[0] = at;
    });
    memory.read(Route::hbm, 0, 256, [&](Time at, bool ok) {
        check(ok && !finish[1], "Local read did not complete exactly once");
        finish[1] = at;
    });
    memory.run();
    check(memory.counters().hbm_local_read == 256 && memory.counters().hbm_local_write == 256 &&
          memory.counters().gpu_return == 256, "Grouped HBM lost or duplicated bytes");
    return finish;
}

}  // namespace

int main() {
    const auto legacy_same = mixed(false, 512);
    const auto legacy_separate = mixed(false, 256);
    const auto grouped_same = mixed(true, 512);
    const auto grouped_separate = mixed(true, 256);
    check(legacy_same == legacy_separate, "Legacy HBM must remain address-independent");
    check(grouped_same[1] - grouped_same[0] - grouped_separate[1] == 7 * fs_per_ns,
          "Missing write-to-read turnaround");
    check(grouped_separate[0] == grouped_separate[1], "Separate HBM groups failed to run concurrently");

    std::array<Address, 2> bytes{};
    Memory memory(setup(true), nullptr, [&](const TraceEvent& event) {
        if (std::string_view(event.event) == "hbm_group_end") bytes.at(event.request_id) += event.bytes;
    });
    Time read_finish = 0;
    memory.read(Route::hbm, 240, 64, [&](Time at, bool ok) {
        check(ok && !read_finish, "Split read did not join exactly once");
        read_finish = at;
    });
    memory.run();
    check(bytes == std::array<Address, 2>{16, 48} && read_finish > 0, "Stripe byte mapping is incorrect");
    // The idle interval already covered the direction turnaround.
    const auto start = read_finish + 100 * fs_per_ns;
    memory.run(start);
    Time write_finish = 0;
    memory.write_local(0, 256, [&](Time at, bool ok) {
        check(ok, "Idle write failed");
        write_finish = at;
    });
    memory.run();
    check(write_finish - start == grouped_separate[0], "An idle channel charged an extra turnaround");
    std::cout << "variant,layout,write_ns,read_ns\n";
    const auto report = [](const char* variant, const char* layout, std::array<Time, 2> finish) {
        std::cout << variant << ',' << layout << ','
                  << static_cast<double>(finish[0]) / fs_per_ns << ','
                  << static_cast<double>(finish[1]) / fs_per_ns << '\n';
    };
    report("legacy", "same", legacy_same);
    report("legacy", "separate", legacy_separate);
    report("groups", "same", grouped_same);
    report("groups", "separate", grouped_separate);
}
