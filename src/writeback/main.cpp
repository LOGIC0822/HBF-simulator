#include "writeback.hpp"

#include <systemc>

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using hbf::writeback::Config;
using hbf::writeback::Page;
using hbf::writeback::TxMedium;

constexpr std::string_view usage =
    "Usage: hbf_kv_save_benchmark WORKLOAD_CSV TX_PAGES DEVICE_CREDITS EVENT_CSV [sram|hbm]";
constexpr std::string_view generic_header = "source_page,target_page,valid_bytes";
constexpr std::string_view legacy_header = "page_id,layer,kind,source_page,valid_bytes";

struct KvMetadata {
    unsigned layer;
    char kind;
};

struct Workload {
    bool legacy;
    std::vector<Page> pages;
    std::vector<KvMetadata> kv;
};

std::uint64_t unsigned_field(std::string_view value, const char* name) {
    std::uint64_t number = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error(std::string("Invalid ") + name);
    }
    return number;
}

void strip_cr(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

Page generic_page(const std::string& line) {
    const auto first = line.find(',');
    const auto second = first == std::string::npos ? first : line.find(',', first + 1);
    if (second == std::string::npos) {
        throw std::runtime_error("Expected source_page,target_page,valid_bytes");
    }
    const std::string_view row(line);
    const auto source = unsigned_field(row.substr(0, first), "source_page");
    const auto target = unsigned_field(row.substr(first + 1, second - first - 1), "target_page");
    const auto valid = unsigned_field(row.substr(second + 1), "valid_bytes");
    if (!valid || valid > hbf::writeback::page_bytes) {
        throw std::runtime_error("valid_bytes must be between 1 and 4096");
    }
    return {source, target, static_cast<unsigned>(valid)};
}

void append_legacy(Workload& workload, const std::string& line) {
    std::istringstream row(line);
    std::uint64_t id, source;
    unsigned layer, valid;
    char kind;
    char comma1, comma2, comma3, comma4;
    if (!(row >> id >> comma1 >> layer >> comma2 >> kind >> comma3 >> source >> comma4 >> valid) ||
        comma1 != ',' || comma2 != ',' || comma3 != ',' || comma4 != ',' ||
        id != workload.pages.size() || (kind != 'K' && kind != 'V') ||
        !valid || valid > hbf::writeback::page_bytes) {
        throw std::runtime_error("Invalid legacy KV row");
    }
    workload.pages.push_back({source, id, valid});
    workload.kv.push_back({layer, kind});
}

Workload read_workload(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open workload");
    std::string line;
    std::getline(input, line);
    strip_cr(line);
    if (line != generic_header && line != legacy_header) {
        throw std::runtime_error("Expected a generic page CSV or a legacy KV CSV");
    }
    Workload workload{line == legacy_header, {}, {}};
    unsigned line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        strip_cr(line);
        try {
            if (workload.legacy) {
                append_legacy(workload, line);
            } else {
                workload.pages.push_back(generic_page(line));
            }
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("Workload line " + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (!input.eof()) throw std::runtime_error("Cannot read workload");
    return workload;
}

}  // namespace

int sc_main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n' << "Generic CSV header: " << generic_header << '\n'
                      << "Legacy KV CSV header: " << legacy_header << '\n';
            return 0;
        }
        if (argc != 5 && argc != 6) throw std::runtime_error(std::string(usage));
        Config config{unsigned_field(argv[2], "TX pages"), unsigned_field(argv[3], "device credits")};
        const std::string_view backend = argc == 6 ? argv[5] : "sram";
        if (backend != "sram" && backend != "hbm") throw std::runtime_error("Invalid TX buffer backend");
        if (backend == "hbm") config.medium = TxMedium::hbm;
        if (const char* value = std::getenv("HBF_EXPERIMENT_HBM_B_PER_NS")) {
            config.hbm_bytes_per_ns = unsigned_field(value, "HBF_EXPERIMENT_HBM_B_PER_NS");
        }
        const auto workload = read_workload(argv[1]);
        std::ofstream trace(argv[4]);
        if (!trace) throw std::runtime_error("Cannot open event trace");

        trace << (workload.legacy ? "page_id,layer,kind,source_page,valid_bytes"
                                  : "page_id,source_page,target_page,valid_bytes");
        trace << ",reserve_fs,submit_fs,ack_fs,tx_occupancy_at_ack\n";
        const auto stats = hbf::writeback::run(config, workload.pages, [&](const auto& completion) {
            const auto id = completion.page_id;
            const auto& page = workload.pages[id];
            trace << id << ',';
            if (workload.legacy) {
                const auto& kv = workload.kv[id];
                trace << kv.layer << ',' << kv.kind << ',' << page.source_page;
            } else {
                trace << page.source_page << ',' << page.target_page;
            }
            trace << ',' << page.valid_bytes << ',' << completion.reserve_fs << ','
                  << completion.submit_fs << ',' << completion.ack_fs << ','
                  << completion.tx_occupancy_at_ack << '\n';
        });
        if (!trace.flush()) throw std::runtime_error("Cannot flush trace");

        std::cout << "pages,valid_bytes,wire_bytes,tx_pages,device_credits,peak_tx_pages,busy_retries,completion_fs,backend,hbm_traffic_bytes,sram_traffic_bytes\n"
                  << workload.pages.size() << ',' << stats.valid_bytes << ',' << stats.wire_bytes << ','
                  << config.tx_pages << ',' << config.device_credits << ',' << stats.peak_tx_pages << ','
                  << stats.busy_retries << ',' << stats.completion_fs << ',' << backend << ','
                  << stats.hbm_traffic_bytes << ',' << stats.sram_traffic_bytes << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
