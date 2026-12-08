#pragma once

#include "memory.hpp"

#include <algorithm>
#include <array>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <type_traits>

namespace hbf_hybrid::attention_trace {

constexpr unsigned heads = 32;
constexpr unsigned tile = 128;
constexpr unsigned warps = 8;
constexpr unsigned threads = 32 * warps;
constexpr Address stack_window = 1024;
constexpr Address stack_slot_bytes = stack_window * threads;
constexpr Address sector_bytes = 32;
constexpr char magic[] = "HBF-ATTENTION-WARP-1";
constexpr char template_magic[] = "HBF-ATTENTION-CTA--1";
static_assert(sizeof(magic) == sizeof(template_magic));

enum Object : std::uint32_t { q, k, v, out, prefix_k, prefix_v, qo, kv, indices, stack, objects };
enum Flags : std::uint32_t { store = 1, skip_l1 = 2, last_use = 4 };
constexpr std::array<const char*, objects> names{
    "q", "k", "v", "out", "prefix_k", "prefix_v", "qo_indptr", "kv_indptr", "kv_indices", "stack"
};

struct Packet {
    Object object;
    std::uint32_t flags;
    std::vector<ReadSpan> spans;

    bool operator==(const Packet& other) const {
        if (object != other.object || flags != other.flags || spans.size() != other.spans.size()) return false;
        for (std::size_t i = 0; i < spans.size(); ++i) {
            if (spans[i].address != other.spans[i].address || spans[i].bytes != other.spans[i].bytes) return false;
        }
        return true;
    }
};

struct Instruction {
    std::uint32_t packet;
    std::uint32_t phase;
    std::uint32_t pc;
    std::uint32_t mask;
};

struct Program {
    unsigned tokens = 0;
    unsigned past = 0;
    std::array<Address, objects> bounds{};
    std::array<Address, objects> strides{};
    std::vector<Packet> packets;
    std::vector<std::array<std::vector<Instruction>, warps>> ctas;

    std::vector<std::vector<std::uint32_t>> patterns;
    std::vector<std::array<std::vector<std::uint32_t>, warps>> phase_templates;

    bool compact() const { return !patterns.empty(); }
    unsigned cta_count() const { return ((tokens + tile - 1) / tile) * heads; }
    const Packet* peek_packet(unsigned cta, unsigned warp, unsigned phase, std::size_t cursor) const {
        if (compact()) {
            const auto& pattern = patterns[phase_templates[cta][warp][phase]];
            return cursor < pattern.size() ? &packets[pattern[cursor]] : nullptr;
        }
        const auto& stream = ctas[cta][warp];
        return cursor < stream.size() && stream[cursor].phase == phase
            ? &packets[stream[cursor].packet] : nullptr;
    }

    unsigned prefix_panels() const { return (past + tile - 1) / tile; }
    unsigned phase_count(unsigned cta) const { return 2 * (prefix_panels() + cta / heads + 1) + 2; }
};

template <typename T>
T read_value(std::istream& in) {
    static_assert(std::is_integral_v<T>);
    T result{};
    if (!in.read(reinterpret_cast<char*>(&result), sizeof(result))) throw std::runtime_error("Truncated Attention trace");
    return result;
}

template <typename T>
void write_value(std::ostream& out, T value) {
    static_assert(std::is_integral_v<T>);
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

inline void write_catalog(std::ostream& out, const Program& program, const char* header) {
    out.write(header, sizeof(magic));
    write_value(out, program.tokens);
    write_value(out, program.past);
    for (auto bound : program.bounds) write_value(out, bound);
    for (auto stride : program.strides) write_value(out, stride);
    write_value(out, static_cast<std::uint32_t>(program.packets.size()));
    for (const auto& packet : program.packets) {
        write_value(out, static_cast<std::uint32_t>(packet.object));
        write_value(out, packet.flags);
        write_value(out, static_cast<std::uint32_t>(packet.spans.size()));
        for (auto span : packet.spans) {
            write_value(out, span.address);
            write_value(out, span.bytes);
        }
    }
}

inline void write(std::ostream& out, const Program& program) {
    write_catalog(out, program, magic);
    for (const auto& cta : program.ctas) {
        for (const auto& warp : cta) {
            write_value(out, static_cast<std::uint32_t>(warp.size()));
            for (auto op : warp) {
                write_value(out, op.packet);
                write_value(out, op.phase);
                write_value(out, op.pc);
                write_value(out, op.mask);
            }
        }
    }
    if (!out) throw std::runtime_error("Failed to write Attention trace");
}

inline Program read(std::istream& in) {
    char ident[sizeof(magic)];
    if (!in.read(ident, sizeof(ident))) throw std::runtime_error("Missing Attention trace header");
    const bool compact = std::equal(std::begin(ident), std::end(ident), std::begin(template_magic));
    if (!compact && !std::equal(std::begin(ident), std::end(ident), std::begin(magic)))
        throw std::runtime_error("Unsupported Attention trace");
    Program plan;
    plan.tokens = read_value<unsigned>(in);
    plan.past = read_value<unsigned>(in);
    if (!plan.tokens || plan.tokens > 40960 || plan.past > 40960 - plan.tokens)
        throw std::runtime_error("Invalid Attention trace shape");
    for (auto& bound : plan.bounds) bound = read_value<Address>(in);
    for (auto& stride : plan.strides) stride = read_value<Address>(in);
    const auto n = read_value<std::uint32_t>(in);
    if (!n || n > 100'000'000) throw std::runtime_error("Invalid Attention packet count");
    plan.packets.reserve(n);
    for (unsigned id = 0; id < n; ++id) {
        const auto object = read_value<std::uint32_t>(in);
        const auto flags = read_value<std::uint32_t>(in);
        const auto count = read_value<std::uint32_t>(in);
        if (object >= objects || flags >= 8 || !count || count > 1024)
            throw std::runtime_error("Invalid Attention packet");
        Packet packet{static_cast<Object>(object), flags, {}};
        Address end = 0;
        for (unsigned i = 0; i < count; ++i) {
            ReadSpan span{read_value<Address>(in), read_value<Address>(in)};
            if (span.address < end || !span.bytes || span.address % sector_bytes || span.bytes % sector_bytes ||
                span.address > plan.bounds[object] || span.bytes > plan.bounds[object] - span.address)
                throw std::runtime_error("Invalid Attention sector range");
            end = span.address + span.bytes;
            packet.spans.push_back(span);
        }
        plan.packets.push_back(std::move(packet));
    }
    if (compact) {
        const auto pattern_count = read_value<std::uint32_t>(in);
        if (!pattern_count || pattern_count > 100'000'000)
            throw std::runtime_error("Invalid Attention phase-pattern count");
        plan.patterns.resize(pattern_count);
        for (auto& pattern : plan.patterns) {
            const auto length = read_value<std::uint32_t>(in);
            if (length > 2'000'000) throw std::runtime_error("Invalid Attention phase-pattern length");
            pattern.reserve(length);
            for (unsigned i = 0; i < length; ++i) {
                const auto packet = read_value<std::uint32_t>(in);
                if (packet >= n) throw std::runtime_error("Unknown Attention packet in a phase");
                pattern.push_back(packet);
            }
        }
        plan.phase_templates.resize(plan.cta_count());
        for (unsigned c = 0; c < plan.cta_count(); ++c) {
            for (auto& warp : plan.phase_templates[c]) {
                warp.reserve(plan.phase_count(c));
                for (unsigned i = 0; i < plan.phase_count(c); ++i) {
                    const auto pattern = read_value<std::uint32_t>(in);
                    if (pattern >= pattern_count) throw std::runtime_error("Unknown Attention phase pattern");
                    warp.push_back(pattern);
                }
            }
        }
    } else {
        plan.ctas.resize(plan.cta_count());
        for (unsigned c = 0; c < plan.ctas.size(); ++c) {
            for (auto& warp : plan.ctas[c]) {
                const auto count = read_value<std::uint32_t>(in);
                if (!count || count > 2'000'000) throw std::runtime_error("Invalid Attention warp length");
                warp.reserve(count);
                for (unsigned i = 0; i < count; ++i) {
                    Instruction op{read_value<std::uint32_t>(in), read_value<std::uint32_t>(in),
                                   read_value<std::uint32_t>(in), read_value<std::uint32_t>(in)};
                    if (op.packet >= plan.packets.size() || op.phase >= plan.phase_count(c) ||
                        (!warp.empty() && op.phase < warp.back().phase) || !op.mask)
                        throw std::runtime_error("Invalid Attention warp instruction");
                    warp.push_back(op);
                }
            }
        }
    }
    if (in.peek() != std::istream::traits_type::eof()) throw std::runtime_error("Unexpected data after Attention trace");
    return plan;
}

}  // namespace hbf_hybrid::attention_trace
