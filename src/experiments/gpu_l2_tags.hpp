#pragma once

#include "memory.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <istream>
#include <list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace hbf_hybrid {

struct GpuL2AddressLocation {
    unsigned partition;
    std::size_t set;
    std::int64_t peer_set;  // -1 when a peer copy was not characterized.
};
using GpuL2AddressMap = std::unordered_map<Address, GpuL2AddressLocation>;

// Each row gives the line byte address, home partition, home set and peer set.
inline std::shared_ptr<const GpuL2AddressMap> read_gpu_l2_address_map(std::istream& input) {
    auto map = std::make_shared<GpuL2AddressMap>();
    while (input >> std::ws && !input.eof()) {
        Address address;
        GpuL2AddressLocation location;
        if (!(input >> address >> location.partition >> location.set >> location.peer_set))
            throw std::invalid_argument("Invalid GPU L2 address map row");
        if (!map->emplace(address, location).second)
            throw std::invalid_argument("Duplicate address in GPU L2 address map");
    }
    if (map->empty()) throw std::invalid_argument("Empty GPU L2 address map");
    return map;
}

enum class GpuL2Replication { both, peer_hits, fills, none };

struct GpuL2Geometry {
    unsigned partitions = 1;
    unsigned ways = 0;  // Zero gives one fully associative set per partition.
    Address partition_xor_mask = 0;
    std::shared_ptr<const GpuL2AddressMap> address_map{};
    std::optional<std::uint64_t> page_placement_seed{};
    bool accelsim_a100 = false;
    GpuL2Replication replication = GpuL2Replication::both;
    bool a100_slices = false;
    bool compact_tags = false;  // Host storage only. Requires 16 ways.
};

// A line occupies one tag slot even if only one of its sectors has been filled.
// The two coherent partitions can hold separate copies of the same sector.
class GpuL2Tags {
public:
    using Mask = std::uint32_t;
    static constexpr Address line_bytes = 128;
    static constexpr Address sector_bytes = 32;
    static constexpr unsigned slices_per_partition = 40;
    static constexpr unsigned sets_per_slice = 256;

    GpuL2Tags(Address capacity, GpuL2Geometry geometry) : geometry_(geometry) {
        if (geometry.partitions != 1 && geometry.partitions != 2)
            throw std::invalid_argument("GPU L2 geometry requires one or two partitions");
        if (!geometry.address_map && !geometry.accelsim_a100 &&
            ((geometry.partitions == 2) != bool(geometry.partition_xor_mask) ||
             geometry.partition_xor_mask % line_bytes))
            throw std::invalid_argument("Invalid GPU L2 partition mapping");
        const auto bytes_per_partition = line_bytes * geometry.partitions;
        if (!capacity || capacity % bytes_per_partition)
            throw std::invalid_argument("GPU L2 capacity must hold complete lines in each partition");
        const auto lines = capacity / bytes_per_partition;
        ways_ = geometry.ways ? geometry.ways : lines;
        if (lines % ways_) throw std::invalid_argument("GPU L2 ways do not divide the partition");
        if (geometry.page_placement_seed &&
            (geometry.address_map || capacity != (40ULL << 20) || geometry.partitions != 2 ||
             ways_ != 16 || geometry.partition_xor_mask != 0x122000))
            throw std::invalid_argument("Page placement requires the A100 40 MiB, two-partition, 16-way geometry");
        if (geometry.accelsim_a100 &&
            (geometry.address_map || geometry.page_placement_seed || capacity != (40ULL << 20) ||
             geometry.partitions != 2 || ways_ != 16 || geometry.partition_xor_mask))
            throw std::invalid_argument("Accel-Sim A100 requires 40 MiB, two partitions, 16 ways and no partition XOR mask");
        if (geometry.a100_slices &&
            (geometry.address_map || geometry.accelsim_a100 || geometry.page_placement_seed ||
             geometry.partitions != 2 || ways_ != 16 || lines / ways_ != slices_per_partition * sets_per_slice))
            throw std::invalid_argument("A100 slice mapping requires 40 MiB, two partitions and 16 ways");
        if (geometry.address_map) {
            if (geometry.address_map->empty()) throw std::invalid_argument("Empty GPU L2 address map");
            for (const auto& [base, location] : *geometry.address_map) {
                if (base % line_bytes || location.partition >= geometry.partitions || location.set >= lines / ways_ ||
                    location.peer_set < -1 || (location.peer_set >= 0 &&
                        (geometry.partitions == 1 || Address(location.peer_set) >= lines / ways_)))
                    throw std::invalid_argument("GPU L2 address map does not match the geometry");
            }
        }
        for (unsigned i = 0; i < geometry.partitions; ++i) {
            if (geometry.compact_tags) {
                if (ways_!=16) throw std::invalid_argument("Compact tag sets require 16 ways");
                banks_[i].compact.resize(lines/ways_);
            } else {
                banks_[i].sets.resize(lines / ways_);
                banks_[i].tags.reserve(lines);
            }
        }
    }

    template<typename Evict>
    void fill(Route route, Address address, Mask mask, int requester, Evict evict, bool streaming = false) {
        const auto [key, sector] = sector_key(route, address);
        const auto home = partition(address);
        put(home, key, sector, mask, evict, streaming);
        const auto copy_on_fill = geometry_.replication == GpuL2Replication::both ||
                                  geometry_.replication == GpuL2Replication::fills;
        if (copy_on_fill && requester >= 0 && unsigned(requester) != home)
            put(unsigned(requester), key, sector, mask, evict, streaming);
    }

    // A single-use row is sector-aligned and stays in one line. The other
    // sectors have the same victim, home and recency update as the first.
    template<typename Evict>
    void fill_once(Route route, Address address, Address bytes, int requester, Evict evict) {
        if (!bytes || address%sector_bytes || bytes%sector_bytes || bytes>line_bytes-address%line_bytes)
            throw std::invalid_argument("Single-use fill must cover whole sectors in one line");
        const auto [key, sector]=sector_key(route,address);
        const auto home=partition(address);
        const auto count=unsigned(bytes/sector_bytes);
        put(home,key,sector,~Mask{0},evict,false,count);
        const bool copy=geometry_.replication==GpuL2Replication::both ||
                        geometry_.replication==GpuL2Replication::fills;
        if (copy && requester>=0 && unsigned(requester)!=home)
            put(unsigned(requester),key,sector,~Mask{0},evict,false,count);
    }

    // Inspect the same victim(s) that put() will choose. No validity or recency changes.
    template<typename Dirty>
    bool needs_writeback(Route route, Address address, int requester, Dirty dirty,
                         bool peer_only = false) const {
        const auto key = sector_key(route, address).first;
        const auto home = partition(address);
        const auto copy_on_fill = geometry_.replication == GpuL2Replication::both ||
                                  geometry_.replication == GpuL2Replication::fills;
        std::array<std::optional<Line>, 2> victims{};
        for (unsigned bank = 0; bank < geometry_.partitions; ++bank) {
            const bool selected = peer_only ? int(bank) == requester
                : bank == home || (copy_on_fill && int(bank) == requester);
            if (!selected || peek(bank,key)) continue;
            victims[bank] = victim(bank,set_index(bank,key.base));
        }
        for (unsigned bank = 0; bank < geometry_.partitions; ++bank) {
            if (!victims[bank]) continue;
            const auto& victim = *victims[bank];
            const auto& gone = *peek(bank,victim);
            const unsigned peer_bank = 1 - bank;
            const auto* peer = peek(peer_bank,victim);
            const bool peer_keeps = peer &&
                                    (!victims[peer_bank] || !(*victims[peer_bank] == victim));
            for (unsigned i = 0; i < gone.sectors.size(); ++i) {
                const auto mask = peer_keeps ? (gone.sectors[i] & ~peer->sectors[i]) : gone.sectors[i];
                if (mask && dirty(victim.route, victim.base + i * sector_bytes, mask)) return true;
            }
        }
        return false;
    }

    Mask peer_hit_mask(Route route, Address address, Mask mask, int requester) {
        const auto [key, sector] = sector_key(route, address);
        const auto local = request_partition(address, requester);
        const auto compact=geometry_.compact_tags && geometry_.a100_slices;
        const auto set=compact ? set_index(local,key.base) : 0;
        const auto probe=[&](unsigned bank) {
            return compact ? banks_[bank].compact[set].find(key) : lookup(bank,key);
        };
        const auto touch=[&](unsigned bank,Tag& tag) {
            if (compact) banks_[bank].compact[set].refresh(tag);
            else refresh(bank,key,tag);
        };
        if (auto* found = probe(local)) {
            const auto local_mask = mask & found->sectors[sector];
            if (local_mask) {
                touch(local,*found);
                trace("tag_local_hit", key, sector, local_mask, local);
            }
            mask &= ~local_mask;
        }
        if (!mask) return 0;
        auto* peer = probe(1-local);
        if (!peer || (mask & ~peer->sectors[sector]))
            throw std::logic_error("GPU L2 sector marked valid without a resident tag");
        touch(1-local,*peer);
        trace("tag_peer_hit", key, sector, mask, 1 - local);
        return mask;
    }

    bool copies_peer_hits() const {
        return geometry_.replication == GpuL2Replication::both ||
               geometry_.replication == GpuL2Replication::peer_hits;
    }

    template<typename Evict>
    void publish_peer_hit(Route route, Address address, Mask mask, unsigned target, Evict evict) {
        const auto [key, sector] = sector_key(route, address);
        put(target, key, sector, mask, evict);
    }

    void discard(Route route, Address address, Mask mask) {
        const auto [key, sector] = sector_key(route, address);
        for (unsigned index = 0; index < geometry_.partitions; ++index) {
            auto* found=lookup(index,key);
            if (!found) continue;
            auto& tag=*found;
            trace("tag_discard", key, sector, tag.sectors[sector] & mask, index);
            tag.sectors[sector] &= ~mask;
            if (!(tag.sectors[0] | tag.sectors[1] | tag.sectors[2] | tag.sectors[3])) {
                remove_tag(index,key,tag);
            }
        }
    }

    bool accepts_requester(int requester) const {
        return requester == -1 || (requester >= 0 && unsigned(requester) < geometry_.partitions);
    }

    using Observer = std::function<void(const char*, Route, Address, Mask, unsigned, unsigned, std::size_t)>;
    void observe(Observer observer) { observer_ = std::move(observer); }
    void protect(Route route, Address address) {
        const auto [key, sector] = sector_key(route, address);
        for (unsigned bank = 0; bank < geometry_.partitions; ++bank)
            if (auto* tag = lookup(bank, key)) {
                tag->protected_line = true;
                has_priority_ = true;
                trace("tag_priority", key, sector, tag->sectors[sector], bank);
            }
    }
    std::size_t set(Address address, int requester) const {
        return set_index(request_partition(address, requester), address - address % line_bytes);
    }
    // Rebuild backing data for a previously read-only range. Inspect both
    // banks in place, without probing through the replacement policy. A
    // compressed line has one representative mask in each resident bank.
    bool compact_storage() const { return geometry_.compact_tags; }
    // Check every sector in each partition separately. Equal union masks
    // alone would hide a partial copy in the other partition.
    bool collapse_full_lines(Route route, Address begin, Address end) {
        if (!compact_storage()) return false;
        std::vector<Tag*> full;
        for (auto& bank:banks_) for (auto& set:bank.compact)
            for (unsigned ways=set.used; ways; ways&=ways-1) {
                const unsigned w=__builtin_ctz(ways);
                const auto line=set.line(w);
                if (line.route!=route || line.base<begin || line.base>=end) continue;
                auto& tag=set.tags[w];
                for (auto mask:tag.sectors) if (mask!=~Mask{0}) return false;
                full.push_back(&tag);
            }
        for (auto* tag:full)
            std::fill(tag->sectors.begin()+1,tag->sectors.end(),0);
        return true;
    }
    template<typename Visit>
    void expand_resident(Route route, Address begin, Address end, bool whole, Visit visit) {
        if (!compact_storage()) throw std::logic_error("Expected compact cache tags");
        for (auto& bank : banks_) for (auto& set : bank.compact) {
            for (unsigned ways=set.used; ways; ways&=ways-1) {
                const unsigned w=__builtin_ctz(ways);
                const auto line=set.line(w);
                if (line.route!=route || line.base<begin || line.base>=end) continue;
                auto& masks=set.tags[w].sectors;
                if (whole) masks.fill(masks[0]);
                for (unsigned i=0;i<masks.size();++i)
                    if (masks[i]) visit(line.base+i*sector_bytes,masks[i]);
            }
        }
    }
    unsigned partitions() const { return geometry_.partitions; }
    void set_replication(GpuL2Replication replication) { geometry_.replication = replication; }

    unsigned request_partition(Address address, int requester) const {
        return requester < 0 ? partition(address) : unsigned(requester);
    }

    unsigned slice(Address address, int requester) const {
        const auto bank = request_partition(address, requester);
        return bank * slices_per_partition + set_index(bank, address - address % line_bytes) / sets_per_slice;
    }

private:
    struct Line {
        Route route;
        Address base;
        bool operator==(const Line& other) const { return route == other.route && base == other.base; }
    };
    struct Hash {
        std::size_t operator()(Line line) const { return line.base / line_bytes * 3 + unsigned(line.route); }
    };
    using Recency = std::list<Line>;
    struct Tag {
        std::array<Mask, line_bytes / sector_bytes> sectors{};
        Recency::iterator position;
        bool protected_line = false;
    };
    struct Set { Recency lru; };
    // Keep the 16 keys contiguous. LRU moves only byte-sized way indices.
    // Aligned bases leave room for the route and a nonzero validity marker.
    struct alignas(64) CompactSet {
        std::array<unsigned char,16> order{}; // MRU ... LRU
#ifdef __SSE2__
        // A byte comparison filters candidates only. Always check the full
        // address and route, including when two ways share a fingerprint.
        std::array<unsigned char,16> fingerprints{};
        static unsigned char fingerprint(Line key) {
            return static_cast<unsigned char>((key.base>>7) ^ (key.base>>17) ^ (key.base>>25));
        }
        static unsigned matches(const unsigned char* bytes, unsigned char value) {
            const auto fields=_mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes));
            return _mm_movemask_epi8(_mm_cmpeq_epi8(fields,_mm_set1_epi8(static_cast<char>(value))));
        }
#endif
        std::array<Address,16> keys{};
        unsigned used=0, size=0;
        std::array<Tag,16> tags{};

        static Address encode(Line key) { return key.base | (1u+unsigned(key.route)); }
        const Tag* find(Line key) const {
            const auto wanted=encode(key);
#ifdef __SSE2__
            unsigned candidates=matches(fingerprints.data(),fingerprint(key)) & used;
            while (candidates) {
                const auto i=unsigned(__builtin_ctz(candidates));
                if (keys[i]==wanted) return &tags[i];
                candidates &= candidates-1;
            }
#else
            for (unsigned i=0;i<16;++i)
                if (keys[i]==wanted) return &tags[i];
#endif
            return nullptr;
        }
        Tag* find(Line key) {
            return const_cast<Tag*>(static_cast<const CompactSet&>(*this).find(key));
        }
        unsigned rank(unsigned way) const {
#ifdef __SSE2__
            const auto positions=matches(order.data(),way) & ((1u<<size)-1);
            if (positions) return unsigned(__builtin_ctz(positions));
#else
            for (unsigned i=0;i<size;++i) if (order[i]==way) return i;
#endif
            throw std::logic_error("Missing way in cache recency order");
        }
        void refresh(const Tag& tag) {
            const auto way=unsigned(&tag-tags.data());
            if (order[0]==way) return;
            const auto pos=rank(way);
            std::memmove(order.data()+1,order.data(),pos);
            order[0]=way;
        }
        void erase(const Tag& tag) {
            const auto way=unsigned(&tag-tags.data());
            const auto pos=order[size-1]==way ? size-1 : rank(way);
            --size;
            std::memmove(order.data()+pos,order.data()+pos+1,size-pos);
            used &= ~(1u<<way);
            keys[way]=0;
        }
        Tag& insert(Line key,bool streaming) {
            if (size==16) throw std::logic_error("Full compact tag set");
            const auto way=unsigned(__builtin_ctz(~used));
            used |= 1u<<way;
            keys[way]=encode(key);
#ifdef __SSE2__
            fingerprints[way]=fingerprint(key);
#endif
            if (!streaming) std::memmove(order.data()+1,order.data(),size);
            order[streaming ? size : 0]=way;
            ++size;
            tags[way]=Tag{};
            return tags[way];
        }
        unsigned victim_way(bool priorities) const {
            auto pos=size-1;
            if (priorities) {
                while (pos && tags[order[pos]].protected_line) --pos;
                if (tags[order[pos]].protected_line) pos=size-1;
            }
            return order[pos];
        }
        Line line(unsigned way) const {
            const auto key=keys[way];
            return Line{Route((key%line_bytes)-1), key-key%line_bytes};
        }
    };
    struct Bank {
        std::vector<CompactSet> compact;
        std::unordered_map<Line, Tag, Hash> tags;
        std::vector<Set> sets;
        Line recent_key{};
        Tag* recent = nullptr;
    };

    const Tag* peek(unsigned index,Line key) const {
        if (index>=geometry_.partitions) return nullptr;
        const auto& bank=banks_[index];
        if (geometry_.compact_tags) return bank.compact[set_index(index,key.base)].find(key);
        const auto it=bank.tags.find(key);
        return it==bank.tags.end() ? nullptr : &it->second;
    }

    std::optional<Line> victim(unsigned index,std::size_t set) const {
        const auto& bank=banks_[index];
        if (geometry_.compact_tags) {
            const auto& slots=bank.compact[set];
            if (slots.size<16) return {};
            return slots.line(slots.victim_way(has_priority_));
        }
        const auto& lru=bank.sets[set].lru;
        if (lru.size()!=ways_) return {};
        return *victim_position(bank,lru);
    }

    void remove_tag(unsigned index,Line key,Tag& tag) {
        auto& bank=banks_[index];
        const auto set=set_index(index,key.base);
        if (geometry_.compact_tags) return bank.compact[set].erase(tag);
        if (bank.recent==&tag) bank.recent=nullptr;
        bank.sets[set].lru.erase(tag.position);
        bank.tags.erase(key);
    }

    Tag* lookup(unsigned index, Line key) {
        auto& bank = banks_[index];
        if (geometry_.compact_tags) return const_cast<Tag*>(peek(index,key));
        if (tag_hint_ && bank.recent && bank.recent_key == key) return bank.recent;
        const auto found = bank.tags.find(key);
        if (found == bank.tags.end()) return nullptr;
        if (tag_hint_) {
            bank.recent_key = key;
            bank.recent = &found->second;
        }
        return &found->second;
    }

    static std::pair<Line, unsigned> sector_key(Route route, Address address) {
        return {{route, address - address % line_bytes}, unsigned(address % line_bytes / sector_bytes)};
    }

    static constexpr unsigned accelsim_sets_per_subpartition = 128;
    static constexpr unsigned accelsim_subpartitions_per_half = 80;

    static std::pair<unsigned, unsigned> accelsim_a100_location(Address address) {
        // SM80_A100 uses dramid@8, 40 channels and four subpartitions per channel.
        constexpr unsigned channels = 40;
        const Address channel_address = address >> 8;
        const auto channel = unsigned(channel_address % channels);
        const Address within_channel = ((channel_address / channels) << 8) | (address & 0xff);
        const auto subpartition = 4 * channel + unsigned((within_channel >> 7) & 1) +
                                  2 * unsigned((within_channel >> 12) & 1);
        // Drop byte address bits 7 and 12 before XOR indexing the 128 sets.
        const Address line = ((within_channel >> 8) & 0xf) | ((within_channel >> 13) << 4);
        const auto set = unsigned((line ^ (line >> 7)) & (accelsim_sets_per_subpartition - 1));
        return {subpartition, set};
    }

    const GpuL2AddressLocation& measured_location(Address address) const {
        const auto base = address - address % line_bytes;
        const auto found = geometry_.address_map->find(base);
        if (found == geometry_.address_map->end())
            throw std::invalid_argument("GPU L2 address map has no line for byte address " + std::to_string(base));
        return found->second;
    }

    unsigned partition(Address address) const {
        if (geometry_.address_map) return measured_location(address).partition;
        if (geometry_.accelsim_a100)
            return accelsim_a100_location(address).first / accelsim_subpartitions_per_half;
        return __builtin_parityll(address & geometry_.partition_xor_mask);
    }

    static std::size_t page_placement_set(Address base, Address partition_line, std::uint64_t seed) {
        constexpr unsigned page_shift = 21;
        constexpr Address lines_per_page_per_partition = (1ULL << page_shift) / line_bytes / 2;
        constexpr Address sets_per_stripe = 8;
        constexpr Address stripes_per_partition = 10240 / sets_per_stripe;
        // Sample an unknown page placement. Permuting aligned groups of eight
        // sets retains neighboring-line structure in each hypothetical page.
        std::uint64_t color = ((base >> page_shift) ^ (seed * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
        color = (color ^ (color >> 30)) * 0xbf58476d1ce4e5b9ULL;
        color = (color ^ (color >> 27)) * 0x94d049bb133111ebULL;
        color ^= color >> 31;
        const auto within_page = partition_line % lines_per_page_per_partition;
        auto stride = ((color >> 20) % stripes_per_partition) | 1;
        if (stride % 5 == 0) stride += 2;  // A stride coprime to 1280 gives a permutation.
        const auto stripe = ((within_page / sets_per_stripe) * stride +
                             (color >> 3) % stripes_per_partition) % stripes_per_partition;
        return stripe * sets_per_stripe + (within_page ^ color) % sets_per_stripe;
    }

    std::size_t set_index(unsigned bank, Address base) const {
        if (geometry_.accelsim_a100) {
            const auto [subpartition, set] = accelsim_a100_location(base);
            // The v3 peer copy uses the corresponding subpartition in the other half.
            return (subpartition % accelsim_subpartitions_per_half) * accelsim_sets_per_subpartition + set;
        }
        if (geometry_.address_map) {
            const auto& location = measured_location(base);
            if (bank == location.partition) return location.set;
            if (location.peer_set < 0)
                throw std::invalid_argument("GPU L2 address map has no peer set for byte address " + std::to_string(base));
            return std::size_t(location.peer_set);
        }
        auto line = base / line_bytes;
        if (geometry_.partitions == 2) {
            // Skip the lowest home-selection bit when numbering sets within a partition.
            const auto bit = (geometry_.partition_xor_mask & -geometry_.partition_xor_mask) / line_bytes;
            line = (line & (bit - 1)) | ((line >> 1) & ~(bit - 1));
        }
        if (geometry_.page_placement_seed) return page_placement_set(base, line, *geometry_.page_placement_seed);
        if (geometry_.a100_slices) {
            // A documented surrogate. A 256 B pair shares one slice, with
            // high address bits rotating slices and hashing sets within a slice.
            const auto pair = line / 2;
            const auto stripe = pair / slices_per_partition;
            const auto slice = (pair % slices_per_partition + stripe / 128) % slices_per_partition;
            const auto set = 2 * ((stripe ^ (stripe >> 7)) % 128) + line % 2;
            return slice * sets_per_slice + set;
        }
        return line % (geometry_.compact_tags ? banks_[0].compact.size() : banks_[0].sets.size());
    }

    void refresh(unsigned bank, Line key, Tag& tag) {
        const auto set=set_index(bank,key.base);
        if (geometry_.compact_tags) return banks_[bank].compact[set].refresh(tag);
        auto& lru = banks_[bank].sets[set].lru;
        lru.splice(lru.begin(), lru, tag.position);
    }

    void trace(const char* event, Line key, unsigned sector, Mask mask, unsigned bank) const {
        if (!observer_ || !mask) return;
        const auto set = set_index(bank, key.base);
        observer_(event, key.route, key.base + sector * sector_bytes, mask,
                  bank, bank * slices_per_partition + set / sets_per_slice, set);
    }

    Recency::const_iterator victim_position(const Bank& bank, const Recency& order) const {
        if (has_priority_) {
            for (auto it = order.rbegin(); it != order.rend(); ++it)
                if (!bank.tags.at(*it).protected_line) return std::prev(it.base());
        }
        return std::prev(order.end());
    }

    template<typename Evict>
    void put(unsigned index, Line key, unsigned sector, Mask mask, Evict evict, bool streaming = false, unsigned count=1) {
        auto& bank = banks_[index];
        const auto set=set_index(index,key.base);
        // Keep the selected set and way. Repeating the XOR mapping and key
        // search during victim removal is unnecessary for a stable tag array.
        auto* slots=geometry_.compact_tags ? &bank.compact[set] : nullptr;
        if (auto* found = slots ? slots->find(key) : lookup(index,key)) {
            for (unsigned i=sector;i<sector+count;++i) {
                found->sectors[i] |= mask;
                trace("tag_refill", key, i, mask, index);
            }
            if (!streaming) {
                if (slots) slots->refresh(*found);
                else refresh(index,key,*found);
            }
            return;
        }
        const auto retire=[&](Line line, Tag& old) {
            // Both A100 partitions use the same set number. A measured
            // mapping can place the peer elsewhere and still uses peek().
            const auto* peer=slots && geometry_.a100_slices
                ? banks_[1-index].compact[set].find(line) : peek(1-index,line);
            for (unsigned i=0; i<line_bytes/sector_bytes; ++i) {
                auto lost=old.sectors[i];
                trace("tag_evict",line,i,lost,index);
                if (peer) lost &= ~peer->sectors[i];
                if (lost) evict(line.route,line.base+i*sector_bytes,lost);
            }
        };
        if (slots) {
            if (slots->size==16) {
                const auto way=slots->victim_way(has_priority_);
                retire(slots->line(way),slots->tags[way]);
                slots->erase(slots->tags[way]);
            }
        } else if (const auto line=victim(index,set)) {
            auto* old=lookup(index,*line);
            retire(*line,*old);
            remove_tag(index,*line,*old);
        }
        auto& tag = [&]() -> Tag& {
            if (slots) return slots->insert(key,streaming);
            auto& lru=bank.sets[set].lru;
            const auto position=lru.insert(streaming ? lru.end() : lru.begin(),key);
            return bank.tags.emplace(key,Tag{{},position}).first->second;
        }();
        for (unsigned i=sector;i<sector+count;++i) {
            tag.sectors[i]=mask;
            trace(i==sector ? "tag_fill" : "tag_refill", key, i, mask, index);
        }
        if (tag_hint_) {
            bank.recent_key = key;
            bank.recent = &tag;
        }
    }

    GpuL2Geometry geometry_;
    Observer observer_;
    bool has_priority_ = false;
    Address ways_;
    std::array<Bank, 2> banks_;
#ifdef V3_L2_TAG_PROBE
    const bool tag_hint_ = std::getenv("V3_L2_TAG_LOOKUP_HINT") != nullptr;
#else
    static constexpr bool tag_hint_ = false;
#endif
};

}  // namespace hbf_hybrid
