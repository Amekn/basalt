// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "basalt/core/ram_load.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::core {

namespace {

struct PrimaryCtxFns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* primary_ctx_state)(CUdevice, unsigned int*, int*) = nullptr;
    bool ok = false;
};

[[maybe_unused]] const PrimaryCtxFns& primary_ctx_fns() {
    static const PrimaryCtxFns f = [] {
        PrimaryCtxFns x;
        x.ok = vmm::driver_entry("cuDeviceGet", x.device_get) &&
               vmm::driver_entry("cuDevicePrimaryCtxGetState", x.primary_ctx_state);
        return x;
    }();
    return f;
}

[[maybe_unused]] bool device_ctx_active(int ordinal) {
    const PrimaryCtxFns& f = primary_ctx_fns();
    if (!f.ok) return false;
    CUdevice cu = 0;
    unsigned int flags = 0;
    int active = 0;
    return f.device_get(&cu, ordinal) == CUDA_SUCCESS &&
           f.primary_ctx_state(cu, &flags, &active) == CUDA_SUCCESS && active != 0;
}

constexpr uint64_t kWddmSafety = 3072ull << 20;   // headroom for the runtime, the display and graphs

uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// The non-local readings of the current card, every card with a context and the cards in `mapped` (their contexts are
// made here, as a range given to them maps on them), sized for a range mapped on `mapped`; empty: a portable
// registration, which every card with a context maps.  False where the OS sets no budget (every platform but Windows).
bool read_host_pin(HostPinAllowance& out, std::string& why, const std::vector<int>& mapped) {
    out = {};
    why.clear();
    if constexpr (!platform::kBoundHostRegistration) {
        (void) mapped;
        return false;
    } else {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) { (void) cudaGetLastError(); return false; }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current < 0 || current >= count) {
            (void) cudaGetLastError();
            current = -1;
        }
        const auto maps = [&](int d) { return std::find(mapped.begin(), mapped.end(), d) != mapped.end(); };
        std::vector<HostPinCard> cards;
        std::string per_card;   // each card's own reading, for the log line
        for (int d = 0; d < count; ++d) {
            if (d != current && !maps(d) && !device_ctx_active(d)) continue;
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            platform::NonLocalMemory m;
            if (!platform::non_local_memory(prop.luid, prop.luidDeviceNodeMask, m)) continue;
            // Create mapping consumers only on active or selected devices before registering portable pages,
            // without changing the caller's current device.
            const cudaError_t initialized = cudaInitDevice(d, 0, 0);
            if (initialized != cudaSuccess) {
                why = "CUDA" + std::to_string(d) + " context initialization refused: " + cudaGetErrorString(initialized);
                (void) cudaGetLastError();
                return true;   // known, and nothing may be pinned
            }
            cards.push_back({m.budget, m.usage, mapped.empty() || maps(d)});
            char card[96];
            std::snprintf(card, sizeof card, "%sCUDA%d %.2f/%.2f%s", per_card.empty() ? "" : ", ", d,
                          (double) m.budget / 1073741824.0, (double) m.usage / 1073741824.0,
                          cards.back().maps ? " maps it" : "");
            per_card += card;
        }
        if (cards.empty()) return false;
        out = host_pin_allowance(cards, platform::total_physical_memory(), host_plan_pins_pending());
        why = describe_host_pin_allowance(out) + " (budget/used GiB: " + per_card + ")";
        return true;
    }
}

std::mutex g_host_vmm_mu;
uint64_t g_host_vmm_pinned = 0;    // the host VMM ranges this process holds
uint64_t g_host_vmm_charged = 0;   // the same, once for every card each is mapped on
HostPinAllowance g_host_vmm_initial;   // the reading before the first of them
bool g_host_vmm_budget_known = false;
bool g_host_vmm_refusal_logged = false;

// What is left for a range on `mapping` cards, `limit` the reading now: DXGI's usage can lag allocation, so the ranges
// this process made since its first are also charged against the reading taken before it.  Under g_host_vmm_mu.
uint64_t tracked_room(uint64_t limit, int mapping) {
    if (!g_host_vmm_budget_known) return limit;
    const uint64_t share = sat_sub(g_host_vmm_initial.free, g_host_vmm_charged) / (uint64_t) std::max(mapping, 1);
    return std::min({limit, share, sat_sub(g_host_vmm_initial.card, g_host_vmm_pinned)});
}

}  // namespace

HostPinAllowance host_pin_allowance(const std::vector<HostPinCard>& cards, uint64_t total_ram, uint64_t later_pins) {
    HostPinAllowance a;
    for (const HostPinCard& c : cards) {
        if (c.budget == 0) continue;
        a.budget = a.cards == 0 ? c.budget : std::min(a.budget, c.budget);
        a.used += c.usage;
        a.mapping += c.maps ? 1 : 0;
        ++a.cards;
    }
    if (a.cards == 0) return {};
    a.reserve = platform::pin_reserve(a.budget);
    a.later = later_pins * (uint64_t) a.cards;
    a.free = sat_sub(sat_sub(sat_sub(sat_sub(a.budget, a.used), a.reserve), a.later), kWddmSafety);
    a.share = a.free / (uint64_t) std::max(a.mapping, 1);
    // a card's own usage: its share of the budget, and WDDM caps a card's shared system memory at half the RAM
    const uint64_t half_ram = total_ram / 2;
    bool first = true;
    for (const HostPinCard& c : cards) {
        if (c.budget == 0 || !c.maps) continue;
        uint64_t room = sat_sub(sat_sub(a.budget, c.usage), a.reserve);
        if (half_ram > 0) room = std::min(room, half_ram);
        room = sat_sub(room, kWddmSafety);
        a.card = first ? room : std::min(a.card, room);
        first = false;
    }
    a.limit = std::min(a.share, a.card);
    return a;
}

std::string describe_host_pin_allowance(const HostPinAllowance& a) {
    constexpr double GiB = 1073741824.0;
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "%.2f GiB for a range mapped on %d of %d cards: non-local budget %.2f GiB, used %.2f GiB on all "
                  "cards, reserve %.2f, later page-locked buffers %.2f (on every card), safety %.2f -> %.2f GiB free, "
                  "%.2f a mapping card; one card's room %.2f GiB",
                  (double) a.limit / GiB, a.mapping, a.cards, (double) a.budget / GiB, (double) a.used / GiB,
                  (double) a.reserve / GiB, (double) a.later / GiB, (double) kWddmSafety / GiB, (double) a.free / GiB,
                  (double) a.share / GiB, (double) a.card / GiB);
    return buf;
}

bool host_pin_budget(uint64_t& limit, std::string& why) {
    HostPinAllowance a;
    if (!read_host_pin(a, why, {})) { limit = 0; return false; }
    // the host VMM ranges this process made count too, while DXGI's usage lags them
    std::lock_guard<std::mutex> lk(g_host_vmm_mu);
    limit = tracked_room(a.limit, a.cards);
    return true;
}

bool host_vmm_pin_budget(uint64_t& limit, std::string& why, const std::vector<int>& cards) {
    HostPinAllowance a;
    if (!read_host_pin(a, why, cards)) { limit = 0; return false; }
    std::lock_guard<std::mutex> lk(g_host_vmm_mu);
    limit = tracked_room(a.limit, a.mapping);
    return true;
}

std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target) {
    std::vector<uint64_t> cuts{0};
    if (!end) return cuts;
    page = std::max<uint64_t>(page, 1);
    target = std::max<uint64_t>(target, 1);
    std::sort(starts.begin(), starts.end());
    for (uint64_t at : starts)
        if (at < end && at % page == 0 && at - cuts.back() >= target) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}

const uint8_t* ram_pin_alias(const std::vector<uint64_t>& starts,
                             const std::vector<const uint8_t*>& devices, uint64_t off) {
    if (starts.size() != devices.size()) return nullptr;
    const auto next = std::upper_bound(starts.begin(), starts.end(), off);
    if (next == starts.begin()) return nullptr;
    const size_t i = (size_t) (next - starts.begin() - 1);
    return devices[i] ? devices[i] + (size_t) (off - starts[i]) : nullptr;
}

namespace {
RamPin pin_ram_bounded(void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                        bool mapped, const uint8_t** device, uint64_t remaining = ~uint64_t(0)) {
    RamPin p;
    if (device) *device = nullptr;
    uint64_t allowance = 0;
    const bool known = host_pin_budget(allowance, p.cap_why);
    if (known) remaining = std::min(remaining, allowance);
    if (remaining < bytes) {
        p.capped = true;
        p.cap = remaining;
        p.refused = "over the pin budget";
    }
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto register_range = [&](uint64_t off, uint64_t n, const uint8_t*& alias) {
        void* at = (uint8_t*) base + off;
        const char* operation = "cudaHostRegister";
        cudaError_t e = cudaHostRegister(at, (size_t) n, flags);
        if (e == cudaSuccess && device) {
            operation = "cudaHostGetDevicePointer";
            void* d = nullptr;
            e = cudaHostGetDevicePointer(&d, at, 0);
            if (e == cudaSuccess && d == nullptr) e = cudaErrorInvalidValue;
            if (e == cudaSuccess) alias = (const uint8_t*) d;
            else (void) cudaHostUnregister(at);
        }
        if (e == cudaSuccess) return true;
        p.refused = cudaGetErrorString(e);
        if (off != 0 || n != bytes)
            basalt::log::warn("RAM registration", "%s at %llu MiB for %llu MiB: %d (%s)", operation,
                (unsigned long long) (off >> 20), (unsigned long long) (n >> 20), (int) e, p.refused.c_str());
        (void) cudaGetLastError();
        return false;
    };
    const uint8_t* alias = nullptr;
    if (bytes && !p.capped && register_range(0, bytes, alias)) {
        p.registered_bytes = bytes;
        if (device) *device = alias;
    } else if (bytes && bounds.size() >= 2) {
        p.sliced = true;
        const uint64_t page = platform::system_page_size();
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            const uint64_t off = bounds[i], end = bounds[i + 1];
            if (off != p.registered_bytes || end <= off || end > bytes || !page || off % page || end % page ||
                (p.capped && end > p.cap)) break;
            alias = nullptr;
            if (!register_range(off, end - off, alias)) break;
            p.slice_starts.push_back(off);
            if (device) p.slice_devices.push_back(alias);
            p.registered_bytes = end;
            ++p.slices;
        }
        if (device && !p.slice_devices.empty()) *device = p.slice_devices.front();
        if (p.registered_bytes == bytes) p.refused.clear();
    }
    if (!bytes) p.refused = "over the pin budget";
    if (p.registered_bytes < lock_bytes) {
        if constexpr (platform::kBoundHostRegistration) {
            // Leave the unregistered tail pageable when host registration is bounded by an adapter budget,
            // so working-set locks do not compete for the same physical memory pool.
            p.lock_note = "none (kept pageable)";
        } else {
            p.lock_off = p.registered_bytes;
            const auto lr = platform::lock_resident((uint8_t*) base + p.lock_off, lock_bytes - p.lock_off);
            p.locked_bytes = lr.locked_bytes;
            p.lock_note = lr.note;
        }
    }
    return p;
}
}  // namespace

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (platform::kBoundHostRegistration || bounds.size() >= 2)
        return pin_ram_bounded(base, register_bytes, lock_bytes, bounds, mapped, device);
    RamPin p;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto lock_rest = [&](uint64_t from) {
        const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
        p.locked_bytes = lr.locked_bytes;
        p.lock_off = from;
        p.lock_note = lr.note;
    };
    if (register_bytes == 0) {
        p.refused = "over the pin budget";
        lock_rest(0);
        return p;
    }
    const cudaError_t e = cudaHostRegister(base, (size_t) register_bytes, flags);
    if (e == cudaSuccess) {
        if (device == nullptr) {
            p.registered_bytes = register_bytes;
            return p;
        }
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, base, 0) == cudaSuccess && alias != nullptr) {
            *device = (const uint8_t*) alias;
            p.registered_bytes = register_bytes;
            return p;
        }
        (void) cudaHostUnregister(base);
    }
    p.refused = cudaGetErrorString(e);
    // read here: an error left set would be reported by the next unrelated call that checks
    (void) cudaGetLastError();
    lock_rest(0);
    return p;
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.allocation_backed) return;
    if (p.locked_bytes > 0) platform::unlock_resident((uint8_t*) base + p.lock_off, p.locked_bytes);
    if (p.sliced) {
        for (uint64_t off : p.slice_starts) (void) cudaHostUnregister((uint8_t*) base + off);
    } else if (p.registered_bytes > 0) {
        (void) cudaHostUnregister(base);
    }
}

bool hold_ram(void* base, uint64_t bytes, std::string& note) {
    if constexpr (platform::kBoundHostRegistration) {
        const platform::LockResult lr = platform::lock_resident(base, bytes);
        note = lr.note;
        return lr.ok && lr.locked_bytes >= bytes;
    } else {
        // mapped: a card that gathers the table's rows itself reads this one registration (held_ram_device)
        const cudaError_t e = cudaHostRegister(base, (size_t) bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e == cudaSuccess) {
            note = "page-locked by the GPU driver";
            return true;
        }
        note = std::string("the GPU driver did not page-lock it: ") + cudaGetErrorString(e);
        // read here: an error left set would be reported by the next unrelated call that checks
        (void) cudaGetLastError();
        return false;
    }
}

void release_ram(void* base, uint64_t bytes) {
    if constexpr (platform::kBoundHostRegistration) {
        platform::unlock_resident(base, bytes);
    } else {
        (void) bytes;
        if (cudaHostUnregister(base) != cudaSuccess) (void) cudaGetLastError();
    }
}

const uint8_t* held_ram_device(const void* base) {
    if constexpr (platform::kBoundHostRegistration) {
        (void) base;
        return nullptr;
    } else {
        void* device = nullptr;
        if (cudaHostGetDevicePointer(&device, const_cast<void*>(base), 0) == cudaSuccess) return (const uint8_t*) device;
        (void) cudaGetLastError();   // not a registered range: huge pages the OS never pages out, held without the driver
        return nullptr;
    }
}

uint64_t ram_padded(uint64_t bytes) {
    constexpr uint64_t kHuge = 2ull << 20;
    return (bytes + kHuge - 1) / kHuge * kHuge;
}

uint8_t* alloc_ram(uint64_t bytes, bool huge) {
    const uint64_t padded = ram_padded(bytes);
    auto* p = (uint8_t*) platform::alloc_aligned((size_t) padded, 2ull << 20);
    if (p != nullptr) (huge ? platform::advise_hugepages : platform::advise_no_hugepages)(p, padded);
    return p;
}

bool pin_reaches_cma(uint64_t bytes, const platform::HostMemory& m) {
    // A CMA area below this moves too few huge pages at the pin to stall it; the tier keeps its huge pages.
    constexpr uint64_t kCmaFloor = 256ull << 20;
    const uint64_t cma = std::max(m.cma_free, m.cma_total);
    if (cma < kCmaFloor) return false;
    // what the pinnable RAM leaves once the fill is in, and what the free pages leave (page cache the fill would
    // reclaim does not keep the kernel out of the CMA pageblocks), each against what lies in them
    const bool by_room =
        m.pinnable < m.available && m.pinnable - std::min(m.pinnable, bytes) < m.available - m.pinnable;
    const uint64_t outside = m.free - std::min(m.free, m.cma_free);
    return by_room || outside - std::min(outside, bytes) < cma;
}

bool pin_reaches_cma(uint64_t bytes) {
    platform::HostMemory m;
    (void) platform::host_available_memory(m);   // a malformed cgroup file still leaves the meminfo figures
    return pin_reaches_cma(bytes, m);
}

RamAllocation::~RamAllocation() { reset(); }

RamAllocation::RamAllocation(RamAllocation&& other) noexcept { *this = std::move(other); }

RamAllocation& RamAllocation::operator=(RamAllocation&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    allocation_pinned_ = std::exchange(other.allocation_pinned_, false);
    mapped_cards_ = std::exchange(other.mapped_cards_, 0);
    return *this;
}

bool RamAllocation::allocate(uint64_t bytes, bool pin, bool huge, const std::vector<int>* readers) {
    reset();
    if (!bytes) return true;
    if (bytes > SIZE_MAX - ((2ull << 20) - 1)) return false;
    if constexpr (platform::kPreferHostVmm) {
        if (pin) {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            const std::vector<int> cards = vmm::host_grantees(readers);
            HostPinAllowance a;
            std::string why;
            const bool known = read_host_pin(a, why, cards);
            if (g_host_vmm_pinned == 0) {
                g_host_vmm_budget_known = known;
                g_host_vmm_initial = a;
                if (known) basalt::log::info("basalt memory", "host VMM allowance: %s", why.c_str());
            }
            const uint64_t remaining = known ? tracked_room(a.limit, a.mapping) : ~uint64_t(0);
            if (!known || bytes <= remaining) {
                data_ = vmm::alloc_host(bytes, capacity_, readers);
                if (data_ != nullptr) {
                    allocation_pinned_ = true;
                    mapped_cards_ = (uint32_t) cards.size();
                    g_host_vmm_pinned += capacity_;
                    g_host_vmm_charged += capacity_ * mapped_cards_;
                }
            } else if (!g_host_vmm_refusal_logged) {
                g_host_vmm_refusal_logged = true;
                basalt::log::info("basalt memory",
                                  "host VMM: %.2f GiB on %zu cards is over the %.2f GiB left (%s); it is ordinary "
                                  "memory, registered after its reads within the same budget",
                                  (double) bytes / 1073741824.0, cards.size(), (double) remaining / 1073741824.0,
                                  why.c_str());
            }
        }
    }
    if (!data_) {
        data_ = alloc_ram(bytes, huge);
        if (data_) capacity_ = ram_padded(bytes);
    }
    if (!data_) return false;
    bytes_ = bytes;
    return true;
}

void RamAllocation::reset() {
    if (allocation_pinned_) {
        vmm::free_host(data_, capacity_);
        std::lock_guard<std::mutex> lk(g_host_vmm_mu);
        g_host_vmm_pinned = sat_sub(g_host_vmm_pinned, capacity_);
        g_host_vmm_charged = sat_sub(g_host_vmm_charged, capacity_ * mapped_cards_);
        if (g_host_vmm_pinned == 0) {
            g_host_vmm_charged = 0;
            g_host_vmm_budget_known = false;
            g_host_vmm_initial = {};
            g_host_vmm_refusal_logged = false;
        }
    } else {
        platform::free_aligned(data_);
    }
    data_ = nullptr;
    bytes_ = capacity_ = 0;
    allocation_pinned_ = false;
    mapped_cards_ = 0;
}

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    if (allocation.allocation_pinned()) {
        RamPin p;
        p.registered_bytes = allocation.capacity();
        p.allocation_backed = true;
        if (device) *device = allocation.data();
        return p;
    }
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), bounds, mapped, device);
}

std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped) {
    std::vector<uint8_t*> ordinary;
    std::vector<uint64_t> bytes;
    bool has_ordinary = false;
    for (const auto& a : allocations) {
        ordinary.push_back(a.allocation_pinned() ? nullptr : a.data());
        bytes.push_back(a.bytes());
        has_ordinary = has_ordinary || ordinary.back() != nullptr;
    }
    auto pins = has_ordinary ? pin_ram_spans(ordinary, bytes, mapped) : std::vector<RamPin>(allocations.size());
    for (size_t i = 0; i < allocations.size(); ++i)
        if (allocations[i].allocation_pinned()) pins[i] = pin_ram(allocations[i], {}, mapped);
    return pins;
}

std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped) {
    uint64_t budget = 0;
    std::string why;
    const size_t n = std::min(spans.size(), bytes.size());
    // the host VMM ranges this process made are counted in it (host_pin_budget)
    const bool known = host_pin_budget(budget, why);
    std::vector<RamPin> pins(spans.size());
    uint64_t pinned = 0;
    if constexpr (platform::kBoundHostRegistration) {
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            // Adapter usage can lag registration; also charge each span against the initial allowance.
            const uint64_t remaining = known ? (budget > pinned ? budget - pinned : 0) : ~uint64_t(0);
            pins[i] = pin_ram_bounded(spans[i], padded, bytes[i], {}, mapped, nullptr, remaining);
            pinned += pins[i].registered_bytes;
        }
    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram(spans[i], room ? padded : 0, bytes[i], {}, mapped);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;
}

}  // namespace basalt::core
