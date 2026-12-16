// src/core/host_plan.cpp - see include/basalt/core/host_plan.hpp.
#include "basalt/core/host_plan.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {
std::mutex g_mu;
std::vector<std::pair<void*, size_t>> g_held;
uint64_t g_pins_pending = 0;   // host_plan_pins less what host_alloc made since
}  // namespace

bool host_plan(size_t bytes) {
    if (bytes == 0) return true;
    void* p = platform::alloc_aligned(bytes, 4096);
    if (p == nullptr) return false;
    std::memset(p, 0, bytes);
    const std::lock_guard<std::mutex> lk(g_mu);
    g_held.emplace_back(p, bytes);
    return true;
}

cudaError_t host_alloc(void** p, size_t bytes, unsigned flags) {
    {
        const std::lock_guard<std::mutex> lk(g_mu);
        size_t pick = g_held.size();
        for (size_t i = 0; i < g_held.size(); ++i) {
            const size_t b = g_held[i].second;
            if (pick == g_held.size()) { pick = i; continue; }
            const size_t c = g_held[pick].second;
            if ((b >= bytes && (c < bytes || b < c)) || (c < bytes && b > c)) pick = i;
        }
        if (pick < g_held.size()) {
            platform::free_aligned(g_held[pick].first);
            g_held.erase(g_held.begin() + (std::ptrdiff_t) pick);
        }
    }
    const cudaError_t e = cudaHostAlloc(p, bytes, flags);
    if (e == cudaSuccess) {
        const std::lock_guard<std::mutex> lk(g_mu);
        g_pins_pending -= std::min<uint64_t>(g_pins_pending, bytes);
    }
    return e;
}

uint64_t host_plan_bytes() {
    const std::lock_guard<std::mutex> lk(g_mu);
    uint64_t n = 0;
    for (const auto& h : g_held) n += h.second;
    return n;
}

uint64_t host_plan_release() {
    const std::lock_guard<std::mutex> lk(g_mu);
    uint64_t n = 0;
    for (const auto& h : g_held) {
        platform::free_aligned(h.first);
        n += h.second;
    }
    g_held.clear();
    g_pins_pending = 0;
    return n;
}

void host_plan_pins(uint64_t bytes) {
    const std::lock_guard<std::mutex> lk(g_mu);
    g_pins_pending += bytes;
}

uint64_t host_plan_pins_pending() {
    const std::lock_guard<std::mutex> lk(g_mu);
    return g_pins_pending;
}

}  // namespace basalt::core
