#include "strata/kernels/cpu/tq_shared_unpack.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

using namespace strata::kernels::cpu;
using strata::kernels::cpu::tq_detail::TqAct;

namespace {
constexpr int kThreads = 24;
constexpr int kEpochs = 100;
constexpr int kN = 2560;
constexpr int kBlocks = kN / 32;
constexpr int kChunks = kBlocks / TqActCache::blocks_per_chunk;
static_assert(kChunks == 5);
static_assert(sizeof(TqActCache::Work) == 64);

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::abort();
}
void require(bool ok, const char* what) { if (!ok) fail(what); }

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0x1fu) bits = sign | 0x7f800000u | (man << 13);
    else if (exp != 0) bits = sign | ((exp + 112u) << 23) | (man << 13);
    else if (man == 0) bits = sign;
    else return (sign ? -1.0f : 1.0f) * ((float) man * (1.0f / 16777216.0f));
    return std::bit_cast<float>(bits);
}

// Same disjoint-range decoder as tq_detail::unpack_act_range in tq_cpu.cpp.
void unpack_range(const void* source, int first, int last, TqAct& out) {
    const auto* p = static_cast<const uint8_t*>(source) + (size_t) first * 34;
    for (int b = first; b < last; ++b, p += 34) {
        uint16_t h;
        std::memcpy(&h, p, sizeof h);
        out.d[b] = half_to_float(h);
        const auto* q = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) out.q[32 * b + j] = q[j];
    }
}
}

int main() {
    std::array<std::vector<uint8_t>, kTqMaxTokens> storage;
    std::array<const void*, kTqMaxTokens> inputs{};
    std::array<std::array<int16_t, kN>, kTqMaxTokens> expected_q{};
    std::array<std::array<float, kBlocks>, kTqMaxTokens> expected_d{};
    for (int t = 0; t < kTqMaxTokens; ++t) {
        storage[(size_t)t].resize((size_t)kBlocks * 34);
        for (int b = 0; b < kBlocks; ++b) {
            const uint16_t scale = (uint16_t)(0x2e00u + (unsigned)((t * 7 + b * 3) & 0x7fu));
            auto* p = storage[(size_t)t].data() + (size_t)b * 34;
            std::memcpy(p, &scale, sizeof scale);
            expected_d[(size_t)t][(size_t)b] = half_to_float(scale);
            for (int j = 0; j < 32; ++j) {
                const int q = ((t * 29 + b * 13 + j * 7) % 255) - 127;
                p[2 + (size_t)j] = (uint8_t)(int8_t)q;
                expected_q[(size_t)t][(size_t)b * 32 + (size_t)j] = (int16_t)q;
            }
        }
        inputs[(size_t)t] = storage[(size_t)t].data();
    }

    TqActCache cache;
    std::barrier start(kThreads + 1), finish(kThreads + 1);
    std::atomic<uint64_t> token_checks{0}, chunk_checks{0};
    std::atomic<int> errors{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&] {
            for (int epoch = 0; epoch < kEpochs; ++epoch) {
                start.arrive_and_wait();
                for (int t = 0; t < kTqMaxTokens; ++t) {
                    // All 24 workers race to help the same token's five 512-element chunks.
                    tq_act_cache_ensure_token(cache, t, unpack_range);
                    const TqAct& got = cache.items[t];
                    if (std::memcmp(got.q, expected_q[(size_t)t].data(), sizeof got.q[0] * kN) != 0)
                        errors.fetch_add(1, std::memory_order_relaxed);
                    if (std::memcmp(got.d, expected_d[(size_t)t].data(), sizeof got.d[0] * kBlocks) != 0)
                        errors.fetch_add(1, std::memory_order_relaxed);
                    token_checks.fetch_add(1, std::memory_order_relaxed);
                }
                finish.arrive_and_wait();
            }
        });
    }

    for (int epoch = 0; epoch < kEpochs; ++epoch) {
        require(tq_act_cache_prepare(cache, inputs.data(), kTqMaxTokens, kN), "prepare layer activation cache");
        start.arrive_and_wait();
        finish.arrive_and_wait();
        for (int t = 0; t < kTqMaxTokens; ++t) {
            if (cache.work[t].completed.load(std::memory_order_acquire) != kChunks)
                errors.fetch_add(1, std::memory_order_relaxed);
            chunk_checks.fetch_add((uint64_t)kChunks, std::memory_order_relaxed);
        }
    }
    for (auto& worker : workers) worker.join();
    require(errors.load(std::memory_order_relaxed) == 0, "unpacked cache bytes/scales or completion count");
    require(token_checks.load() == (uint64_t)kThreads * kEpochs * kTqMaxTokens, "all concurrent token validations");
    require(chunk_checks.load() == (uint64_t)kEpochs * kTqMaxTokens * kChunks, "all unique 512-element chunks completed");
    std::printf("PASS shared-unpack work-helping: %d threads, %d epochs, %llu token validations, %llu chunks, n=%d, TSAN_STATUS=0\n",
                kThreads, kEpochs, (unsigned long long)token_checks.load(),
                (unsigned long long)chunk_checks.load(), kN);
}
