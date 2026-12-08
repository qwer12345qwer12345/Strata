#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/ready_expert_dag.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace strata::kernels::cpu;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::abort();
}
void require(bool ok, const char* what) {
    if (!ok) fail(what);
}

constexpr int kExperts = 6;
constexpr int kTokens = 8;
constexpr int kTqN = 2560;
constexpr int kTqRows = 32;
constexpr int kQ8Rows = 640;
constexpr int kDagExperts = 10;
constexpr int kGuParts = 16;
constexpr int kDownParts = 12;
constexpr int kThreads = 24;
constexpr int kDagEpochs = 1000;

void test_tq_shared_unpack() {
    std::array<std::vector<uint8_t>, kTokens> activation_storage;
    std::array<const void*, kTokens> activations{};
    for (int t = 0; t < kTokens; ++t) {
        auto& bytes = activation_storage[(size_t) t];
        bytes.resize((size_t) (kTqN / 32) * 34);
        for (int block = 0; block < kTqN / 32; ++block) {
            const uint16_t scale = 0x2e66;
            std::memcpy(bytes.data() + (size_t) block * 34, &scale, sizeof(scale));
            for (int j = 0; j < 32; ++j) {
                const int value = ((t * 29 + block * 13 + j * 7) % 255) - 127;
                bytes[(size_t) block * 34 + 2 + (size_t) j] = (uint8_t) (int8_t) value;
            }
        }
        activations[(size_t) t] = bytes.data();
    }

    std::array<const void*, kTokens + 1> shared_inputs{};
    for (int t = 0; t < kTokens; ++t) shared_inputs[(size_t) t] = activations[(size_t) t];
    shared_inputs[kTokens] = activations[0]; // two experts refer to the same activation pointer
    TqActCache cache;
    require(tq_act_cache_build(cache, shared_inputs.data(), kTokens + 1, kTqN), "build shared TQ cache");
    require(cache.count == kTokens && cache.n == kTqN, "shared TQ cache pointer deduplication");
    for (int t = 0; t < kTokens; ++t) {
        tq_detail::TqAct reference;
        tq_detail::unpack_act(activations[(size_t) t], kTqN, reference);
        require(std::memcmp(cache.items[t].q, reference.q, (size_t) kTqN * sizeof(int16_t)) == 0,
                "cached TQ activation q bytes");
        require(std::memcmp(cache.items[t].d, reference.d, (size_t) (kTqN / 32) * sizeof(float)) == 0,
                "cached TQ activation scales");
    }

    const int type = 144;
    const size_t row_bytes = (kTqN / 128) * tq_block_bytes(type);
    const size_t up_off = (size_t) kTqRows * row_bytes;
    std::array<std::vector<uint8_t>, kExperts> blobs;
    for (int e = 0; e < kExperts; ++e) {
        auto& blob = blobs[(size_t) e];
        blob.resize(2 * up_off);
        for (int projection = 0; projection < 2; ++projection) {
            for (int r = 0; r < kTqRows; ++r) {
                uint8_t* row = blob.data() + (size_t) projection * up_off + (size_t) r * row_bytes;
                row[0] = 0x66;
                row[1] = 0x2e;
                for (size_t j = 2; j < row_bytes; ++j)
                    row[j] = (uint8_t) (e * 31 + projection * 17 + r * 7 + (int) j * 3);
            }
        }
    }

    const TqIsa isa = tq_isa();
    auto compare_expert = [&](int e) {
        std::vector<float> reference((size_t) kTokens * kTqRows);
        std::vector<float> cached((size_t) kTokens * kTqRows);
        float* reference_ptrs[kTokens];
        float* cached_ptrs[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            reference_ptrs[t] = reference.data() + (size_t) t * kTqRows;
            cached_ptrs[t] = cached.data() + (size_t) t * kTqRows;
        }
        const auto& blob = blobs[(size_t) e];
        tq_gu_rows(isa, type, blob.data(), row_bytes, up_off, kTqN, activations.data(),
                   kTokens, reference_ptrs, 0, kTqRows);
        require(tq_gu_rows_cached(isa, type, blob.data(), row_bytes, up_off, kTqN, activations.data(),
                                   kTokens, cache, cached_ptrs, 0, kTqRows),
                "bind shared TQ cache for expert");
        require(std::memcmp(reference.data(), cached.data(), reference.size() * sizeof(float)) == 0,
                "shared-unpack SwiGLU output memcmp");
    };
    for (int e = 0; e < kExperts; ++e) compare_expert(e);

    require(tq_act_cache_prepare(cache, shared_inputs.data(), kTokens + 1, kTqN), "prepare lazy shared cache");
    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&, w] {
            for (int repeat = 0; repeat < 8; ++repeat)
                for (int e = 0; e < kExperts; ++e)
                    compare_expert((e + w) % kExperts);
        });
    }
    for (auto& worker : workers) worker.join();
    std::puts("PASS shared-unpack: 6 experts x 8 tokens, per-call vs layer-cache memcmp; 24-thread concurrent readers");
}

void fill_q4_1_row(uint8_t* row, int seed) {
    const uint16_t d = 0x211f;
    const uint16_t m = 0;
    std::memcpy(row, &d, sizeof(d));
    std::memcpy(row + 2, &m, sizeof(m));
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = (uint8_t) ((seed + j * 3) & 15);
        const uint8_t hi = (uint8_t) ((seed + j * 5 + 7) & 15);
        row[4 + j] = (uint8_t) (lo | (uint8_t) (hi << 4));
    }
}

void test_fused_swiglu_q8_1() {
    NativeFmt fmt;
    std::string error;
    require(native_fmt(3, 3, 32, kQ8Rows, fmt, error), "native Q4_1/Q8_1 format setup");
    require(fmt.d_act == 9 && fmt.n_ff == kQ8Rows && fmt.n_ff % 32 == 0, "Q8_1 fusion eligibility");
    require(native_gu_q8_fusion_supported(fmt), "Q8_1 fused Gu support");
    require(fmt.gu_row >= 20 && fmt.up_off > 0 && fmt.h_bytes > 0, "Q4_1 row geometry");

    std::vector<uint8_t> blob(fmt.bytes, 0);
    for (int r = 0; r < kQ8Rows; ++r) {
        fill_q4_1_row(blob.data() + (size_t) r * fmt.gu_row, r * 3 + 1);
        fill_q4_1_row(blob.data() + fmt.up_off + (size_t) r * fmt.gu_row, r * 5 + 9);
    }

    constexpr int kQuantTokens = 8;
    std::array<std::array<float, 32>, kQuantTokens> input{};
    std::array<std::vector<uint8_t>, kQuantTokens> act_storage;
    std::array<const void*, kQuantTokens> activations{};
    for (int t = 0; t < kQuantTokens; ++t) {
        for (int i = 0; i < 32; ++i)
            input[(size_t) t][(size_t) i] = (float) ((i * 13 + t * 7) % 23 - 11) * 0.0625f;
        act_storage[(size_t) t].resize(fmt.act_bytes);
        native_quant_act(fmt, input[(size_t) t].data(), act_storage[(size_t) t].data());
        activations[(size_t) t] = act_storage[(size_t) t].data();
    }

    int bounds[11]{};
    require(ReadyExpertDag::build_guided_bounds(kQ8Rows / 32, 10, bounds), "build fused Q8_1 block slices");
    for (int p = 0; p < 10; ++p)
        require(bounds[p] < bounds[p + 1], "fused slice is non-empty");

    auto compare = [&](bool parallel_slices, int nt) {
        std::array<std::array<float, kQ8Rows>, kQuantTokens> full_fp32{};
        float* full_ptrs[kQuantTokens];
        std::vector<uint8_t> reference((size_t) kQuantTokens * fmt.h_bytes);
        std::vector<uint8_t> fused((size_t) kQuantTokens * fmt.h_bytes, 0);
        void* fused_ptrs[kQuantTokens];
        for (int t = 0; t < kQuantTokens; ++t) {
            full_ptrs[t] = full_fp32[(size_t) t].data();
            fused_ptrs[t] = fused.data() + (size_t) t * fmt.h_bytes;
        }
        native_gu_rows(fmt, blob.data(), activations.data(), nt, full_ptrs, 0, kQ8Rows);
        for (int t = 0; t < nt; ++t)
            native_quant_h(fmt, full_fp32[(size_t) t].data(), reference.data() + (size_t) t * fmt.h_bytes);
        if (parallel_slices) {
            std::vector<std::thread> slices;
            for (int p = 0; p < 10; ++p) {
                slices.emplace_back([&, p] {
                    const int r0 = bounds[p] * 32;
                    const int r1 = bounds[p + 1] * 32;
                    require(native_gu_quant_rows(fmt, blob.data(), activations.data(), nt, fused_ptrs,
                                                 r0, r1, NativeArithmetic::Default),
                            "parallel fused Gu/SwiGLU/Q8_1 slice");
                });
            }
            for (auto& slice : slices) slice.join();
        } else {
            for (int p = 0; p < 10; ++p) {
                const int r0 = bounds[p] * 32;
                const int r1 = bounds[p + 1] * 32;
                require(native_gu_quant_rows(fmt, blob.data(), activations.data(), nt, fused_ptrs,
                                             r0, r1, NativeArithmetic::Default),
                        "fused Gu/SwiGLU/Q8_1 slice");
            }
        }
        require(std::memcmp(reference.data(), fused.data(), (size_t) nt * fmt.h_bytes) == 0,
                "fused Q8_1 bytes vs full FP32 then quantize");
    };
    for (int nt = 1; nt <= kQuantTokens; ++nt) { compare(false, nt); compare(true, nt); }

    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w)
        workers.emplace_back([&] { for (int nt = 1; nt <= kQuantTokens; ++nt) compare(false, nt); });
    for (auto& worker : workers) worker.join();
    std::puts("PASS fused-swiglu-q8_1: Q4_1 nt=1..8 x 640 rows, 10 block-aligned tiles, full-path vs fused memcmp; 24-thread stress");
}

void test_guided_bounds() {
    for (int parts : {1, 2, 3, 5, 10, 16, 24}) {
        for (int rows : {parts, parts * 2, 640, 2560}) {
            if (rows < parts) continue;
            std::vector<int> bounds((size_t) parts + 1);
            require(ReadyExpertDag::build_guided_bounds(rows, parts, bounds.data()), "build guided bounds");
            require(bounds.front() == 0 && bounds.back() == rows, "guided bounds cover all rows");
            int previous = rows + 1;
            for (int p = 0; p < parts; ++p) {
                const int chunk = bounds[(size_t) p + 1] - bounds[(size_t) p];
                require(chunk > 0 && chunk <= previous, "guided chunks are non-empty and non-increasing");
                previous = chunk;
            }
        }
    }
    std::puts("PASS guided-slice: contiguous coverage, exact task ranges, front-large/tail-small monotonicity");
}

void test_ready_dag_tsan() {
    ReadyExpertDag dag;
    std::array<std::array<std::atomic<unsigned>, kGuParts>, kDagExperts> gu{};
    std::array<std::atomic<unsigned>, kDagExperts> quant{};
    std::array<std::array<std::atomic<unsigned>, kDownParts>, kDagExperts> down{};
    std::atomic<unsigned> errors{0};
    std::atomic<uint64_t> processed{0};
    std::barrier<> start(kThreads + 1);
    std::barrier<> finished(kThreads + 1);

    std::vector<std::thread> workers;
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&] {
            for (int epoch = 0; epoch < 2 * kDagEpochs; ++epoch) {
                start.arrive_and_wait();
                ReadyExpertDag::Task task{};
                while (dag.take(0, task)) {
                    if (task.expert < 0 || task.expert >= kDagExperts) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    } else if (task.kind == ReadyExpertDag::Kind::Gu) {
                        if (task.part < 0 || task.part >= kGuParts) errors.fetch_add(1, std::memory_order_relaxed);
                        else gu[(size_t) task.expert][(size_t) task.part].fetch_add(1, std::memory_order_relaxed);
                    } else if (task.kind == ReadyExpertDag::Kind::Quant) {
                        quant[(size_t) task.expert].fetch_add(1, std::memory_order_relaxed);
                    } else {
                        if (task.part < 0 || task.part >= kDownParts) errors.fetch_add(1, std::memory_order_relaxed);
                        else down[(size_t) task.expert][(size_t) task.part].fetch_add(1, std::memory_order_relaxed);
                    }
                    processed.fetch_add(1, std::memory_order_relaxed);
                    dag.finish(task);
                }
                finished.arrive_and_wait();
            }
        });
    }

    for (int epoch = 0; epoch < 2 * kDagEpochs; ++epoch) {
        const bool fused = epoch >= kDagEpochs;
        for (int e = 0; e < kDagExperts; ++e) {
            quant[(size_t) e].store(0, std::memory_order_relaxed);
            for (int p = 0; p < kGuParts; ++p) gu[(size_t) e][(size_t) p].store(0, std::memory_order_relaxed);
            for (int p = 0; p < kDownParts; ++p) down[(size_t) e][(size_t) p].store(0, std::memory_order_relaxed);
        }
        dag.reset(kDagExperts, kGuParts, kDownParts, 1, std::chrono::microseconds(0), fused);
        start.arrive_and_wait();
        finished.arrive_and_wait();
        for (int e = 0; e < kDagExperts; ++e) {
            for (int p = 0; p < kGuParts; ++p)
                require(gu[(size_t) e][(size_t) p].load(std::memory_order_relaxed) == 1, "Gu task exactly once");
            require(quant[(size_t) e].load(std::memory_order_relaxed) == (fused ? 0U : 1U),
                    "Quant node count matches fused DAG shape");
            for (int p = 0; p < kDownParts; ++p)
                require(down[(size_t) e][(size_t) p].load(std::memory_order_relaxed) == 1, "Down task exactly once");
        }
    }
    for (auto& worker : workers) worker.join();
    const uint64_t expected = (uint64_t) kDagEpochs * kDagExperts * (kGuParts + 1 + kDownParts) +
                              (uint64_t) kDagEpochs * kDagExperts * (kGuParts + kDownParts);
    require(errors.load(std::memory_order_relaxed) == 0, "Ready DAG task indices");
    require(processed.load(std::memory_order_relaxed) == expected, "Ready DAG exact total task count");
    std::printf("PASS ready-dag-tsan: 24 threads, 2000 epochs, %llu exact tasks, fused and unfused DAGs\n",
                (unsigned long long) expected);
}

} // namespace

int main() {
    if (!native_experts_available()) {
        std::puts("SKIP cpu_pool_opt_test: native CPU expert backend unavailable");
        return 77;
    }
    test_tq_shared_unpack();
    test_fused_swiglu_q8_1();
    test_guided_bounds();
    test_ready_dag_tsan();
    std::puts("PASS cpu_pool_opt_test");
    return 0;
}
