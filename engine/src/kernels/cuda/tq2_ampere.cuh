// TQ2_T-only SM86 grouped expert kernels. Included by iq_kernels.cu after the TQ traits,
// grouped kernels, and TQ staging controls have been defined. No explicit CUDA synchronization is used.

__device__ unsigned long long g_tq2_gpu_device_stats[3] = {}; // paired entries, in-kernel GU fallbacks, down entries

struct Tq2GpuHostStats {
    std::atomic<uint64_t> gu_pair_launches{0}, gu_pair_blocks{0}, gu_pair_fallback_launches{0};
    std::atomic<uint64_t> down_rows_launches{0}, down_rows_blocks{0}, down_rows_fallback_launches{0};
};
Tq2GpuHostStats g_tq2_gpu_host_stats;
std::atomic<bool> g_tq2_gpu_gu_note{false}, g_tq2_gpu_down_note{false}, g_tq2_gpu_gu_fallback_note{false}, g_tq2_gpu_down_fallback_note{false};

static_assert(sizeof(block_tq2_t) == 34, "Gyro-M TQ2_T block ABI must remain 34 bytes");

struct Tq2ApplyInput {
    int q[4];
    float ds;
};

// Load the q8_1 fragment once. Gate and up (or R down rows) consume this exact same fragment.
__device__ __forceinline__ Tq2ApplyInput tq2_load_apply(const block_q8_1* x, int iqs) {
    const int l = iqs / 4;
    const block_q8_1* b8 = x + l / 2;
    const int* q8 = (const int*) b8->qs + 4 * (l & 1);
    Tq2ApplyInput a;
#pragma unroll
    for (int i = 0; i < 4; ++i) a.q[i] = q8[i];
    a.ds = __low2float(b8->ds) * TQ_LUT_I8_SCALE;
    return a;
}

__device__ __forceinline__ float tq2_apply_loaded(const TqLane& w, const Tq2ApplyInput& a) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(w.q[i], a.q[i], sumi);
    return w.d * a.ds * (float) sumi;
}

// Same 4 x 5 partial sums and the same reduction tree as row_dot_160_sub8. The only
// change is that each activation fragment is loaded once and applied to both TQ2_T rows.
template<int NC, bool STAGE_GRID = true>
__device__ __forceinline__ void row_dot2_160_sub8(const uint8_t* row_g, const uint8_t* row_u,
                                                  const block_q8_1* x, const int (&off)[NC], int n, int t,
                                                  float (&sg)[NC], float (&su)[NC],
                                                  const uint32_t* __restrict__ s_grid) {
    float pg[4][NC], pu[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) pg[v][c] = pu[v][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = v + 4 * j, iqs = 4 * t;
            const TqLane wg = Split<144>::template load<STAGE_GRID>(row_g, kbx, iqs, s_grid);
            const TqLane wu = Split<144>::template load<STAGE_GRID>(row_u, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < n) {
                    const Tq2ApplyInput a = tq2_load_apply(x + off[c] + kbx * 4, iqs);
                    pg[v][c] += tq2_apply_loaded(wg, a);
                    pu[v][c] += tq2_apply_loaded(wu, a);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < n) {
            sg[c] = __fadd_rn(__fadd_rn(pg[0][c], pg[2][c]), __fadd_rn(pg[1][c], pg[3][c]));
            su[c] = __fadd_rn(__fadd_rn(pu[0][c], pu[2][c]), __fadd_rn(pu[1][c], pu[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                sg[c] += __shfl_xor_sync(0xffffffffu, sg[c], o);
                su[c] += __shfl_xor_sync(0xffffffffu, su[c], o);
            }
        }
    }
}

template<bool STAGE_GRID = true>
__global__ void __launch_bounds__(256) tq2_gpu_gu_pair_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<144, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<144, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int subwarp = threadIdx.x >> 3, t = threadIdx.x & 7;
    const int r = blockIdx.x * 32 + subwarp;
    if (r >= L.n_ff) return;
    const int xb = (int) (L.n_embd / 32);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const int group_n = e1 - e0;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (group_n <= 6) atomicAdd(&g_tq2_gpu_device_stats[0], (unsigned long long) group_n);
            else atomicAdd(&g_tq2_gpu_device_stats[1], (unsigned long long) group_n);
        }
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* row_g = blob + (size_t) r * L.gu_row;
        const uint8_t* row_u = blob + L.up_off + (size_t) r * L.gu_row;
        if (group_n > 6) {
            // Deliberate per-group safe fallback for nt > 6; the diagnostic counter records these entries.
            for (int e = e0; e < e1; ++e) {
                const int off1[1] = { ent_tok[e] * xb };
                float sg1[1], su1[1];
                row_dot_160_sub8<144, 1, true, STAGE_GRID>(row_g, xq, off1, 1, t, sg1, s_grid);
                row_dot_160_sub8<144, 1, true, STAGE_GRID>(row_u, xq, off1, 1, t, su1, s_grid);
                if (t == 0) {
                    gate[(size_t) e * L.n_ff + r] = sg1[0];
                    up[(size_t) e * L.n_ff + r] = su1[0];
                }
            }
            continue;
        }
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = c < n ? ent_tok[e + c] * xb : 0;
            float sg[GRP_NC], su[GRP_NC];
            row_dot2_160_sub8<GRP_NC, STAGE_GRID>(row_g, row_u, xq, off, n, t, sg, su, s_grid);
            if (t < n) {
                gate[(size_t) (e + t) * L.n_ff + r] = sg[t];
                up[(size_t) (e + t) * L.n_ff + r] = su[t];
            }
        }
    }
}

// One TQ2_T down-row term, shared across R rows: decode R weight lanes, load the q8_1
// fragment once per entry, and apply it to every valid row in the tile.
template<int R, int NC, bool STAGE_GRID>
__device__ __forceinline__ void tq2_down_accum_term(
    const uint8_t* blob, const NativeExpertLayout& L, int row_base, int k, int n,
    const block_q8_1* hq, float (&acc)[R][NC], const uint32_t* __restrict__ s_grid) {
    const int kbx = k / 8, iqs = 4 * (k % 8);
    TqLane w[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int row = row_base + rr;
        if (row < L.n_embd) {
            const uint8_t* wr = blob + L.down_off + (size_t) row * L.d_row;
            w[rr] = Split<144>::template load<STAGE_GRID>(wr, kbx, iqs, s_grid);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < n) {
            const Tq2ApplyInput a = tq2_load_apply(hq + (size_t) c * 20 + kbx * 4, iqs);
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (row_base + rr < L.n_embd) acc[rr][c] += tq2_apply_loaded(w[rr], a);
            }
        }
    }
}

template<int R, int SW, bool STAGE_GRID = true>
__global__ void __launch_bounds__(256) tq2_gpu_down_rows_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    static_assert(R == 1 || R == 2 || R == 4, "TQ2_T down rows must be 1, 2 or 4");
    static_assert(SW == 8 || SW == 16 || SW == 32, "TQ2_T down subwarp must be 8, 16 or 32");
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<144, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<144, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    __shared__ uint32_t s_hq_buf[GRP_NC * 20 * 9];
    const int subwarp = threadIdx.x / SW;
    const int lane_in = threadIdx.x % SW;
    const int t = lane_in & 7;
    const int bank = lane_in >> 3;
    constexpr int ROWS_PER_BLOCK = (256 / SW) * R;
    const int row_base = (int) blockIdx.x * ROWS_PER_BLOCK + subwarp * R;
    const block_q8_1* shq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        if (blockIdx.x == 0 && threadIdx.x == 0)
            atomicAdd(&g_tq2_gpu_device_stats[2], (unsigned long long) (e1 - e0));
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            __syncthreads();
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
            const int words = n * (20 * 9);
            for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
            __syncthreads();

            if constexpr (SW == 8) {
                float a[R][GRP_NC], b[R][GRP_NC];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) a[rr][c] = b[rr][c] = 0.0f;
                // Match row_dot_40_sub8's order: (k=t, t+32) + k=t+16, then k=t+8 + k=t+24.
                tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t, n, shq, a, s_grid);
                tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 32, n, shq, a, s_grid);
                tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 16, n, shq, a, s_grid);
                tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 8, n, shq, b, s_grid);
                tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 24, n, shq, b, s_grid);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int row = row_base + rr;
                    if (row < L.n_embd) {
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) {
                            if (c < n) {
                                float v = __fadd_rn(a[rr][c], b[rr][c]);
#pragma unroll
                                for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                                if (t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + row] = v;
                            }
                        }
                    }
                }
            } else {
                float acc[R][GRP_NC];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) acc[rr][c] = 0.0f;
                if constexpr (SW == 16) {
                    if (bank == 0) {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t, n, shq, acc, s_grid);
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 32, n, shq, acc, s_grid);
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 16, n, shq, acc, s_grid);
                    } else {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 8, n, shq, acc, s_grid);
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 24, n, shq, acc, s_grid);
                    }
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int row = row_base + rr;
                        if (row < L.n_embd) {
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) {
                                if (c < n) {
                                    float v = acc[rr][c];
                                    const float other = __shfl_xor_sync(0xffffffffu, v, 8);
                                    if (bank == 0) v = __fadd_rn(v, other);
#pragma unroll
                                    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                                    if (bank == 0 && t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + row] = v;
                                }
                            }
                        }
                    }
                } else { // SW == 32: four 8-lane banks, combined in the same baseline FP32 order.
                    if (bank == 0) {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t, n, shq, acc, s_grid);
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 32, n, shq, acc, s_grid);
                    } else if (bank == 1) {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 16, n, shq, acc, s_grid);
                    } else if (bank == 2) {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 8, n, shq, acc, s_grid);
                    } else {
                        tq2_down_accum_term<R, GRP_NC, STAGE_GRID>(blob, L, row_base, t + 24, n, shq, acc, s_grid);
                    }
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int row = row_base + rr;
                        if (row < L.n_embd) {
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) {
                                if (c < n) {
                                    float v = acc[rr][c];
                                    const float other8 = __shfl_xor_sync(0xffffffffu, v, 8);
                                    if (bank == 0 || bank == 2) v = __fadd_rn(v, other8);
                                    const float other16 = __shfl_xor_sync(0xffffffffu, v, 16);
                                    if (bank == 0) v = __fadd_rn(v, other16);
#pragma unroll
                                    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                                    if (bank == 0 && t == 0) out[(size_t) ent_dst[e + c] * L.n_embd + row] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int tq2_gpu_gu_pair_mode() {
    const char* v = std::getenv("STRATA_TQ2_GPU_GU_PAIR");
    if (!v || !v[0] || std::strcmp(v, "0") == 0) return 0;
    return std::strcmp(v, "1") == 0 ? 1 : -1;
}
int tq2_gpu_down_rows_mode() {
    const char* v = std::getenv("STRATA_TQ2_GPU_DOWN_ROWS");
    if (!v || !v[0] || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "2") == 0) return 2;
    if (std::strcmp(v, "4") == 0) return 4;
    return -1;
}
int tq2_gpu_down_subwarp_mode() {
    const char* v = std::getenv("STRATA_TQ2_GPU_DOWN_SUBWARP");
    if (!v || !v[0] || std::strcmp(v, "8") == 0) return 8;
    if (std::strcmp(v, "16") == 0) return 16;
    if (std::strcmp(v, "32") == 0) return 32;
    return -1;
}
bool tq2_gpu_sm86() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major == 8 && minor == 6;
}
bool tq2_gpu_common_ok() {
    return tq2_gpu_sm86() && !g_old_kernels && !g_no_sub16_gu && !split_off<144>() && g_stage_grid && (tq_sub8_on() || tq_stage_on());
}
bool tq2_gpu_gu_pair_ok(const NativeExpertLayout& L) {
    return tq2_gpu_common_ok() && L.gu_type == 144 && L.d_type == 144 &&
           L.n_embd == 2560 && L.n_ff == 640 &&
           L.gu_row == 20 * sizeof(block_tq2_t) && L.d_row == 5 * sizeof(block_tq2_t) &&
           L.had_block == 0 && L.tail_off == 0 && !L.gu_nib;
}
bool tq2_gpu_down_rows_ok(const NativeExpertLayout& L) {
    return tq2_gpu_common_ok() && L.gu_type == 144 && L.d_type == 144 &&
           L.n_embd == 2560 && L.n_ff == 640 &&
           L.gu_row == 20 * sizeof(block_tq2_t) && L.d_row == 5 * sizeof(block_tq2_t) &&
           L.had_block == 0 && L.tail_off == 0 && !L.gu_nib;
}
template<int R, int SW>
dim3 tq2_gpu_launch_down_rows(int64_t gy, cudaStream_t s, const unsigned long long* grp_ptr,
                              const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                              const block_q8_1* hq, NativeExpertLayout L, float* out) {
    constexpr int ROWS_PER_BLOCK = (256 / SW) * R;
    const dim3 grid((unsigned) ((L.n_embd + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) gy);
    tq2_gpu_down_rows_kernel<R, SW, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return grid;
}
