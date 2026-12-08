// TQ2_T-only SM86 grouped expert kernels. Included by iq_kernels.cu after the TQ traits,
// grouped kernels, and TQ staging controls have been defined. No explicit CUDA synchronization is used.

__device__ unsigned long long g_tq2_gpu_device_stats[3] = {}; // paired entries, in-kernel GU fallbacks, down entries

struct Tq2GpuHostStats {
    std::atomic<uint64_t> gu_pair_launches{0}, gu_pair_blocks{0}, gu_pair_fallback_launches{0};
    std::atomic<uint64_t> down_rows_launches{0}, down_rows_blocks{0}, down_rows_fallback_launches{0};
};
Tq2GpuHostStats g_tq2_gpu_host_stats;
std::atomic<bool> g_tq2_gpu_gu_note{false}, g_tq2_gpu_down_note[6]{}, g_tq2_gpu_gu_fallback_note{false}, g_tq2_gpu_down_fallback_note{false};

static_assert(sizeof(block_tq2_t) == 34, "Gyro-M TQ2_T block ABI must remain 34 bytes");
static_assert(sizeof(block_q8_1)==36, "9-word broadcast layout");
static_assert(640%32==0 && 2560%128==0, "all supported warp row tiles are full");
// Source-level live-value budgets, NOT measured ptxas registers:
// GU NC=1/2: 8/16 partials + 10 decoded + 5 activation + 8 decode
// temporaries + 2/4 output + ~17 pointer/control = 50/60 words.
// Down NC<=2: R=2/4 SW8 8/16 partials; SW16/32 4/8 partials;
// one 5-word weight + <=10 activation + 8 decode + ~20 control
// + ~4 reduction/store = 47/55 or 51/59 worst, depending on R/SW.
// All kernels use launch_bounds(256,4); actual numRegs<=64 and
// localSizeBytes==0 are independently checked before opt-in launches.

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
#pragma unroll 1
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

// Two entries at a time: 16 FP32 partial accumulators, never a 32- or
// 48-accumulator nt=4/6 tile. Each CTA owns exactly one q8_1 block per entry.
template<int NC, bool FUSED>
__device__ __forceinline__ void tq2_gu_tile(const uint8_t* rg, const uint8_t* ru,
    const block_q8_1* xq, const int32_t* ent_tok, int e, int t, int r,
    int sw, float (*sh)[32], const uint32_t* grid, float* gate, float* up) {
    int off[NC];
#pragma unroll
    for(int c=0;c<NC;++c) off[c]=ent_tok[e+c]*80;
    float a[NC], b[NC];
    row_dot2_160_sub8<NC,true>(rg,ru,xq,off,NC,t,a,b,grid);
#pragma unroll
    for(int c=0;c<NC;++c) if(t==c) {
        if constexpr(FUSED) sh[c][sw]=__fmul_rn(a[c]/(1.0f+__expf(-a[c])),b[c]);
        else {
            gate[(size_t)(e+c)*640+r]=a[c];
            up[(size_t)(e+c)*640+r]=b[c];
        }
    }
}

template<bool FUSED>
__global__ void __launch_bounds__(256, 4) tq2_gpu_gu_pair_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up, block_q8_1* __restrict__ hq) {
    const int ng=*n_groups;
    if(blockIdx.y>=ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<144,true>::value);
    const uint32_t* grid=stage_iq_grid<144,true>(s_grid_buf,threadIdx.x,256);
    // Four active writer lanes per warp target distinct columns; the
    // quantizer reads one full contiguous row per warp. No bank conflict.
    __shared__ float sh[2][32];
    const int sw=threadIdx.x>>3,t=threadIdx.x&7,warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r=blockIdx.x*32+sw; // exact 640-row guard in host launcher
    for(int g=blockIdx.y;g<ng;g+=gridDim.y) {
        const int e0=grp_start[g],e1=grp_start[g+1],nt=e1-e0;
        if(nt<=0) continue;
        if(blockIdx.x==0 && threadIdx.x==0)
            atomicAdd(&g_tq2_gpu_device_stats[nt<=6?0:1],(unsigned long long)nt);
        const uint8_t* blob=(const uint8_t*)grp_ptr[g];
        const uint8_t* rg=blob+(size_t)r*L.gu_row;
        const uint8_t* ru=blob+L.up_off+(size_t)r*L.gu_row;
        // nt=6 is 2+2+2; nt>6 deliberately uses separate baseline row dots,
        // then the identical fused epilogue (no global gate/up round trip).
        for(int e=e0;e<e1;) {
            const int nc=nt<=6 && e+1<e1?2:1;
            if(nt>6) {
                const int off[1]={ent_tok[e]*80};
                float a[1],b[1];
                row_dot_160_sub8<144,1,true,true>(rg,xq,off,1,t,a,grid);
                row_dot_160_sub8<144,1,true,true>(ru,xq,off,1,t,b,grid);
                if(t==0) {
                    if constexpr(FUSED) sh[0][sw]=__fmul_rn(a[0]/(1.0f+__expf(-a[0])),b[0]);
                    else { gate[(size_t)e*640+r]=a[0]; up[(size_t)e*640+r]=b[0]; }
                }
            } else if(nc==2) tq2_gu_tile<2,FUSED>(rg,ru,xq,ent_tok,e,t,r,sw,sh,grid,gate,up);
            else tq2_gu_tile<1,FUSED>(rg,ru,xq,ent_tok,e,t,r,sw,sh,grid,gate,up);
            if constexpr(FUSED) {
                __syncthreads();
                if(warp<nc) q8_1_store(sh[warp][lane],hq,(long long)(e+warp)*640+blockIdx.x*32+lane);
                __syncthreads();
            }
            e+=nc;
        }
    }
}

// One TQ2_T down-row term, shared across R rows: decode one row at a time, load the q8_1
// fragment once per entry, and apply it to every valid row in the tile.
template<int R, int NC, bool STAGE_GRID, bool ROUND_ADD = false>
__device__ __forceinline__ void tq2_down_accum_term(
    const uint8_t* blob, const NativeExpertLayout& L, int row_base, int k, int n,
    const block_q8_1* hq, float (&acc)[R][NC], const uint32_t* __restrict__ s_grid) {
    const int kbx = k / 8, iqs = 4 * (k % 8);
    // At most one decoded row (5 words) live at a time. Activation fragments
    // are shared across rows; entry tile <=2. All indexing is compile-time.
    Tq2ApplyInput a[NC];
#pragma unroll
    for(int c=0;c<NC;++c) if(c<n)
        a[c]=tq2_load_apply(hq+(size_t)c*20+kbx*4,iqs);
#pragma unroll
    for(int rr=0;rr<R;++rr) {
        const int row=row_base+rr;
        if(row<L.n_embd) {
            const TqLane w=Split<144>::template load<STAGE_GRID>(
                blob+L.down_off+(size_t)row*L.d_row,kbx,iqs,s_grid);
#pragma unroll
            for(int c=0;c<NC;++c) if(c<n) {
                const float v=tq2_apply_loaded(w,a[c]);
                if constexpr(ROUND_ADD) acc[rr][c]=__fadd_rn(acc[rr][c],v);
                else acc[rr][c]+=v;
            }
        }
    }
}

template<int R, int SW, bool STAGE_GRID = true>
__global__ void __launch_bounds__(256, 4) tq2_gpu_down_rows_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    static_assert(R == 1 || R == 2 || R == 4, "TQ2_T down rows must be 1, 2 or 4");
    static_assert(SW == 8 || SW == 16 || SW == 32, "TQ2_T down subwarp must be 8, 16 or 32");
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<144, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<144, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    // 36B q8_1 = 9 words. For a fixed word i, t=0..7 addresses
    // 9*(t/2)+4*(t&1)+1+i = 1,5,10,14,19,23,28,32 (+i).
    // Distinct banks modulo 32, repeated subwarps read identical words
    // (broadcast). The scale word is shared by each lane pair.
    constexpr int STAGE_N = 8, NC = 2;
    __shared__ __align__(16) uint32_t s_hq_buf[STAGE_N * 20 * 9];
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
        for (int tile = e0; tile < e1; tile += STAGE_N) {
            const int staged = min(STAGE_N, e1-tile);
            __syncthreads();
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) tile * 20);
            const int words = staged * (20 * 9);
            for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
            __syncthreads();

            for(int e=tile;e<tile+staged;e+=NC) {
            const int n=min(NC,tile+staged-e);
            const block_q8_1* ax=shq+(size_t)(e-tile)*20;
            if constexpr (SW == 8) {
                float a[R][NC], b[R][NC];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
#pragma unroll
                    for (int c = 0; c < NC; ++c) a[rr][c] = b[rr][c] = 0.0f;
                // Match row_dot_40_sub8's order: (k=t, t+32) + k=t+16, then k=t+8 + k=t+24.
                tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t, n, ax, a, s_grid);
                tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 32, n, ax, a, s_grid);
                tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 16, n, ax, a, s_grid);
                tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 8, n, ax, b, s_grid);
                tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 24, n, ax, b, s_grid);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int row = row_base + rr;
                    if (row < L.n_embd) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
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
                float acc[R][NC];
#pragma unroll
                for (int rr = 0; rr < R; ++rr)
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[rr][c] = 0.0f;
                if constexpr (SW == 16) {
                    if (bank == 0) {
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t, n, ax, acc, s_grid);
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 32, n, ax, acc, s_grid);
                        tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 16, n, ax, acc, s_grid);
                    } else {
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 8, n, ax, acc, s_grid);
                        tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 24, n, ax, acc, s_grid);
                    }
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int row = row_base + rr;
                        if (row < L.n_embd) {
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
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
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t, n, ax, acc, s_grid);
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 32, n, ax, acc, s_grid);
                    } else if (bank == 1) {
                        tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 16, n, ax, acc, s_grid);
                    } else if (bank == 2) {
                        tq2_down_accum_term<R, NC, STAGE_GRID>(blob, L, row_base, t + 8, n, ax, acc, s_grid);
                    } else {
                        tq2_down_accum_term<R, NC, STAGE_GRID, true>(blob, L, row_base, t + 24, n, ax, acc, s_grid);
                    }
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int row = row_base + rr;
                        if (row < L.n_embd) {
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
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
            } // entry pair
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
    return tq2_gpu_common_ok() && tq_sub8_on() && L.gu_type == 144 && L.d_type == 144 &&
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
// A launch-bounds declaration is not a spill proof. Refuse the experimental
// function if the actual loaded binary violates the resource contract.
template<auto Kernel>
bool tq2_gpu_resource_ok() {
    int dev=-1;
    if(cudaGetDevice(&dev)!=cudaSuccess) return false;
    static thread_local int cached_dev=-1;
    static thread_local bool ok=false;
    if(cached_dev!=dev) {
        cudaFuncAttributes a{};
        const cudaError_t err=cudaFuncGetAttributes(&a,(const void*)Kernel);
        ok=err==cudaSuccess && a.numRegs<=64 && a.localSizeBytes==0;
        if(err!=cudaSuccess) (void)cudaGetLastError();
        cached_dev=dev;
        if(!ok) std::fprintf(stderr,"strata tq2-gpu: resource guard rejected kernel regs=%d local=%zu\n",a.numRegs,a.localSizeBytes);
    }
    return ok;
}
template<int R,int SW>
bool tq2_gpu_down_resource_ok() { return tq2_gpu_resource_ok<tq2_gpu_down_rows_kernel<R,SW,true>>(); }
bool tq2_gpu_down_resource_ok(int r,int sw) {
#define TQ2_RES(R,S) if(r==R && sw==S) return tq2_gpu_down_resource_ok<R,S>();
    TQ2_RES(1,8) TQ2_RES(1,16) TQ2_RES(1,32)
    TQ2_RES(2,8) TQ2_RES(2,16) TQ2_RES(2,32)
    TQ2_RES(4,8) TQ2_RES(4,16) TQ2_RES(4,32)
#undef TQ2_RES
    return false;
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
