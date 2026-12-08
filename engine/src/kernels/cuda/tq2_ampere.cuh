// TQ2_T-only SM86 grouped expert kernels. Included by iq_kernels.cu after the TQ traits,
// grouped kernels, and TQ staging controls have been defined. No explicit CUDA synchronization is used.

__device__ unsigned long long g_tq2_gpu_device_stats[5] = {}; // GU entries, GU fallback, Down entries, GU weight decodes, Down weight decodes
struct Tq2GpuHostStats {
    std::atomic<uint64_t> gu_pair_launches{0}, gu_pair_blocks{0}, gu_pair_fallback_launches{0};
    std::atomic<uint64_t> down_rows_launches{0}, down_rows_blocks{0}, down_rows_fallback_launches{0};
};
Tq2GpuHostStats g_tq2_gpu_host_stats;
std::atomic<bool> g_tq2_gpu_count_weight_decodes{false};
std::atomic<bool> g_tq2_gpu_gu_note{false}, g_tq2_gpu_down_note[6]{},
    g_tq2_gpu_gu_fallback_note{false}, g_tq2_gpu_down_fallback_note{false};

static_assert(sizeof(block_tq2_t)==34,"Gyro-M TQ2_T block ABI must remain 34 bytes");
static_assert(sizeof(block_q8_1)==36,"q8_1 shared staging is 9 words");
static_assert(640%32==0&&2560%128==0,"supported row tiles must be full");

struct Tq2ApplyInput { int q[4]; float ds; };
__device__ __forceinline__ Tq2ApplyInput tq2_load_apply(const block_q8_1* x,int iqs) {
    const int l=iqs/4;
    const block_q8_1* b8=x+l/2;
    const int* q8=(const int*)b8->qs+4*(l&1);
    Tq2ApplyInput a;
#pragma unroll
    for(int i=0;i<4;++i) a.q[i]=q8[i];
    a.ds=__low2float(b8->ds)*TQ_LUT_I8_SCALE;
    return a;
}
__device__ __forceinline__ float tq2_apply_loaded(const TqLane& w,const Tq2ApplyInput& a) {
    int sumi=0;
#pragma unroll
    for(int i=0;i<4;++i) sumi=ggml_cuda_dp4a(w.q[i],a.q[i],sumi);
    return w.d*a.ds*(float)sumi;
}

// Baseline row_dot_160_sub8 uses p[4][NC]: four independent FP32 streams
// per matrix/entry are required by its exact reduction tree.
// Sequential one-pass GU helper: one weight block is decoded once and
// applied to every entry. Four FP32 partial streams per entry preserve the
// exact baseline p[4][NC] reduction tree; the activation fragment is serial.
template<int NT,bool FUSED,bool COUNT>
__device__ __forceinline__ void tq2_row_dot_160_multi_sub8(
    const uint8_t* row,const block_q8_1* xq,const int32_t* ent_tok,int e0,int nt,
    int t,int r,int sw,float (&sh)[NT][32],float* gate,float* up,bool gate_pass,
    const uint32_t* __restrict__ s_grid) {
    float p0[NT],p1[NT],p2[NT],p3[NT];
#pragma unroll
    for(int c=0;c<NT;++c) p0[c]=p1[c]=p2[c]=p3[c]=0.0f;
#pragma unroll 1
    for(int j=0;j<5;++j) {
#pragma unroll
        for(int v=0;v<4;++v) {
            const int kbx=v+4*j,iqs=4*t;
            const TqLane w=Split<144>::template load<true>(row,kbx,iqs,s_grid);
            if constexpr(COUNT) if(t==0) atomicAdd(&g_tq2_gpu_device_stats[3],1ULL);
#pragma unroll 1
            for(int c=0;c<nt;++c) {
                const Tq2ApplyInput a=tq2_load_apply(xq+(size_t)ent_tok[e0+c]*80+kbx*4,iqs);
                const float val=tq2_apply_loaded(w,a);
                if(v==0) p0[c]+=val;
                else if(v==1) p1[c]+=val;
                else if(v==2) p2[c]+=val;
                else p3[c]+=val;
            }
        }
    }
#pragma unroll 1
    for(int c=0;c<nt;++c) {
        float val=__fadd_rn(__fadd_rn(p0[c],p2[c]),__fadd_rn(p1[c],p3[c]));
#pragma unroll
        for(int o=4;o>0;o>>=1) val+=__shfl_xor_sync(0xffffffffu,val,o);
        if(t==0) {
            if constexpr(FUSED) {
                if(gate_pass) sh[c][sw]=val;
                else sh[c][sw]=__fmul_rn(sh[c][sw]/(1.0f+__expf(-sh[c][sw])),val);
            } else {
                if(gate_pass) gate[(size_t)(e0+c)*640+r]=val;
                else up[(size_t)(e0+c)*640+r]=val;
            }
        }
    }
}

// Paired GU: decode Gate and Up once each, share the Q8_1 fragment.
template<int NC,bool STAGE_GRID=true,bool COUNT=false>
__device__ __forceinline__ void row_dot2_160_sub8(
    const uint8_t* row_g,const uint8_t* row_u,const block_q8_1* x,
    const int (&off)[NC],int n,int t,float (&sg)[NC],float (&su)[NC],
    const uint32_t* __restrict__ s_grid) {
    float pg[4][NC],pu[4][NC];
#pragma unroll
    for(int v=0;v<4;++v)
#pragma unroll
        for(int c=0;c<NC;++c) pg[v][c]=pu[v][c]=0.0f;
#pragma unroll 1
    for(int j=0;j<5;++j) {
#pragma unroll
        for(int v=0;v<4;++v) {
            const int kbx=v+4*j,iqs=4*t;
            const TqLane wg=Split<144>::template load<STAGE_GRID>(row_g,kbx,iqs,s_grid);
            const TqLane wu=Split<144>::template load<STAGE_GRID>(row_u,kbx,iqs,s_grid);
            if constexpr(COUNT) if(t==0) atomicAdd(&g_tq2_gpu_device_stats[3],2ULL);
#pragma unroll
            for(int c=0;c<NC;++c) if(c<n) {
                const Tq2ApplyInput a=tq2_load_apply(x+off[c]+kbx*4,iqs);
                pg[v][c]+=tq2_apply_loaded(wg,a);
                pu[v][c]+=tq2_apply_loaded(wu,a);
            }
        }
    }
#pragma unroll
    for(int c=0;c<NC;++c) if(c<n) {
        sg[c]=__fadd_rn(__fadd_rn(pg[0][c],pg[2][c]),__fadd_rn(pg[1][c],pg[3][c]));
        su[c]=__fadd_rn(__fadd_rn(pu[0][c],pu[2][c]),__fadd_rn(pu[1][c],pu[3][c]));
#pragma unroll
        for(int o=4;o>0;o>>=1) {
            sg[c]+=__shfl_xor_sync(0xffffffffu,sg[c],o);
            su[c]+=__shfl_xor_sync(0xffffffffu,su[c],o);
        }
    }
}

// nt=1/2 paired path. Static SMEM = 4096B LUT + NC*128B transpose.
template<int NC,bool FUSED,bool COUNT>
__global__ void __launch_bounds__(256,4) tq2_gpu_gu_pair_kernel(
    const unsigned long long* __restrict__ grp_ptr,const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,NativeExpertLayout L,
    float* __restrict__ gate,float* __restrict__ up,block_q8_1* __restrict__ hq) {
    const int ng=*n_groups;
    if(blockIdx.y>=ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf,IqGridWords<144,true>::value);
    const uint32_t* grid=stage_iq_grid<144,true>(s_grid_buf,threadIdx.x,256);
    __shared__ float sh[NC][32];
    const int sw=threadIdx.x>>3,t=threadIdx.x&7,warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r=blockIdx.x*32+sw;
    for(int g=blockIdx.y;g<ng;g+=gridDim.y) {
        const int e0=grp_start[g],e1=grp_start[g+1],nt=e1-e0;
        if(nt<=0) continue;
        if(nt>NC) { if(threadIdx.x==0) atomicAdd(&g_tq2_gpu_device_stats[1],(unsigned long long)nt); continue; }
        if(blockIdx.x==0&&threadIdx.x==0) atomicAdd(&g_tq2_gpu_device_stats[0],(unsigned long long)nt);
        const uint8_t* blob=(const uint8_t*)grp_ptr[g];
        const uint8_t* rg=blob+(size_t)r*L.gu_row;
        const uint8_t* ru=blob+L.up_off+(size_t)r*L.gu_row;
        int off[NC];
#pragma unroll
        for(int c=0;c<NC;++c) off[c]=c<nt?ent_tok[e0+c]*80:0;
        float a[NC],b[NC];
        row_dot2_160_sub8<NC,true,COUNT>(rg,ru,xq,off,nt,t,a,b,grid);
        if constexpr(FUSED) {
#pragma unroll
            for(int c=0;c<NC;++c) if(c<nt&&t==c)
                sh[c][sw]=__fmul_rn(a[c]/(1.0f+__expf(-a[c])),b[c]);
            __syncthreads();
            if(warp<nt) q8_1_store(sh[warp][lane],hq,(long long)(e0+warp)*640+blockIdx.x*32+lane);
            __syncthreads();
        } else {
#pragma unroll
            for(int c=0;c<NC;++c) if(c<nt&&t==c) {
                gate[(size_t)(e0+c)*640+r]=a[c];
                up[(size_t)(e0+c)*640+r]=b[c];
            }
        }
    }
}

// nt>=3 one-pass sequential fusion: complete Gate pass -> 1KiB shared
// gate[entry][32 columns] -> complete Up pass -> in-place SwiGLU -> Q8_1.
// Four partial streams per entry are reused between Gate and Up; weights are never revisited.
template<int NT,bool FUSED,bool COUNT>
__global__ void __launch_bounds__(256,4) tq2_gpu_gu_seq_kernel(
    const unsigned long long* __restrict__ grp_ptr,const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,NativeExpertLayout L,
    float* __restrict__ gate,float* __restrict__ up,block_q8_1* __restrict__ hq) {
    static_assert(NT==3||NT==4||NT==6||NT==8,"invalid sequential GU capacity");
    const int ng=*n_groups;
    if(blockIdx.y>=ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf,IqGridWords<144,true>::value);
    const uint32_t* grid=stage_iq_grid<144,true>(s_grid_buf,threadIdx.x,256);
    __shared__ float sh[NT][32];
    const int sw=threadIdx.x>>3,t=threadIdx.x&7,warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r=blockIdx.x*32+sw;
    for(int g=blockIdx.y;g<ng;g+=gridDim.y) {
        const int e0=grp_start[g],e1=grp_start[g+1],nt=e1-e0;
        if(nt<=0) continue;
        if(nt>NT) { if(threadIdx.x==0) atomicAdd(&g_tq2_gpu_device_stats[1],(unsigned long long)nt); continue; }
        if(blockIdx.x==0&&threadIdx.x==0) atomicAdd(&g_tq2_gpu_device_stats[0],(unsigned long long)nt);
        const uint8_t* blob=(const uint8_t*)grp_ptr[g];
        const uint8_t* rg=blob+(size_t)r*L.gu_row;
        const uint8_t* ru=blob+L.up_off+(size_t)r*L.gu_row;
        if(nt<=2) {
            int off[2]={ent_tok[e0]*80,nt==2?ent_tok[e0+1]*80:0};
            float a[2],b[2];
            row_dot2_160_sub8<2,true,COUNT>(rg,ru,xq,off,nt,t,a,b,grid);
            if constexpr(FUSED) {
                for(int c=0;c<2;++c) if(c<nt&&t==c)
                    sh[c][sw]=__fmul_rn(a[c]/(1.0f+__expf(-a[c])),b[c]);
                __syncthreads();
                if(warp<nt) q8_1_store(sh[warp][lane],hq,(long long)(e0+warp)*640+blockIdx.x*32+lane);
                __syncthreads();
            } else {
                for(int c=0;c<2;++c) if(c<nt&&t==c) {
                    gate[(size_t)(e0+c)*640+r]=a[c];
                    up[(size_t)(e0+c)*640+r]=b[c];
                }
            }
        } else {
            // One Gate weight decode is applied across all nt activations.
            tq2_row_dot_160_multi_sub8<NT,FUSED,COUNT>(rg,xq,ent_tok,e0,nt,t,r,sw,sh,gate,up,true,grid);
            __syncthreads();
            // One Up weight decode is applied across all nt activations.
            tq2_row_dot_160_multi_sub8<NT,FUSED,COUNT>(ru,xq,ent_tok,e0,nt,t,r,sw,sh,gate,up,false,grid);
            __syncthreads();
            if constexpr(FUSED) {
                if(warp<nt) q8_1_store(sh[warp][lane],hq,(long long)(e0+warp)*640+blockIdx.x*32+lane);
                __syncthreads();
            }
        }
    }
}

// One Down weight block is decoded once per output row, then applied to all
// entries. The c loop is serial so only one 5-word Q8_1 fragment is live.
template<int R,int NC,bool STAGE_GRID,bool ROUND_ADD=false,bool COUNT=false>
__device__ __forceinline__ void tq2_down_accum_term(
    const uint8_t* blob,const NativeExpertLayout& L,int row_base,int k,int n,
    const block_q8_1* hq,float (&acc)[R][NC],const uint32_t* __restrict__ s_grid,bool count_lane) {
    const int kbx=k/8,iqs=4*(k%8);
#pragma unroll
    for(int rr=0;rr<R;++rr) {
        const int row=row_base+rr;
        if(row<L.n_embd) {
            const TqLane w=Split<144>::template load<STAGE_GRID>(blob+L.down_off+(size_t)row*L.d_row,kbx,iqs,s_grid);
            if constexpr(COUNT) if(count_lane) atomicAdd(&g_tq2_gpu_device_stats[4],1ULL);
#pragma unroll 1
            for(int c=0;c<n;++c) {
                const Tq2ApplyInput a=tq2_load_apply(hq+(size_t)c*20+kbx*4,iqs);
                const float v=tq2_apply_loaded(w,a);
                if constexpr(ROUND_ADD) acc[rr][c]=__fadd_rn(acc[rr][c],v);
                else acc[rr][c]+=v;
            }
        }
    }
}

// NT is a compile-time capacity selected from cap_entries. Static SMEM is
// 4096B LUT + NT*720B q8_1 (maximum 9856B). All entries share one weight pass.
template<int R,int SW,int NT,bool COUNT>
__global__ void __launch_bounds__(256,4) tq2_gpu_down_rows_kernel(
    const unsigned long long* __restrict__ grp_ptr,const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,NativeExpertLayout L,float* __restrict__ out) {
    static_assert(R==2||R==4,"Down R must be 2 or 4");
    static_assert(SW==8||SW==16||SW==32,"Down SW must be 8,16 or 32");
    static_assert(NT==1||NT==2||NT==3||NT==4||NT==6||NT==8,"invalid Down NT");
    const int ng=*n_groups;
    if(blockIdx.y>=ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf,IqGridWords<144,true>::value);
    const uint32_t* s_grid=stage_iq_grid<144,true>(s_grid_buf,threadIdx.x,256);
    __shared__ __align__(16) uint32_t s_hq_buf[NT*20*9];
    const int subwarp=threadIdx.x/SW,lane_in=threadIdx.x%SW;
    const int t=lane_in&7,bank=lane_in>>3;
    constexpr int ROWS_PER_BLOCK=(256/SW)*R;
    const int row_base=(int)blockIdx.x*ROWS_PER_BLOCK+subwarp*R;
    const block_q8_1* sh_hq=reinterpret_cast<const block_q8_1*>(s_hq_buf);
    for(int g=blockIdx.y;g<ng;g+=gridDim.y) {
        const int e0=grp_start[g],e1=grp_start[g+1],n=e1-e0;
        if(n<=0) continue;
        if(n>NT) continue;
        if(blockIdx.x==0&&threadIdx.x==0) atomicAdd(&g_tq2_gpu_device_stats[2],(unsigned long long)n);
        const uint8_t* blob=(const uint8_t*)grp_ptr[g];
        const uint32_t* src=reinterpret_cast<const uint32_t*>(hq+(size_t)e0*20);
        const int words=n*20*9;
        __syncthreads();
        for(int i=threadIdx.x;i<words;i+=256) s_hq_buf[i]=src[i];
        __syncthreads();
        const bool count_lane=(t==0);
        if constexpr(SW==8) {
            // Exact row_dot_40_sub8 tree: s=(t,t+32), s16=(t+16),
            // s8=(t+8), s24=(t+24), then RN(s,s16) + RN(s8,s24).
            float a[R][NT],a16[R][NT],b[R][NT];
#pragma unroll
            for(int rr=0;rr<R;++rr)
#pragma unroll
                for(int c=0;c<NT;++c) a[rr][c]=a16[rr][c]=b[rr][c]=0.0f;
            tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t,n,sh_hq,a,s_grid,count_lane);
            tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+32,n,sh_hq,a,s_grid,count_lane);
            tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+16,n,sh_hq,a16,s_grid,count_lane);
            tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+8,n,sh_hq,b,s_grid,count_lane);
            tq2_down_accum_term<R,NT,true,true,COUNT>(blob,L,row_base,t+24,n,sh_hq,b,s_grid,count_lane);
#pragma unroll
            for(int rr=0;rr<R;++rr) {
                const int row=row_base+rr;
                if(row<L.n_embd) {
#pragma unroll
                    for(int c=0;c<NT;++c) if(c<n) {
                        const float v=__fadd_rn(__fadd_rn(a[rr][c],a16[rr][c]),b[rr][c]);
                        float sum=v;
#pragma unroll
                        for(int o=4;o>0;o>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,o);
                        if(t==0) out[(size_t)ent_dst[e0+c]*L.n_embd+row]=sum;
                    }
                }
            }
        } else {
            float acc[R][NT];
#pragma unroll
            for(int rr=0;rr<R;++rr)
#pragma unroll
                for(int c=0;c<NT;++c) acc[rr][c]=0.0f;
            if constexpr(SW==16) {
                if(bank==0) {
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t,n,sh_hq,acc,s_grid,count_lane);
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+32,n,sh_hq,acc,s_grid,count_lane);
                    tq2_down_accum_term<R,NT,true,true,COUNT>(blob,L,row_base,t+16,n,sh_hq,acc,s_grid,count_lane);
                } else {
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+8,n,sh_hq,acc,s_grid,count_lane);
                    tq2_down_accum_term<R,NT,true,true,COUNT>(blob,L,row_base,t+24,n,sh_hq,acc,s_grid,count_lane);
                }
#pragma unroll
                for(int rr=0;rr<R;++rr) {
                    const int row=row_base+rr;
                    if(row<L.n_embd) {
#pragma unroll
                        for(int c=0;c<NT;++c) if(c<n) {
                            float v=acc[rr][c],other=__shfl_xor_sync(0xffffffffu,v,8);
                            if(bank==0) v=__fadd_rn(v,other);
#pragma unroll
                            for(int o=4;o>0;o>>=1) v+=__shfl_xor_sync(0xffffffffu,v,o);
                            if(bank==0&&t==0) out[(size_t)ent_dst[e0+c]*L.n_embd+row]=v;
                        }
                    }
                }
            } else {
                if(bank==0) {
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t,n,sh_hq,acc,s_grid,count_lane);
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+32,n,sh_hq,acc,s_grid,count_lane);
                } else if(bank==1) {
                    tq2_down_accum_term<R,NT,true,true,COUNT>(blob,L,row_base,t+16,n,sh_hq,acc,s_grid,count_lane);
                } else if(bank==2) {
                    tq2_down_accum_term<R,NT,true,false,COUNT>(blob,L,row_base,t+8,n,sh_hq,acc,s_grid,count_lane);
                } else {
                    tq2_down_accum_term<R,NT,true,true,COUNT>(blob,L,row_base,t+24,n,sh_hq,acc,s_grid,count_lane);
                }
#pragma unroll
                for(int rr=0;rr<R;++rr) {
                    const int row=row_base+rr;
                    if(row<L.n_embd) {
#pragma unroll
                        for(int c=0;c<NT;++c) if(c<n) {
                            float v=acc[rr][c],other8=__shfl_xor_sync(0xffffffffu,v,8);
                            if(bank==0||bank==2) v=__fadd_rn(v,other8);
                            const float other16=__shfl_xor_sync(0xffffffffu,v,16);
                            if(bank==0) v=__fadd_rn(v,other16);
#pragma unroll
                            for(int o=4;o>0;o>>=1) v+=__shfl_xor_sync(0xffffffffu,v,o);
                            if(bank==0&&t==0) out[(size_t)ent_dst[e0+c]*L.n_embd+row]=v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

int tq2_gpu_nt_capacity(int64_t cap_entries) {
    if(cap_entries<=1) return 1;
    if(cap_entries<=2) return 2;
    if(cap_entries<=3) return 3;
    if(cap_entries<=4) return 4;
    if(cap_entries<=6) return 6;
    if(cap_entries<=8) return 8;
    return 0;
}
int tq2_gpu_down_register_budget(int rows,int sw,int nt) {
    // SW8 preserves s, s16 and s8 separately; SW16/32 distribute those
    // partials across 8-lane banks and need one accumulator per entry.
    return (sw==8?3:1)*rows*nt+5+5+8+12+4;
}
bool tq2_gpu_down_shape_supported(int rows,int sw,int nt) {
    if((rows!=2&&rows!=4)||(sw!=8&&sw!=16&&sw!=32)||
       !(nt==1||nt==2||nt==3||nt==4||nt==6||nt==8)||
       tq2_gpu_down_register_budget(rows,sw,nt)>64) return false;
    if(rows==2&&sw==8) return nt<=4;
    if(rows==2) return true;
    if(sw==8) return nt<=2;
    return nt<=6;
}
int tq2_gpu_down_shared_bytes(int nt) { return 4096+nt*20*36; }
int tq2_gpu_gu_shared_bytes(int nt) { return 4096+nt*32*(int)sizeof(float); }

int tq2_gpu_gu_pair_mode() {
    const char* v=std::getenv("STRATA_TQ2_GPU_GU_PAIR");
    if(!v||!v[0]||std::strcmp(v,"0")==0) return 0;
    return std::strcmp(v,"1")==0?1:-1;
}
int tq2_gpu_down_rows_mode() {
    const char* v=std::getenv("STRATA_TQ2_GPU_DOWN_ROWS");
    if(!v||!v[0]||std::strcmp(v,"0")==0) return 0;
    if(std::strcmp(v,"2")==0) return 2;
    if(std::strcmp(v,"4")==0) return 4;
    return -1;
}
int tq2_gpu_down_subwarp_mode() {
    const char* v=std::getenv("STRATA_TQ2_GPU_DOWN_SUBWARP");
    if(!v||!v[0]||std::strcmp(v,"8")==0) return 8;
    if(std::strcmp(v,"16")==0) return 16;
    if(std::strcmp(v,"32")==0) return 32;
    return -1;
}
bool tq2_gpu_sm86() {
    int dev=0,major=0,minor=0;
    if(cudaGetDevice(&dev)!=cudaSuccess||
       cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)!=cudaSuccess||
       cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev)!=cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    return major==8&&minor==6;
}
bool tq2_gpu_common_ok() {
    return tq2_gpu_sm86()&&!g_old_kernels&&!g_no_sub16_gu&&!split_off<144>()&&g_stage_grid&&(tq_sub8_on()||tq_stage_on());
}
bool tq2_gpu_gu_pair_ok(const NativeExpertLayout& L) {
    return tq2_gpu_common_ok()&&tq_sub8_on()&&L.gu_type==144&&L.d_type==144&&
        L.n_embd==2560&&L.n_ff==640&&L.gu_row==20*sizeof(block_tq2_t)&&
        L.d_row==5*sizeof(block_tq2_t)&&L.had_block==0&&L.tail_off==0&&!L.gu_nib;
}
bool tq2_gpu_down_rows_ok(const NativeExpertLayout& L) {
    return tq2_gpu_common_ok()&&L.gu_type==144&&L.d_type==144&&
        L.n_embd==2560&&L.n_ff==640&&L.gu_row==20*sizeof(block_tq2_t)&&
        L.d_row==5*sizeof(block_tq2_t)&&L.had_block==0&&L.tail_off==0&&!L.gu_nib;
}

template<auto Kernel>
bool tq2_gpu_resource_ok() {
    int dev=-1;
    if(cudaGetDevice(&dev)!=cudaSuccess) return false;
    static thread_local int cached_dev=-1;
    static thread_local bool ok=false;
    if(cached_dev!=dev) {
        cudaFuncAttributes a{};
        const cudaError_t err=cudaFuncGetAttributes(&a,(const void*)Kernel);
        ok=err==cudaSuccess&&a.numRegs<=64&&a.localSizeBytes==0;
        if(err!=cudaSuccess) (void)cudaGetLastError();
        cached_dev=dev;
        if(!ok) std::fprintf(stderr,"strata tq2-gpu: resource guard rejected kernel regs=%d local=%d\n",a.numRegs,a.localSizeBytes);
    }
    return ok;
}
template<auto Kernel>
bool tq2_gpu_get_attributes(NativeExpertTq2GpuKernelAttributes* out) {
    cudaFuncAttributes a{};
    const cudaError_t err=cudaFuncGetAttributes(&a,(const void*)Kernel);
    if(err!=cudaSuccess) { (void)cudaGetLastError(); return false; }
    out->registers_per_thread=a.numRegs;
    out->local_bytes_per_thread=a.localSizeBytes;
    out->shared_bytes_per_block=a.sharedSizeBytes;
    out->max_threads_per_block=a.maxThreadsPerBlock;
    return true;
}

template<int NT,bool FUSED,bool COUNT>
bool tq2_gpu_gu_resource_nt() {
    if constexpr(NT<=2) return tq2_gpu_resource_ok<tq2_gpu_gu_pair_kernel<NT,FUSED,COUNT>>();
    else return tq2_gpu_resource_ok<tq2_gpu_gu_seq_kernel<NT,FUSED,COUNT>>();
}
template<int NT,bool FUSED,bool COUNT>
dim3 tq2_gpu_launch_gu_nt(int64_t gy,cudaStream_t s,const unsigned long long* grp_ptr,
    const int32_t* grp_start,const int32_t* n_groups,const int32_t* ent_tok,
    const block_q8_1* xq,NativeExpertLayout L,float* gate,float* up,block_q8_1* hq) {
    const dim3 grid((unsigned)(L.n_ff/32),(unsigned)gy);
    if constexpr(NT<=2)
        tq2_gpu_gu_pair_kernel<NT,FUSED,COUNT><<<grid,256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq);
    else
        tq2_gpu_gu_seq_kernel<NT,FUSED,COUNT><<<grid,256,0,s>>>(grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq);
    return grid;
}
template<int NT,bool FUSED>
bool tq2_gpu_gu_get_attributes_nt(NativeExpertTq2GpuKernelAttributes* out) {
    if constexpr(NT<=2) return tq2_gpu_get_attributes<tq2_gpu_gu_pair_kernel<NT,FUSED,false>>(out);
    else return tq2_gpu_get_attributes<tq2_gpu_gu_seq_kernel<NT,FUSED,false>>(out);
}
bool tq2_gpu_gu_resource_ok(int nt,bool fused,bool count) {
#define TQ2_GU_RES(N) if(nt==N) { \
    if(fused) return count?tq2_gpu_gu_resource_nt<N,true,true>():tq2_gpu_gu_resource_nt<N,true,false>(); \
    return count?tq2_gpu_gu_resource_nt<N,false,true>():tq2_gpu_gu_resource_nt<N,false,false>(); }
    TQ2_GU_RES(1) TQ2_GU_RES(2) TQ2_GU_RES(3) TQ2_GU_RES(4) TQ2_GU_RES(6) TQ2_GU_RES(8)
#undef TQ2_GU_RES
    return false;
}
dim3 tq2_gpu_launch_gu(int nt,bool fused,bool count,int64_t gy,cudaStream_t s,
    const unsigned long long* grp_ptr,const int32_t* grp_start,const int32_t* n_groups,
    const int32_t* ent_tok,const block_q8_1* xq,NativeExpertLayout L,float* gate,float* up,block_q8_1* hq) {
#define TQ2_GU_LAUNCH(N) if(nt==N) { \
    if(fused) return count?tq2_gpu_launch_gu_nt<N,true,true>(gy,s,grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq):tq2_gpu_launch_gu_nt<N,true,false>(gy,s,grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq); \
    return count?tq2_gpu_launch_gu_nt<N,false,true>(gy,s,grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq):tq2_gpu_launch_gu_nt<N,false,false>(gy,s,grp_ptr,grp_start,n_groups,ent_tok,xq,L,gate,up,hq); }
    TQ2_GU_LAUNCH(1) TQ2_GU_LAUNCH(2) TQ2_GU_LAUNCH(3) TQ2_GU_LAUNCH(4) TQ2_GU_LAUNCH(6) TQ2_GU_LAUNCH(8)
#undef TQ2_GU_LAUNCH
    return dim3(0,0,0);
}
bool tq2_gpu_gu_get_attributes(int nt,bool fused,NativeExpertTq2GpuKernelAttributes* out) {
#define TQ2_GU_ATTR(N) if(nt==N) return fused?tq2_gpu_gu_get_attributes_nt<N,true>(out):tq2_gpu_gu_get_attributes_nt<N,false>(out);
    TQ2_GU_ATTR(1) TQ2_GU_ATTR(2) TQ2_GU_ATTR(3) TQ2_GU_ATTR(4) TQ2_GU_ATTR(6) TQ2_GU_ATTR(8)
#undef TQ2_GU_ATTR
    return false;
}

template<int R,int SW,int NT,bool COUNT>
dim3 tq2_gpu_launch_down_rows(int64_t gy,cudaStream_t s,const unsigned long long* grp_ptr,
    const int32_t* grp_start,const int32_t* n_groups,const int32_t* ent_dst,
    const block_q8_1* hq,NativeExpertLayout L,float* out) {
    constexpr int ROWS_PER_BLOCK=(256/SW)*R;
    const dim3 grid((unsigned)((L.n_embd+ROWS_PER_BLOCK-1)/ROWS_PER_BLOCK),(unsigned)gy);
    tq2_gpu_down_rows_kernel<R,SW,NT,COUNT><<<grid,256,0,s>>>(grp_ptr,grp_start,n_groups,ent_dst,hq,L,out);
    return grid;
}
bool tq2_gpu_down_resource_ok(int rows,int sw,int nt,bool count) {
    if(!tq2_gpu_down_shape_supported(rows,sw,nt)) return false;
#define TQ2_DN_RES(R,S,N) if(rows==R&&sw==S&&nt==N) return count?tq2_gpu_resource_ok<tq2_gpu_down_rows_kernel<R,S,N,true>>():tq2_gpu_resource_ok<tq2_gpu_down_rows_kernel<R,S,N,false>>();
    TQ2_DN_RES(2,8,1) TQ2_DN_RES(2,8,2) TQ2_DN_RES(2,8,3) TQ2_DN_RES(2,8,4) 
    TQ2_DN_RES(2,16,1) TQ2_DN_RES(2,16,2) TQ2_DN_RES(2,16,3) TQ2_DN_RES(2,16,4) TQ2_DN_RES(2,16,6) TQ2_DN_RES(2,16,8)
    TQ2_DN_RES(2,32,1) TQ2_DN_RES(2,32,2) TQ2_DN_RES(2,32,3) TQ2_DN_RES(2,32,4) TQ2_DN_RES(2,32,6) TQ2_DN_RES(2,32,8)
    TQ2_DN_RES(4,8,1) TQ2_DN_RES(4,8,2) 
    TQ2_DN_RES(4,16,1) TQ2_DN_RES(4,16,2) TQ2_DN_RES(4,16,3) TQ2_DN_RES(4,16,4) TQ2_DN_RES(4,16,6)
    TQ2_DN_RES(4,32,1) TQ2_DN_RES(4,32,2) TQ2_DN_RES(4,32,3) TQ2_DN_RES(4,32,4) TQ2_DN_RES(4,32,6)
#undef TQ2_DN_RES
    return false;
}
bool tq2_gpu_down_get_attributes(int rows,int sw,int nt,NativeExpertTq2GpuKernelAttributes* out) {
    if(!tq2_gpu_down_shape_supported(rows,sw,nt)) return false;
#define TQ2_DN_ATTR(R,S,N) if(rows==R&&sw==S&&nt==N) return tq2_gpu_get_attributes<tq2_gpu_down_rows_kernel<R,S,N,false>>(out);
    TQ2_DN_ATTR(2,8,1) TQ2_DN_ATTR(2,8,2) TQ2_DN_ATTR(2,8,3) TQ2_DN_ATTR(2,8,4) 
    TQ2_DN_ATTR(2,16,1) TQ2_DN_ATTR(2,16,2) TQ2_DN_ATTR(2,16,3) TQ2_DN_ATTR(2,16,4) TQ2_DN_ATTR(2,16,6) TQ2_DN_ATTR(2,16,8)
    TQ2_DN_ATTR(2,32,1) TQ2_DN_ATTR(2,32,2) TQ2_DN_ATTR(2,32,3) TQ2_DN_ATTR(2,32,4) TQ2_DN_ATTR(2,32,6) TQ2_DN_ATTR(2,32,8)
    TQ2_DN_ATTR(4,8,1) TQ2_DN_ATTR(4,8,2) 
    TQ2_DN_ATTR(4,16,1) TQ2_DN_ATTR(4,16,2) TQ2_DN_ATTR(4,16,3) TQ2_DN_ATTR(4,16,4) TQ2_DN_ATTR(4,16,6)
    TQ2_DN_ATTR(4,32,1) TQ2_DN_ATTR(4,32,2) TQ2_DN_ATTR(4,32,3) TQ2_DN_ATTR(4,32,4) TQ2_DN_ATTR(4,32,6)
#undef TQ2_DN_ATTR
    return false;
}
dim3 tq2_gpu_launch_down_rows_dispatch(int rows,int sw,int nt,bool count,int64_t gy,cudaStream_t s,
    const unsigned long long* grp_ptr,const int32_t* grp_start,const int32_t* n_groups,
    const int32_t* ent_dst,const block_q8_1* hq,NativeExpertLayout L,float* out) {
#define TQ2_DN_LAUNCH(R,S,N) if(rows==R&&sw==S&&nt==N) return count?tq2_gpu_launch_down_rows<R,S,N,true>(gy,s,grp_ptr,grp_start,n_groups,ent_dst,hq,L,out):tq2_gpu_launch_down_rows<R,S,N,false>(gy,s,grp_ptr,grp_start,n_groups,ent_dst,hq,L,out);
    TQ2_DN_LAUNCH(2,8,1) TQ2_DN_LAUNCH(2,8,2) TQ2_DN_LAUNCH(2,8,3) TQ2_DN_LAUNCH(2,8,4) 
    TQ2_DN_LAUNCH(2,16,1) TQ2_DN_LAUNCH(2,16,2) TQ2_DN_LAUNCH(2,16,3) TQ2_DN_LAUNCH(2,16,4) TQ2_DN_LAUNCH(2,16,6) TQ2_DN_LAUNCH(2,16,8)
    TQ2_DN_LAUNCH(2,32,1) TQ2_DN_LAUNCH(2,32,2) TQ2_DN_LAUNCH(2,32,3) TQ2_DN_LAUNCH(2,32,4) TQ2_DN_LAUNCH(2,32,6) TQ2_DN_LAUNCH(2,32,8)
    TQ2_DN_LAUNCH(4,8,1) TQ2_DN_LAUNCH(4,8,2) 
    TQ2_DN_LAUNCH(4,16,1) TQ2_DN_LAUNCH(4,16,2) TQ2_DN_LAUNCH(4,16,3) TQ2_DN_LAUNCH(4,16,4) TQ2_DN_LAUNCH(4,16,6)
    TQ2_DN_LAUNCH(4,32,1) TQ2_DN_LAUNCH(4,32,2) TQ2_DN_LAUNCH(4,32,3) TQ2_DN_LAUNCH(4,32,4) TQ2_DN_LAUNCH(4,32,6)
#undef TQ2_DN_LAUNCH
    return dim3(0,0,0);
}
