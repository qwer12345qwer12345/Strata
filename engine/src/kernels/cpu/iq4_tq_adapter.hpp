#pragma once
#include "iq4_cache.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "tq_states.hpp"
#include <cstring>
namespace strata::kernels::cpu::iq4 {
// Only TQK6/TQK7. Consume the original state decoder and codebook;
// do not rotate or change the source bytes. No pointer is retained.
inline bool repack_tq(int type,const uint8_t* src,size_t row_bytes,Shape sh,
                      Block* q,uint16_t* scales,Error* error=nullptr){
    if((type!=145&&type!=146)||!src||!q||!scales||sh.n<=0||sh.n%128||sh.rows<=0)return false;
    const int kb=tq_kbits(type),nb=sh.n/128;const size_t bs=tq_block_bytes(type);
    if(row_bytes<size_t(nb)*bs)return false;
    const int16_t* table=tq_state_table_for(type);
    for(int r=0;r<sh.rows;++r)for(int b=0;b<nb;++b){
        auto* p=src+size_t(r)*row_bytes+size_t(b)*bs;
        uint32_t states[32];if(kb==6)tq_detail::tq_states<6>(p+2,states);else tq_detail::tq_states<7>(p+2,states);
        int16_t w[128];for(int k=0;k<32;++k)std::memcpy(w+4*k,table+4*states[k],8);
        size_t i=size_t(r)*nb+b;
        if(!encode(w,tq_detail::tq_half_to_float(tq_detail::tq_ld16(p)),q[i],scales[i],error))return false;
    }
    return true;
}
}
