// Isolated instantiation of the production Down NB5 source with the exact TqAct ABI.
#include "strata/kernels/cpu/tq_cpu.hpp"
using strata::kernels::cpu::tq_detail::TqAct;
#include "tq_avx2_down_nb5.inl"
#define INST(F,N) template void F<N>(const int16_t*, const uint8_t*, size_t, const TqAct* const*, float* const*, int,int);
INST(down_nb5_quad,1) INST(down_nb5_quad,2) INST(down_nb5_pair,3) INST(down_nb5_pair,4) INST(down_nb5_pair,6)
#undef INST
