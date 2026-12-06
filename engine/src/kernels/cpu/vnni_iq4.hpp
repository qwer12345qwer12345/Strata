#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels::cpu::iq4 {
// CPU-only layout. Within each 64-weight half, low/high nibbles are
// weights [0,32) / [32,64), respectively. Scale is a separate fp16 array.
struct alignas(64) Block { uint8_t q[64]; };
static_assert(sizeof(Block)==64 && alignof(Block)==64);
inline constexpr int8_t code[16]={-120,-92,-72,-56,-42,-28,-18,-6,6,18,28,42,56,72,92,120};
// Rounded Gaussian Lloyd-Max centroids, scaled by 44. All even: AVX2
// can use (code+128)/2 and double the result without maddubs saturation.
enum class Format { VNNI_IQ4_G128, VNNI_IQ3_G128_experimental };
enum class Isa { unavailable, avx2, avxvnni };
Isa best_isa() noexcept;
bool supported(Isa) noexcept;
struct Error { double ref2=0, approx2=0, cross=0, err2=0, maxabs=0; };
float half_to_float(uint16_t) noexcept;
uint16_t float_to_half(float) noexcept;
// w is the original TQ int16 domain, physical weight = w * d / 8192.
// Returns false for nonfinite or unrepresentable scale.
bool encode(const int16_t* w, float d, Block&, uint16_t&, Error* = nullptr) noexcept;
struct ActView { const int8_t* q; const float* d; const int32_t* correction; };
// Arrays owned by caller: n int8, n/32 float scales and int32 corrections.
// Input Q8_0 is n/32 contiguous 34-byte blocks. No inverse Hadamard.
void prepare_act(const void* q8, int n, int8_t* q, float* d, int32_t* correction) noexcept;
struct Matrix { const Block* q; const uint16_t* scale; int n; int rows; };
// Activation and output pointer arrays contain M entries; M=1..8.
// Returns false (no writes) for unsupported ISA/invalid geometry.
bool rows(Isa, Matrix, const ActView*, int M, float* const*, int r0, int r1) noexcept;
bool gate_up(Isa, Matrix, Matrix, const ActView*, int M, float* const*, int r0, int r1) noexcept;
}
