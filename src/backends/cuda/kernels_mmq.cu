// SPDX-License-Identifier: MIT
// ii-cuda products of block-quantized weights with many rows of x on int8 tensor cores (prompts), like llama.cpp's
// MMQ: x is quantized to int8 in blocks of 32 (a scale and the scaled sum of each block, like q8_1), the weights are
// decoded to int8 with the scale (and the minimum) of each block of 32 (16 for q6_K) into shared memory, and every
// block's integer products (mma.sync m16n8k32, or two m16n8k16 for 16-element scales) are scaled into f32
// accumulators:
//   sum over a block of w x = sw sx (qw . qx) - mw sum(x),  w = sw qw - mw, x ~ sx qx.
// No decoded copy of the weights and no f16 copy of x; the activations have the precision of ii-cpu's (and
// llama.cpp's) quantized products. Every K step the threads fetch the next step's x and raw weight words into
// registers while the current one is multiplied. Needs compute capability 8.0.
#include "backends/cuda/kernels_common.cuh"

#include <type_traits>

namespace ii::cuda {

namespace {

constexpr int kMmqBlocks = 4;  ///< blocks of 32 per step (K step 128)
constexpr int kMmqK = 32 * kMmqBlocks;
constexpr int kMmqStride = kMmqK + 16;  ///< bytes per row of an int8 tile: 36 words, conflict-free fragment loads

// --- int8 decoders --------------------------------------------------------------------------------------------------

struct UnitScale {
    float lo = 0;   ///< scale of elements [0, 16)
    float hi = 0;   ///< scale of elements [16, 32)
    float min = 0;  ///< w = scale * q - min
};

/// Bits 0..3 of `h` to bit 4 of the 4 bytes of a word (the fifth bit of 4 elements of a q5 block).
__device__ __forceinline__ std::uint32_t spread4(std::uint32_t h) {
    return ((h & 1u) | ((h & 2u) << 7) | ((h & 4u) << 14) | ((h & 8u) << 21)) << 4;
}

/// kWords words of bytes starting at a 2-byte aligned address, fetched as the aligned words around them (one more)
/// and joined by funnel shifts when read. Only the first kBytes bytes belong to the field (the rest of the last word
/// may lie past the end of the block, and of the tensor): aligned words holding none of them are not loaded (zero).
template <int kWords, int kBytes = 4 * kWords>
struct Window {
    static_assert(kBytes > 4 * (kWords - 1) && kBytes <= 4 * kWords, "the field ends in the last word");
    std::uint32_t w[kWords + 1];
    unsigned shift;
    __device__ __forceinline__ void fetch(const std::uint8_t* p) {
        const auto address = reinterpret_cast<std::uintptr_t>(p);
        const auto* aligned = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t{3});
        const int offset = static_cast<int>(address & 3u);
        shift = static_cast<unsigned>(offset) * 8u;
#pragma unroll
        for (int i = 0; i <= kWords; ++i) {
            // Word i covers bytes [4 i - offset, 4 i + 4 - offset) of the field.
            w[i] = 4 * i < kBytes + offset ? aligned[i] : 0u;
        }
    }
    __device__ __forceinline__ std::uint32_t word(int i) const { return __funnelshift_r(w[i], w[i + 1], shift); }
    /// Bytes [4 i + 2, 4 i + 6) (fields that start 2 bytes into a word).
    __device__ __forceinline__ std::uint32_t word2(int i) const { return __funnelshift_r(word(i), word(i + 1), 16); }
};

/// kWords words at an address aligned to 4 (or 16, then loaded 16 bytes at a time).
template <int kWords, int kAlign>
struct Aligned {
    std::uint32_t w[kWords];
    __device__ __forceinline__ void fetch(const std::uint8_t* p) {
        if constexpr (kAlign >= 16 && kWords % 4 == 0) {
#pragma unroll
            for (int i = 0; i < kWords / 4; ++i) {
                const uint4 v = reinterpret_cast<const uint4*>(p)[i];
                w[4 * i] = v.x;
                w[4 * i + 1] = v.y;
                w[4 * i + 2] = v.z;
                w[4 * i + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWords; ++i) {
                w[i] = reinterpret_cast<const std::uint32_t*>(p)[i];
            }
        }
    }
    __device__ __forceinline__ std::uint32_t word(int i) const { return w[i]; }
};

__device__ __forceinline__ float half_bits(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

// A layout fetches what a unit of 32 elements (a classic block, or a sub-block of a K-quant super-block) needs into
// registers (fetch: loads only, so that they are in flight while the previous step is multiplied) and decodes it
// later (decode: the 32 int8 values in order, element e at byte e of w, and the unit's scales: two halves for
// 16-element scales, and minimum: w = scale * q - min).

template <bool kMin>
struct MQ4 {  // q4_0 (d, qs[16]: 18 bytes), q4_1 (d, m, qs[16]: 20 bytes)
    static constexpr int kBlock = 32;
    static constexpr int kBytes = kMin ? 20 : 18;
    static constexpr bool kHalves = false;
    static constexpr bool kHasMin = kMin;
    using Raw = std::conditional_t<kMin, Aligned<5, 4>, Window<5, 18>>;
    static __device__ __forceinline__ void fetch(const std::uint8_t* b, int, Raw& raw) { raw.fetch(b); }
    static __device__ __forceinline__ void decode(const Raw& raw, int, std::uint32_t (&w)[8], UnitScale& s) {
        const std::uint32_t bias = kMin ? 0u : 0x08080808u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            std::uint32_t q;
            if constexpr (kMin) {
                q = raw.word(1 + i);
            } else {
                q = raw.word2(i);
            }
            w[i] = __vsub4(q & 0x0F0F0F0Fu, bias);
            w[4 + i] = __vsub4((q >> 4) & 0x0F0F0F0Fu, bias);
        }
        const std::uint32_t head = raw.word(0);
        s.lo = s.hi = half_bits(head);
        s.min = kMin ? -half_bits(head >> 16) : 0.0f;
    }
};

template <bool kMin>
struct MQ5 {  // q5_0 (d, qh, qs[16]: 22 bytes), q5_1 (d, m, qh, qs[16]: 24 bytes)
    static constexpr int kBlock = 32;
    static constexpr int kBytes = kMin ? 24 : 22;
    static constexpr bool kHalves = false;
    static constexpr bool kHasMin = kMin;
    using Raw = std::conditional_t<kMin, Aligned<6, 4>, Window<6, 22>>;
    static __device__ __forceinline__ void fetch(const std::uint8_t* b, int, Raw& raw) { raw.fetch(b); }
    static __device__ __forceinline__ void decode(const Raw& raw, int, std::uint32_t (&w)[8], UnitScale& s) {
        std::uint32_t qh;
        if constexpr (kMin) {
            qh = raw.word(1);
        } else {
            qh = raw.word2(0);
        }
        const std::uint32_t bias = kMin ? 0u : 0x10101010u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            std::uint32_t q;
            if constexpr (kMin) {
                q = raw.word(2 + i);
            } else {
                q = raw.word2(1 + i);
            }
            w[i] = __vsub4((q & 0x0F0F0F0Fu) | spread4(qh >> (4 * i)), bias);
            w[4 + i] = __vsub4(((q >> 4) & 0x0F0F0F0Fu) | spread4(qh >> (16 + 4 * i)), bias);
        }
        const std::uint32_t head = raw.word(0);
        s.lo = s.hi = half_bits(head);
        s.min = kMin ? -half_bits(head >> 16) : 0.0f;
    }
};

struct MQ8 {  // q8_0 (d, qs[32]: 34 bytes)
    static constexpr int kBlock = 32;
    static constexpr int kBytes = 34;
    static constexpr bool kHalves = false;
    static constexpr bool kHasMin = false;
    using Raw = Window<9, 34>;
    static __device__ __forceinline__ void fetch(const std::uint8_t* b, int, Raw& raw) { raw.fetch(b); }
    static __device__ __forceinline__ void decode(const Raw& raw, int, std::uint32_t (&w)[8], UnitScale& s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = raw.word2(i);
        }
        s.lo = s.hi = half_bits(raw.word(0));
        s.min = 0.0f;
    }
};

/// Byte i (a run-time index) of 16 bytes held in 4 words, without indexing the registers (which would put them in
/// local memory).
__device__ __forceinline__ int byte_of(const std::uint32_t (&w)[4], int i) {
    const std::uint64_t low = w[0] | (static_cast<std::uint64_t>(w[1]) << 32);
    const std::uint64_t high = w[2] | (static_cast<std::uint64_t>(w[3]) << 32);
    return static_cast<int>(((i < 8 ? low : high) >> (8 * (i & 7))) & 0xFFu);
}

/// The 6-bit scale and minimum of sub-block j of q4_k / q5_k from the super-block's first 16 bytes (d, dmin,
/// scales[12]).
__device__ __forceinline__ void mmq_scale_min_k4(int j, const std::uint32_t (&head)[4], int& d, int& m) {
    const int q = 4 + j;  // scales start at byte 4
    if (j < 4) {
        d = byte_of(head, q) & 63;
        m = byte_of(head, q + 4) & 63;
    } else {
        d = (byte_of(head, q + 4) & 0x0F) | ((byte_of(head, q - 4) >> 6) << 4);
        m = (byte_of(head, q + 4) >> 4) | ((byte_of(head, q) >> 6) << 4);
    }
}

template <bool kFive>
struct MQK45 {  // q4_k / q5_k: d, dmin, scales[12], (q5_k: qh[32]), qs[128]; super-blocks of 144 / 176 bytes
    static constexpr int kBlock = 256;
    static constexpr int kBytes = kFive ? 176 : 144;
    static constexpr bool kHalves = false;
    static constexpr bool kHasMin = true;
    // Super-blocks start at multiples of 16 bytes when rows do (k a multiple of 256): 16-byte loads.
    struct Raw {
        Aligned<4, 16> head;
        Aligned<8, 16> qs;
        Aligned<kFive ? 8 : 4, 16> qh;  // unused for q4_k
    };
    static __device__ __forceinline__ void fetch(const std::uint8_t* b, int unit, Raw& raw) {
        raw.head.fetch(b);
        raw.qs.fetch(b + (kFive ? 48 : 16) + 32 * (unit >> 1));
        if constexpr (kFive) {
            raw.qh.fetch(b + 16);
        }
    }
    static __device__ __forceinline__ void decode(const Raw& raw, int unit, std::uint32_t (&w)[8], UnitScale& s) {
        int sc = 0;
        int mn = 0;
        mmq_scale_min_k4(unit, raw.head.w, sc, mn);
        s.lo = s.hi = half_bits(raw.head.w[0]) * static_cast<float>(sc);
        s.min = half_bits(raw.head.w[0] >> 16) * static_cast<float>(mn);
        const int shift = 4 * (unit & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            std::uint32_t word = (raw.qs.w[i] >> shift) & 0x0F0F0F0Fu;
            if constexpr (kFive) {
                word |= ((raw.qh.w[i] >> unit) & 0x01010101u) << 4;
            }
            w[i] = word;
        }
    }
};

struct MQ6_K {  // ql[128], qh[64], scales[16] (int8), d; super-blocks of 210 bytes (2-byte aligned)
    static constexpr int kBlock = 256;
    static constexpr int kBytes = 210;
    static constexpr bool kHalves = true;
    static constexpr bool kHasMin = false;
    static_assert(!kHasMin, "16-element scales without minima");
    struct Raw {
        Window<8> ql;
        Window<8> qh;
        Window<5, 18> tail;  // bytes 192..209: scales[16], d
    };
    static __device__ __forceinline__ void fetch(const std::uint8_t* b, int unit, Raw& raw) {
        const int half = unit >> 2;
        const int t = unit & 3;
        raw.ql.fetch(b + 64 * half + 32 * (t & 1));
        raw.qh.fetch(b + 128 + 32 * half);
        raw.tail.fetch(b + 192);
    }
    static __device__ __forceinline__ void decode(const Raw& raw, int unit, std::uint32_t (&w)[8], UnitScale& s) {
        const int half = unit >> 2;
        const int t = unit & 3;
        // scales[8 half + 2 t] and the next one: bytes 2 t, 2 t + 1 of word 2 half + t / 2 (selected, not indexed).
        const int index = 2 * half + (t >> 1);
        const std::uint32_t word = index == 0   ? raw.tail.word(0)
                                   : index == 1 ? raw.tail.word(1)
                                   : index == 2 ? raw.tail.word(2)
                                                : raw.tail.word(3);
        const std::uint32_t pair = word >> (16 * (t & 1));
        const float d = half_bits(raw.tail.word(4));
        s.lo = d * static_cast<float>(static_cast<std::int8_t>(pair & 0xFFu));
        s.hi = d * static_cast<float>(static_cast<std::int8_t>((pair >> 8) & 0xFFu));
        s.min = 0.0f;
        const int low_shift = 4 * (t >> 1);
        const int high_shift = 2 * t;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t low = (raw.ql.word(i) >> low_shift) & 0x0F0F0F0Fu;
            const std::uint32_t high = (raw.qh.word(i) >> high_shift) & 0x03030303u;
            w[i] = __vsub4(low | (high << 4), 0x20202020u);
        }
    }
};

template <class Fn>
cudaError_t dispatch_mmq(WeightType type, Fn&& fn) {
    switch (type) {
    case WeightType::kQ4_0:
        return fn(MQ4<false>{});
    case WeightType::kQ4_1:
        return fn(MQ4<true>{});
    case WeightType::kQ5_0:
        return fn(MQ5<false>{});
    case WeightType::kQ5_1:
        return fn(MQ5<true>{});
    case WeightType::kQ8_0:
        return fn(MQ8{});
    case WeightType::kQ4_K:
        return fn(MQK45<false>{});
    case WeightType::kQ5_K:
        return fn(MQK45<true>{});
    case WeightType::kQ6_K:
        return fn(MQ6_K{});
    default:
        return cudaErrorInvalidValue;
    }
}

// --- quantize_q8 ----------------------------------------------------------------------------------------------------

/// One warp per 32 elements: the largest magnitude, the int8 values, the scale and the scaled sum.
__global__ void quantize_q8_kernel(std::int8_t* __restrict__ q, float* __restrict__ scales, float* __restrict__ sums,
                                   const float* __restrict__ x, std::int64_t blocks) {
    const std::int64_t block = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x % 32);
    if (block >= blocks) {
        return;
    }
    const float v = x[block * 32 + lane];
    const float top = warp_reduce(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    const float d = top / 127.0f;
    const int value = d == 0.0f ? 0 : __float2int_rn(v / d);
    q[block * 32 + lane] = static_cast<std::int8_t>(value);
    const int total = warp_reduce(value, [](int a, int b) { return a + b; });
    if (lane == 0) {
        scales[block] = d;
        sums[block] = d * static_cast<float>(total);
    }
}

// --- mma ------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_k32(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void mma_k16(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
#endif
}

// --- weight_mmq -----------------------------------------------------------------------------------------------------

/// A tile shape: warps along the rows of x (M) and along the output features (N), and the mma tiles of a warp
/// (16 rows each along M, 8 features each along N).
template <int kWarpsM_, int kWarpsN_, int kTilesM_, int kTilesN_, int kMinBlocks_>
struct MmqTile {
    static constexpr int kMinBlocks = kMinBlocks_;  ///< resident blocks per multiprocessor (bounds the registers)
    static constexpr int kWarpsM = kWarpsM_;
    static constexpr int kWarpsN = kWarpsN_;
    static constexpr int kTilesM = kTilesM_;
    static constexpr int kTilesN = kTilesN_;
    static constexpr int kThreads = kWarpsM * kWarpsN * 32;
    static constexpr int kRows = kWarpsM * kTilesM * 16;  ///< rows of x per block
    static constexpr int kCols = kWarpsN * kTilesN * 8;   ///< output features per block
};
using MmqLarge = MmqTile<4, 2, 2, 4, 1>;  // 128 x 64, 8 warps of 32 x 32
using MmqSmall = MmqTile<2, 2, 2, 4, 3>;  // 64 x 64, 4 warps of 32 x 32

/// Shared memory of a block: one K step (kMmqK elements) of x and of the weights as int8 tiles, with the blocks'
/// scales.
template <class T>
struct MmqShared {
    std::int8_t x[T::kRows][kMmqStride];
    std::int8_t w[T::kCols][kMmqStride];
    float2 x_scale[kMmqBlocks][T::kRows];                ///< (scale, scaled sum) of each block of x
    alignas(16) float w_scale[kMmqBlocks][T::kCols][2];  ///< (scale of [0, 16), minimum): neighbours in one load
    float w_hi[kMmqBlocks][T::kCols];                    ///< scale of [16, 32)
};

/// Four 8 x 8 matrices of 16-bit elements from shared memory (row addresses from lanes 8 i ... 8 i + 7 for matrix i):
/// the A fragment of a 16 x 32 int8 tile, or the B fragments of two 8 x 32 tiles, in one instruction.
__device__ __forceinline__ void load_matrices(std::uint32_t (&r)[4], const void* row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(address));
#else
    (void)row;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

/// y[i, j] = sum over k of x[i, k] w[j, k] (+ bias[j]) for x quantized to int8 [m, k] (scales and sums per block of 32)
/// and w [n, k] in layout L. A block computes T::kRows x T::kCols of y; per K step of 128 its threads store the x and
/// raw weight words they fetched during the previous step into shared memory (the weights decoded to int8), fetch the
/// next step's, and every warp multiplies its part with mma.sync (fragments loaded with ldmatrix).
template <class L, class T>
__global__ void __launch_bounds__(T::kThreads, T::kMinBlocks)
    mmq_kernel(float* __restrict__ y, const std::int8_t* __restrict__ xq, const float* __restrict__ xs,
               const float* __restrict__ xsums, const std::uint8_t* __restrict__ w, const float* __restrict__ bias,
               std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t ldy, std::int64_t steps_per_split,
               float* __restrict__ partial) {
    extern __shared__ __align__(16) std::uint8_t shared_bytes[];
    MmqShared<T>& s = *reinterpret_cast<MmqShared<T>*>(shared_bytes);
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int group = lane >> 2;  // row (A, C) or column (B) of the fragment
    const int in_group = lane & 3;
    const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.y) * T::kRows;
    const std::int64_t col0 = static_cast<std::int64_t>(blockIdx.x) * T::kCols;
    const std::int64_t blocks_per_row = k / 32;
    const std::int64_t row_bytes = k / L::kBlock * L::kBytes;
    constexpr int kUnits = L::kBlock / 32;

    // The warp's part of the tile: rows wr + [0, 16 kTilesM), features wc + [0, 8 kTilesN).
    const int wr = (warp / T::kWarpsN) * T::kTilesM * 16;
    const int wc = (warp % T::kWarpsN) * T::kTilesN * 8;
    float acc[T::kTilesM][T::kTilesN][4];
#pragma unroll
    for (int i = 0; i < T::kTilesM; ++i) {
#pragma unroll
        for (int j = 0; j < T::kTilesN; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
            }
        }
    }
    // K steps of this block's split (blockIdx.z).
    const std::int64_t steps = (k + kMmqK - 1) / kMmqK;
    const std::int64_t first_step = static_cast<std::int64_t>(blockIdx.z) * steps_per_split;
    const std::int64_t last_step = first_step + steps_per_split < steps ? first_step + steps_per_split : steps;

    // What a thread fetches for a step: words of 16 bytes of x, the scales and sums of some of x's blocks, and the
    // raw data of some weight units. Fetched into registers one step ahead (the loads are in flight while the
    // current step is multiplied), stored into shared memory (the weights decoded) at the start of the next.
    constexpr int kXWords = T::kRows * (kMmqK / 16) / T::kThreads;
    constexpr int kXScales = (T::kRows * kMmqBlocks + T::kThreads - 1) / T::kThreads;
    constexpr int kWUnits = T::kCols * kMmqBlocks / T::kThreads;
    static_assert(T::kRows * (kMmqK / 16) % T::kThreads == 0 && T::kCols * kMmqBlocks % T::kThreads == 0);
    uint4 x_words[kXWords];
    float x_scale[kXScales];
    float x_sum[kXScales];
    typename L::Raw raw[kWUnits];
    bool raw_valid[kWUnits];
    // The rows and columns a thread fetches do not change from step to step: their addresses are computed once
    // (null where the row or feature is past the end), each step adds its offset along K.
    const std::int8_t* x_rows[kXWords];
    int x_cols[kXWords];
#pragma unroll
    for (int i = 0; i < kXWords; ++i) {
        const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
        const std::int64_t row = row0 + index / (kMmqK / 16);
        x_cols[i] = (index % (kMmqK / 16)) * 16;
        x_rows[i] = row < m ? xq + row * k + x_cols[i] : nullptr;
    }
    const float* scale_rows[kXScales];
    int scale_blocks[kXScales];
#pragma unroll
    for (int i = 0; i < kXScales; ++i) {
        const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
        const std::int64_t row = row0 + index / kMmqBlocks;
        scale_blocks[i] = index % kMmqBlocks;
        scale_rows[i] =
            index < T::kRows * kMmqBlocks && row < m ? xs + row * blocks_per_row + scale_blocks[i] : nullptr;
    }
    const std::uint8_t* w_rows[kWUnits];
#pragma unroll
    for (int i = 0; i < kWUnits; ++i) {
        const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
        const std::int64_t col = col0 + index / kMmqBlocks;
        w_rows[i] = col < n ? w + col * row_bytes : nullptr;
    }
    const std::int64_t sums_offset = xsums - xs;
    auto fetch = [&](std::int64_t step) {
        const std::int64_t k0 = step * kMmqK;
        const std::int64_t block0 = k0 / 32;
#pragma unroll
        for (int i = 0; i < kXWords; ++i) {
            x_words[i] = x_rows[i] != nullptr && k0 + x_cols[i] < k ? *reinterpret_cast<const uint4*>(x_rows[i] + k0)
                                                                    : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < kXScales; ++i) {
            const bool valid = scale_rows[i] != nullptr && block0 + scale_blocks[i] < blocks_per_row;
            x_scale[i] = valid ? scale_rows[i][block0] : 0.0f;
            x_sum[i] = valid ? scale_rows[i][block0 + sums_offset] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < kWUnits; ++i) {
            const int b = (static_cast<int>(threadIdx.x) + i * T::kThreads) % kMmqBlocks;
            const std::int64_t block = block0 + b;
            raw_valid[i] = w_rows[i] != nullptr && block < blocks_per_row;
            if (raw_valid[i]) {
                L::fetch(w_rows[i] + (block / kUnits) * L::kBytes, static_cast<int>(block % kUnits), raw[i]);
            }
        }
    };
    auto put = [&](std::int64_t step) {
        const std::int64_t k0 = step * kMmqK;
#pragma unroll
        for (int i = 0; i < kXWords; ++i) {
            const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
            *reinterpret_cast<uint4*>(&s.x[index / (kMmqK / 16)][(index % (kMmqK / 16)) * 16]) = x_words[i];
        }
#pragma unroll
        for (int i = 0; i < kXScales; ++i) {
            const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
            if (index < T::kRows * kMmqBlocks) {
                s.x_scale[index % kMmqBlocks][index / kMmqBlocks] = make_float2(x_scale[i], x_sum[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < kWUnits; ++i) {
            const int index = static_cast<int>(threadIdx.x) + i * T::kThreads;
            const int b = index % kMmqBlocks;
            const int r = index / kMmqBlocks;
            const std::int64_t block = k0 / 32 + b;
            std::uint32_t words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            UnitScale scale;
            if (raw_valid[i]) {
                L::decode(raw[i], static_cast<int>(block % kUnits), words, scale);
            }
            uint4* unit = reinterpret_cast<uint4*>(&s.w[r][b * 32]);
            unit[0] = make_uint4(words[0], words[1], words[2], words[3]);
            unit[1] = make_uint4(words[4], words[5], words[6], words[7]);
            s.w_scale[b][r][0] = scale.lo;
            s.w_scale[b][r][1] = scale.min;
            s.w_hi[b][r] = scale.hi;
        }
    };
    if (first_step < last_step) {
        fetch(first_step);
    }
    for (std::int64_t step = first_step; step < last_step; ++step) {
        put(step);
        __syncthreads();
        if (step + 1 < last_step) {
            fetch(step + 1);  // in flight while this step is multiplied
        }
#pragma unroll 1
        for (int b = 0; b < kMmqBlocks; ++b) {
            const int matrix = lane >> 3;
            std::uint32_t a[T::kTilesM][4];
            float sx[T::kTilesM][2];
            [[maybe_unused]] float sum_x[T::kTilesM][2];
#pragma unroll
            for (int i = 0; i < T::kTilesM; ++i) {
                // Matrices: rows 0-7 / 8-15 (bit 0), bytes 0-15 / 16-31 (bit 1) of the 16 x 32 tile.
                load_matrices(a[i], &s.x[wr + 16 * i + (matrix & 1) * 8 + (lane & 7)][b * 32 + (matrix >> 1) * 16]);
                const int r = wr + 16 * i + group;
                const float2 top = s.x_scale[b][r];
                const float2 bottom = s.x_scale[b][r + 8];
                sx[i][0] = top.x;
                sx[i][1] = bottom.x;
                sum_x[i][0] = top.y;
                sum_x[i][1] = bottom.y;
            }
#pragma unroll
            for (int jj = 0; jj < T::kTilesN; jj += 2) {
                // Matrices: tile jj / jj + 1 (bit 1), bytes 0-15 / 16-31 (bit 0): b0, b1 of tile jj, then of jj + 1.
                std::uint32_t bw[4];
                load_matrices(bw, &s.w[wc + 8 * (jj + (matrix >> 1)) + (lane & 7)][b * 32 + (matrix & 1) * 16]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = jj + h;
                    const std::uint32_t b0 = bw[2 * h];
                    const std::uint32_t b1 = bw[2 * h + 1];
                    // The scales of the two features this thread's results belong to (neighbours: one load).
                    const int out_col = wc + 8 * j + in_group * 2;
                    const float4 scales = *reinterpret_cast<const float4*>(&s.w_scale[b][out_col][0]);
                    const float lo0 = scales.x;
                    const float lo1 = scales.z;
                    [[maybe_unused]] const float min0 = scales.y;
                    [[maybe_unused]] const float min1 = scales.w;
#pragma unroll
                    for (int i = 0; i < T::kTilesM; ++i) {
                        int c[4] = {0, 0, 0, 0};
                        if constexpr (L::kHalves) {
                            int c_hi[4] = {0, 0, 0, 0};
                            mma_k16(c, a[i][0], a[i][1], b0);
                            mma_k16(c_hi, a[i][2], a[i][3], b1);
                            const float2 hi = *reinterpret_cast<const float2*>(&s.w_hi[b][out_col]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const float lo = (e & 1) != 0 ? lo1 : lo0;
                                const float hi_e = (e & 1) != 0 ? hi.y : hi.x;
                                acc[i][j][e] += sx[i][e >> 1] *
                                                (lo * static_cast<float>(c[e]) + hi_e * static_cast<float>(c_hi[e]));
                            }
                        } else {
                            mma_k32(c, a[i], b0, b1);
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                float v = sx[i][e >> 1] * ((e & 1) != 0 ? lo1 : lo0) * static_cast<float>(c[e]);
                                if constexpr (L::kHasMin) {
                                    v -= ((e & 1) != 0 ? min1 : min0) * sum_x[i][e >> 1];
                                }
                                acc[i][j][e] += v;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();  // the tiles are written again by the next step
    }
#pragma unroll
    for (int i = 0; i < T::kTilesM; ++i) {
#pragma unroll
        for (int j = 0; j < T::kTilesN; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::int64_t row = row0 + wr + 16 * i + group + (e >> 1) * 8;
                const std::int64_t col = col0 + wc + 8 * j + in_group * 2 + (e & 1);
                if (row < m && col < n) {
                    if (gridDim.z == 1) {
                        y[row * ldy + col] = acc[i][j][e] + (bias != nullptr ? bias[col] : 0.0f);
                    } else {
                        partial[(static_cast<std::int64_t>(blockIdx.z) * m + row) * n + col] = acc[i][j][e];
                    }
                }
            }
        }
    }
}

/// y[i, j] = sum over the splits of partial[s, i, j] (+ bias[j]).
__global__ void mmq_reduce_kernel(float* __restrict__ y, std::int64_t ldy, const float* __restrict__ partial,
                                  const float* __restrict__ bias, std::int64_t m, std::int64_t n, int splits) {
    const std::int64_t total = m * n;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t col = i % n;
        float sum = bias != nullptr ? bias[col] : 0.0f;
        for (int s = 0; s < splits; ++s) {
            sum += partial[s * total + i];
        }
        y[(i / n) * ldy + col] = sum;
    }
}

template <class L, class T>
cudaError_t launch_mmq(float* y, std::int64_t ldy, const std::int8_t* xq, const float* scales, const float* sums,
                       const void* w, const float* bias, std::int64_t m, std::int64_t n, std::int64_t k, int splits,
                       float* partial, cudaStream_t stream) {
    constexpr std::size_t kShared = sizeof(MmqShared<T>);
    auto* kernel = mmq_kernel<L, T>;
    if constexpr (kShared > 48 * 1024) {
        if (const cudaError_t error =
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared));
            error != cudaSuccess) {
            return error;
        }
    }
    const std::int64_t steps = (k + kMmqK - 1) / kMmqK;
    const std::int64_t steps_per_split = (steps + splits - 1) / splits;
    splits = static_cast<int>((steps + steps_per_split - 1) / steps_per_split);
    const dim3 grid(static_cast<unsigned>((n + T::kCols - 1) / T::kCols),
                    static_cast<unsigned>((m + T::kRows - 1) / T::kRows), static_cast<unsigned>(splits));
    kernel<<<grid, T::kThreads, kShared, stream>>>(y, xq, scales, sums, static_cast<const std::uint8_t*>(w), bias, m, n,
                                                   k, ldy, steps_per_split, partial);
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess || splits == 1) {
        return error;
    }
    mmq_reduce_kernel<<<blocks_for(m * n), kThreads, 0, stream>>>(y, ldy, partial, bias, m, n, splits);
    return cudaGetLastError();
}

}  // namespace

int mmq_code_arch() {
    return code_arch_of(mmq_reduce_kernel);
}

bool mmq_supported(WeightType type, int arch) {
    return arch >= 80 && dispatch_mmq(type, [](auto) { return cudaSuccess; }) == cudaSuccess;
}

cudaError_t quantize_q8(std::int8_t* q, float* scales, float* sums, const float* x, std::int64_t rows, std::int64_t k,
                        cudaStream_t stream) {
    if (k % 32 != 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t blocks = rows * (k / 32);
    if (blocks == 0) {
        return cudaSuccess;
    }
    const std::int64_t threads = blocks * 32;
    quantize_q8_kernel<<<static_cast<unsigned>((threads + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        q, scales, sums, x, blocks);
    return cudaGetLastError();
}

namespace {

/// Large tiles reuse every decoded weight for more rows of x, when they still give the GPU enough blocks.
bool large_tiles(std::int64_t m, std::int64_t n) {
    const std::int64_t blocks =
        ((m + MmqLarge::kRows - 1) / MmqLarge::kRows) * ((n + MmqLarge::kCols - 1) / MmqLarge::kCols);
    return blocks >= 160;
}

}  // namespace

int mmq_splits(std::int64_t m, std::int64_t n, std::int64_t k) {
    if (large_tiles(m, n)) {
        return 1;
    }
    const std::int64_t blocks =
        ((m + MmqSmall::kRows - 1) / MmqSmall::kRows) * ((n + MmqSmall::kCols - 1) / MmqSmall::kCols);
    const std::int64_t steps = (k + kMmqK - 1) / kMmqK;
    // Grids of fewer than about four blocks per multiprocessor: split long K (at least 16 K steps per split).
    if (blocks >= 336) {
        return 1;
    }
    std::int64_t splits = (672 + blocks - 1) / blocks;
    splits = splits < steps / 16 ? splits : steps / 16;
    return static_cast<int>(splits < 1 ? 1 : (splits > 8 ? 8 : splits));
}

cudaError_t weight_mmq(float* y, std::int64_t ldy, const std::int8_t* xq, const float* scales, const float* sums,
                       const void* w, WeightType type, const float* bias, std::int64_t m, std::int64_t n,
                       std::int64_t k, float* partial, cudaStream_t stream) {
    if (k % 32 != 0) {
        return cudaErrorInvalidValue;
    }
    if (m == 0 || n == 0) {
        return cudaSuccess;
    }
    const bool large = large_tiles(m, n);
    const int splits = partial != nullptr ? mmq_splits(m, n, k) : 1;
    return dispatch_mmq(type, [&](auto layout) {
        using L = decltype(layout);
        if (k % L::kBlock != 0) {
            return cudaErrorInvalidValue;
        }
        return large ? launch_mmq<L, MmqLarge>(y, ldy, xq, scales, sums, w, bias, m, n, k, 1, nullptr, stream)
                     : launch_mmq<L, MmqSmall>(y, ldy, xq, scales, sums, w, bias, m, n, k, splits, partial, stream);
    });
}

}  // namespace ii::cuda
