// SPDX-License-Identifier: MIT
// ii-cuda kernels of language models: rope, slice_update (KV cache writes) and attention.
#include "backends/cuda/kernels_common.cuh"

#include <type_traits>

namespace ii::cuda {

namespace {

// --- rope -----------------------------------------------------------------------------------------------------------

template <class T>
__global__ void rope_kernel(T* __restrict__ y, const T* __restrict__ x, const T* __restrict__ cos,
                            const T* __restrict__ sin, RopeParams p, std::int64_t rows) {
    const std::int64_t size = p.dims[p.rank - 1];
    const std::int64_t n = rows * size;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = i / size;
        const std::int64_t f = i % size;
        if (f >= 2 * p.half) {
            y[i] = x[i];
            continue;
        }
        std::int64_t rest = row;
        std::int64_t table = 0;
        for (int d = p.rank - 2; d >= 0; --d) {
            table += (rest % p.dims[d]) * p.table_strides[d];
            rest /= p.dims[d];
        }
        // Element f is member `second` of pair `pair`.
        const bool second = p.interleaved ? (f & 1) != 0 : f >= p.half;
        const std::int64_t pair = p.interleaved ? f / 2 : (second ? f - p.half : f);
        const std::int64_t partner = p.interleaved ? (second ? f - 1 : f + 1) : (second ? f - p.half : f + p.half);
        const float c = Traits<T>::load(cos[table + pair]);
        const float s = Traits<T>::load(sin[table + pair]);
        const T* in = x + row * size;
        const float self = Traits<T>::load(in[f]);
        const float other = Traits<T>::load(in[partner]);
        // y_a = a cos - b sin, y_b = b cos + a sin
        y[i] = Traits<T>::store(second ? self * c + other * s : self * c - other * s);
    }
}

// --- slice_update ---------------------------------------------------------------------------------------------------

template <class W>
__global__ void slice_update_kernel(std::uint8_t* y, const std::uint8_t* update, SliceUpdateParams p,
                                    std::int64_t words_per_row, std::int64_t n) {
    const std::int64_t start =
        p.start64 ? *static_cast<const std::int64_t*>(p.start) : *static_cast<const std::int32_t*>(p.start);
    if (start < 0 || start > p.axis_size - p.length) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            report_error(p.error, DeviceErrorCode::kSliceUpdateStart, start, p.axis_size, p.length);
        }
        return;
    }
    const W* src = reinterpret_cast<const W*>(update);
    W* dst = reinterpret_cast<W*>(y);
    const std::int64_t chunk = p.length * words_per_row;  // words of one outer slice of update
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t o = i / chunk;
        const std::int64_t rest = i % chunk;
        dst[(o * p.axis_size + start) * words_per_row + rest] = src[i];
    }
}

// --- cache_update ---------------------------------------------------------------------------------------------------

/// One thread per element of x: its rotated value (the pair's partner read from x), converted, stored at its place in
/// the cache.
template <class TX, class TC>
__global__ void cache_update_kernel(TC* __restrict__ cache, const TX* __restrict__ x, const TX* __restrict__ cos,
                                    const TX* __restrict__ sin, CacheUpdateParams p, std::int64_t n) {
    const std::int64_t start =
        p.start64 ? *static_cast<const std::int64_t*>(p.start) : *static_cast<const std::int32_t*>(p.start);
    if (start < 0 || start > p.axis_size - p.length) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            report_error(p.error, DeviceErrorCode::kSliceUpdateStart, start, p.axis_size, p.length);
        }
        return;
    }
    const std::int64_t size = p.dims[p.rank - 1];
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t f = i % size;
        std::int64_t rest = i / size;
        std::int64_t offset = f * p.dest_strides[p.rank - 1] + start * p.start_stride;
        std::int64_t table = 0;
        for (int d = p.rank - 2; d >= 0; --d) {
            const std::int64_t index = rest % p.dims[d];
            rest /= p.dims[d];
            offset += index * p.dest_strides[d];
            table += index * p.table_strides[d];
        }
        float value = Traits<TX>::load(x[i]);
        if (p.rope && f < 2 * p.half) {
            const bool second = p.interleaved ? (f & 1) != 0 : f >= p.half;
            const std::int64_t pair = p.interleaved ? f / 2 : (second ? f - p.half : f);
            const std::int64_t partner = p.interleaved ? (second ? f - 1 : f + 1) : (second ? f - p.half : f + p.half);
            const float c = Traits<TX>::load(cos[table + pair]);
            const float s = Traits<TX>::load(sin[table + pair]);
            const float other = Traits<TX>::load(x[i - f + partner]);
            // y_a = a cos - b sin, y_b = b cos + a sin; the rope's result has x's type before the cast.
            value = Traits<TX>::load(Traits<TX>::store(second ? value * c + other * s : value * c - other * s));
        }
        cache[offset] = Traits<TC>::store(value);
    }
}

// --- attention ------------------------------------------------------------------------------------------------------

/// Warps of an attention block; each step of a block covers kAttentionWarps * 32 keys (one per lane).
constexpr int kAttentionWarps = 4;
constexpr int kStepKeys = kAttentionWarps * 32;
constexpr int kMaxSplits = 256;
/// Features a lane handles at a time: 64 of a key (or value) row, in 8 groups of 8.
constexpr int kSlice = 64;
/// Row stride of the value tile in shared memory (floats): padded so that the lanes' 16-byte stores of their rows
/// spread over the banks.
constexpr int kTileStride = kSlice + 4;
/// Queries from which a prompt runs on tensor cores (flash_attention).
constexpr std::int64_t kFlashMinRows = 16;

/// How a launch covers the problem. The query rows of a KV head (its `group` query heads times the `sq` positions)
/// are taken `rows` at a time by a block, which reads every key and value of its split once for all of them (grouped
/// query attention shares them); the keys are split over blocks when there are too few blocks for the GPU.
struct AttentionLaunch {
    int rows = 1;                 ///< query rows per block: 1, 2, 4 or 8
    int chunks = 2;               ///< value features per lane: 32-feature chunks, 2, 4 or 8
    int group = 1;                ///< query heads per KV head
    int group_rows = 1;           ///< query rows per KV head: group * sq
    std::int64_t row_chunks = 1;  ///< blocks per KV head
    int splits = 1;
    std::int64_t split_size = 0;  ///< keys per split (a multiple of kStepKeys)
    std::int64_t blocks = 0;      ///< without the split
    std::size_t shared = 0;
};

AttentionLaunch plan(const AttentionParams& p, int sm_count) {
    AttentionLaunch l;
    const std::int64_t group_rows = p.heads / p.kv_heads * p.sq;
    if (p.sq == 1) {
        // Decoding: two rows per block (more blocks finish sooner than few blocks with many rows: the time of a
        // block is a chain of memory round trips, and the GPU is otherwise idle).
        l.rows = group_rows >= 2 ? 2 : 1;
    } else {
        // Several positions: up to 8 rows share each key and value read.
        l.rows = group_rows >= 8 ? 8 : (group_rows >= 4 ? 4 : (group_rows >= 2 ? 2 : 1));
        if (group_rows > l.rows && group_rows < 8) {
            l.rows *= 2;  // 3, 5, 6, 7 rows: one block with idle rows rather than two
        }
    }
    l.chunks = p.dv <= 64 ? 2 : (p.dv <= 128 ? 4 : 8);
    l.group = static_cast<int>(p.heads / p.kv_heads);
    l.group_rows = static_cast<int>(group_rows);
    l.row_chunks = (group_rows + l.rows - 1) / l.rows;
    l.blocks = p.batch * p.kv_heads * l.row_chunks;
    const std::int64_t steps = (p.skv + kStepKeys - 1) / kStepKeys;
    std::int64_t splits = 1;
    if (l.blocks < 2 * sm_count && steps > 1) {
        // Few blocks (decoding): one step of keys per split, so that every block finishes after one round trip to
        // memory. The split depends on the capacity of the cache, not on the keys in use, so a recorded launch stays
        // valid; splits past the keys in use return at once.
        splits = steps;
        splits = splits < kMaxSplits ? splits : kMaxSplits;
    }
    const std::int64_t steps_per_split = (steps + splits - 1) / splits;
    l.split_size = (steps_per_split < 1 ? 1 : steps_per_split) * kStepKeys;
    l.splits = static_cast<int>((p.skv + l.split_size - 1) / l.split_size);
    l.splits = l.splits < 1 ? 1 : l.splits;
    // Queries [rows, d], probabilities [warps, rows, 32], m and l of the warps [warps, rows], and the value tiles
    // [warps, 32, kTileStride] whose memory later holds the warps' sums [warps, rows, dv].
    const std::int64_t tiles = kAttentionWarps * 32 * kTileStride;
    const std::int64_t sums = kAttentionWarps * l.rows * p.dv;
    const std::int64_t q_stride = (p.d + 3) / 4 * 4;  // rows of 16-byte multiples
    l.shared = sizeof(float) * static_cast<std::size_t>(l.rows * q_stride + kAttentionWarps * l.rows * 32 +
                                                        2 * kAttentionWarps * l.rows + (tiles > sums ? tiles : sums));
    return l;
}

/// Keys [begin, end) that query position i attends among L keys in use.
struct KeyRange {
    std::int64_t begin;
    std::int64_t end;
};
__device__ __forceinline__ KeyRange key_range(const AttentionParams& p, std::int64_t i, std::int64_t used) {
    const std::int64_t position = i + used - p.sq;
    std::int64_t end = used;
    if (p.causal) {
        end = position + 1 < 0 ? 0 : (position + 1 > used ? used : position + 1);
    }
    std::int64_t begin = 0;
    if (p.window > 0) {
        const std::int64_t first = position - p.window + 1;
        begin = first < 0 ? 0 : (first > used ? used : first);
    }
    return {begin, end};
}

/// Keys in use (`kv_len`, else all of them); a value outside [0, skv] is reported and clamped.
__device__ __forceinline__ std::int64_t keys_in_use(const AttentionParams& p, bool report) {
    if (p.kv_len == nullptr) {
        return p.skv;
    }
    std::int64_t used =
        p.kv_len64 ? *static_cast<const std::int64_t*>(p.kv_len) : *static_cast<const std::int32_t*>(p.kv_len);
    if (used < 0 || used > p.skv) {
        if (report) {
            report_error(p.error, DeviceErrorCode::kKvLength, used, p.skv);
        }
        used = used < 0 ? 0 : p.skv;
    }
    return used;
}

/// Splits that hold keys in use (at least one: it writes the result of rows that attend nothing).
__device__ __forceinline__ int active_splits(const AttentionParams& p, std::int64_t used, int splits,
                                             std::int64_t split_size) {
    if (p.kv_len == nullptr) {
        return splits;
    }
    const std::int64_t needed = (used + split_size - 1) / split_size;
    return static_cast<int>(needed < 1 ? 1 : (needed < splits ? needed : splits));
}

/// Raw 16-byte words of 8 consecutive elements: one for 16-bit types, two for f32.
template <class T>
struct Raw8 {
    static constexpr int kWords = sizeof(T) == 4 ? 2 : 1;
    uint4 w[kWords];
};

/// Loads elements [e, e + 8) of a row of `size` elements (zeros past the row): 16-byte loads when `vector`.
template <class T>
__device__ __forceinline__ Raw8<T> load_raw8(const T* row, int e, int size, bool vector) {
    Raw8<T> r;
    if (vector && e + 8 <= size) {
#pragma unroll
        for (int i = 0; i < Raw8<T>::kWords; ++i) {
            r.w[i] = reinterpret_cast<const uint4*>(row + e)[i];
        }
    } else {
        T* elements = reinterpret_cast<T*>(r.w);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            elements[i] = e + i < size ? row[e + i] : T{};
        }
    }
    return r;
}

template <class T>
__device__ __forceinline__ void widen8(const Raw8<T>& r, float (&v)[8]) {
    const T* elements = reinterpret_cast<const T*>(r.w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = Traits<T>::load(elements[i]);
    }
}

/// Attention for few query rows per KV head (decoding, short prompts, and prompts the tensor-core kernel does not
/// take). A block holds `kRows` query rows of one KV head (grouped-query attention: the rows of all query heads of the
/// group share every key and value read) and takes kStepKeys keys per step, one per lane. A step issues all loads of
/// its key and value rows first (one memory round trip), then each lane computes the scores of its key for all rows,
/// the warp keeps an online softmax per row, the value rows go through a shared tile, and every lane accumulates
/// `kChunks` value features (lane, lane + 32, ...) of all rows over the warp's keys. The warps merge in shared memory
/// at the end. With several splits the result is a partial (m, l, sums) merged by attention_combine_kernel, unless
/// only one split holds keys in use: it then writes the result itself.
template <class TQ, class TKV, int kRows, int kChunks>
__global__ void __launch_bounds__(kAttentionWarps * 32)
    attention_kernel(TQ* __restrict__ out, const TQ* __restrict__ q, const TKV* __restrict__ k,
                     const TKV* __restrict__ v, const void* __restrict__ mask, AttentionParams p, AttentionLaunch l,
                     float* __restrict__ partial) {
    extern __shared__ __align__(16) float shared[];
    // Head sizes and counts of heads and rows fit in 32 bits (checked by the launcher); offsets into memory are 64-bit
    // products. The hot paths avoid divisions by runtime values (each costs hundreds of cycles) and chains of
    // dependent memory accesses: a block of few warps runs one after another what a larger problem would overlap.
    constexpr int kSlices = kChunks / 2;  // value slices of 64 features
    const int d = static_cast<int>(p.d);
    const int dv = static_cast<int>(p.dv);
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int q_stride = (d + 3) / 4 * 4;           // rows of 16-byte multiples
    float* qs = shared;                             // [kRows, q_stride]
    float* ps = qs + kRows * q_stride;              // [warps, kRows, 32]
    float* ms = ps + kAttentionWarps * kRows * 32;  // [warps, kRows]
    float* ls = ms + kAttentionWarps * kRows;       // [warps, kRows]
    float* work = ls + kAttentionWarps * kRows;     // value tiles [warps, 32, kTileStride], later the sums
    float* tile = work + warp * 32 * kTileStride;   // this warp's value tile

    const int kv_heads = static_cast<int>(p.kv_heads);
    const int row_chunk = static_cast<int>(blockIdx.x % static_cast<unsigned>(l.row_chunks));
    const int bh = static_cast<int>(blockIdx.x / static_cast<unsigned>(l.row_chunks));
    const int hk = bh % kv_heads;
    const int b = bh / kv_heads;
    const int sq = static_cast<int>(p.sq);
    const bool vector = d % 8 == 0 && dv % 8 == 0;

    // Rows of the block: (query head g of the group, position i); rows past the group attend nothing.
    int head[kRows];
    int position[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int index = row_chunk * kRows + r;
        const int g = sq == 1 ? index : index / sq;
        position[r] = index - g * sq;
        head[r] = hk * l.group + (index < l.group_rows ? g : 0);
    }
    // Queries first: their loads overlap the read of kv_len.
    {
        constexpr int kParts = kAttentionMaxHead / (kAttentionWarps * 32);  // features of a row per thread
        float values[kRows][kParts];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const TQ* qr = q + ((static_cast<std::int64_t>(b) * p.heads + head[r]) * sq + position[r]) * d;
            const bool valid = row_chunk * kRows + r < l.group_rows;
#pragma unroll
            for (int i = 0; i < kParts; ++i) {
                const int e = static_cast<int>(threadIdx.x) + i * kAttentionWarps * 32;
                values[r][i] = valid && e < d ? Traits<TQ>::load(qr[e]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int i = 0; i < kParts; ++i) {
                const int e = static_cast<int>(threadIdx.x) + i * kAttentionWarps * 32;
                if (e < d) {
                    qs[r * q_stride + e] = values[r][i];
                }
            }
        }
    }

    const std::int64_t used = keys_in_use(p, blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0);
    const int split = static_cast<int>(blockIdx.y);
    const int active = active_splits(p, used, static_cast<int>(gridDim.y), l.split_size);
    if (split >= active) {
        return;
    }
    std::int64_t begin[kRows];
    std::int64_t end[kRows];
    std::int64_t block_begin = used;
    std::int64_t block_end = 0;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const KeyRange range = row_chunk * kRows + r < l.group_rows ? key_range(p, position[r], used) : KeyRange{0, 0};
        begin[r] = range.begin;
        end[r] = range.end;
        if (range.begin < range.end) {
            block_begin = range.begin < block_begin ? range.begin : block_begin;
            block_end = range.end > block_end ? range.end : block_end;
        }
    }
    const std::int64_t split_begin = static_cast<std::int64_t>(split) * l.split_size;
    block_begin = block_begin > split_begin ? block_begin : split_begin;
    block_end = block_end < split_begin + l.split_size ? block_end : split_begin + l.split_size;
    __syncthreads();  // the queries are in shared memory

    const TKV* kh = k + (static_cast<std::int64_t>(b) * kv_heads + hk) * p.skv * d;
    const TKV* vh = v + (static_cast<std::int64_t>(b) * kv_heads + hk) * p.skv * dv;
    float m[kRows];
    float lsum[kRows];  // this lane's share of the sum of probabilities
    float acc[kRows][kChunks];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        m[r] = -infinity();
        lsum[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    float* pw = ps + warp * kRows * 32;
    for (std::int64_t t0 = block_begin; t0 < block_end; t0 += kStepKeys) {
        const std::int64_t first = t0 + warp * 32;  // the warp's keys [first, first + 32)
        if (first >= block_end) {
            break;  // nothing left for this warp (and no further steps)
        }
        const std::int64_t key = first + lane;
        const bool in_block = key < block_end;
        const TKV* krow = kh + (in_block ? key : first) * d;
        const TKV* vrow = vh + (in_block ? key : first) * dv;
        // The first 64 features of the key and of the value row in flight together.
        Raw8<TKV> kraw[8];
        Raw8<TKV> vraw[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            kraw[g] = load_raw8(krow, 8 * g, d, vector);
        }
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            vraw[g] = load_raw8(vrow, 8 * g, dv, vector);
        }
        float s[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            s[r] = 0.0f;
        }
        for (int e0 = 0; e0 < d; e0 += kSlice) {
            if (e0 > 0) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    kraw[g] = load_raw8(krow, e0 + 8 * g, d, vector);
                }
            }
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int e = e0 + 8 * g;
                if (e >= d) {
                    break;
                }
                float kv[8];
                widen8(kraw[g], kv);
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float* qr = qs + r * q_stride + e;
                    if (vector) {
                        const float4 a = *reinterpret_cast<const float4*>(qr);
                        const float4 c = *reinterpret_cast<const float4*>(qr + 4);
                        s[r] = fmaf(a.x, kv[0], s[r]);
                        s[r] = fmaf(a.y, kv[1], s[r]);
                        s[r] = fmaf(a.z, kv[2], s[r]);
                        s[r] = fmaf(a.w, kv[3], s[r]);
                        s[r] = fmaf(c.x, kv[4], s[r]);
                        s[r] = fmaf(c.y, kv[5], s[r]);
                        s[r] = fmaf(c.z, kv[6], s[r]);
                        s[r] = fmaf(c.w, kv[7], s[r]);
                    } else {
                        for (int i = 0; i < 8 && e + i < d; ++i) {
                            s[r] = fmaf(qr[i], kv[i], s[r]);
                        }
                    }
                }
            }
        }
        // Scores, then the rows' maxima over the warp (the shuffles of all rows overlap).
        float top[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float score = -infinity();
            if (in_block && key >= begin[r] && key < end[r]) {
                score = s[r] * p.scale;
                if (p.softcap > 0.0f) {
                    score = p.softcap * tanhf(score / p.softcap);
                }
                if (p.mask_kind != 0) {
                    const std::int64_t offset = b * p.mask_strides[0] + head[r] * p.mask_strides[1] +
                                                position[r] * p.mask_strides[2] + key * p.mask_strides[3];
                    if (p.mask_kind == 1) {
                        score = static_cast<const bool*>(mask)[offset] ? score : -infinity();
                    } else {
                        score += Traits<TQ>::load(static_cast<const TQ*>(mask)[offset]);
                    }
                }
            }
            s[r] = score;
            top[r] = score;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], offset));
            }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float m_new = fmaxf(m[r], top[r]);
            const float correction = m_new == -infinity() ? 1.0f : __expf(m[r] - m_new);
            const float prob = s[r] == -infinity() ? 0.0f : __expf(s[r] - m_new);
            m[r] = m_new;
            lsum[r] = lsum[r] * correction + prob;
            pw[r * 32 + lane] = prob;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                acc[r][c] *= correction;
            }
        }
        // Values: each slice of 64 features goes through the warp's tile (row = key), then lane accumulates features
        // lane and lane + 32 of the slice over the warp's keys below the block end (the others have probability 0 and
        // may be unwritten memory).
        const int count = static_cast<int>(block_end - first < 32 ? block_end - first : 32);
#pragma unroll
        for (int slice = 0; slice < kSlices; ++slice) {
            const int e0 = slice * kSlice;
            if (slice > 0) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    vraw[g] = load_raw8(vrow, e0 + 8 * g, dv, vector);
                }
            }
            __syncwarp();  // the previous slice's tile is consumed
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                float values[8];
                widen8(vraw[g], values);
                float4* dst = reinterpret_cast<float4*>(tile + lane * kTileStride + 8 * g);
                dst[0] = make_float4(values[0], values[1], values[2], values[3]);
                dst[1] = make_float4(values[4], values[5], values[6], values[7]);
            }
            __syncwarp();
#pragma unroll 8
            for (int j = 0; j < count; ++j) {
                const float v0 = tile[j * kTileStride + lane];
                const float v1 = tile[j * kTileStride + lane + 32];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float pj = pw[r * 32 + j];
                    acc[r][2 * slice] = fmaf(pj, v0, acc[r][2 * slice]);
                    acc[r][2 * slice + 1] = fmaf(pj, v1, acc[r][2 * slice + 1]);
                }
            }
        }
        __syncwarp();
    }

    // Merge the warps: m and the sums of probabilities per row, then the value sums (the tiles' memory).
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            lsum[r] += __shfl_xor_sync(0xffffffffu, lsum[r], offset);
        }
    }
    __syncthreads();  // every warp is done with its tile
    float* sums = work;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            ms[warp * kRows + r] = m[r];
            ls[warp * kRows + r] = lsum[r];
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int e = c * 32 + lane;
            if (e < dv) {
                sums[(warp * kRows + r) * dv + e] = acc[r][c];
            }
        }
    }
    __syncthreads();
    const bool final = active == 1;
    // Every thread takes outputs (r, c * 32 + lane) of its warp's share of the rows.
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        if (r % kAttentionWarps != warp || row_chunk * kRows + r >= l.group_rows) {
            continue;
        }
        float top = -infinity();
#pragma unroll
        for (int w = 0; w < kAttentionWarps; ++w) {
            top = fmaxf(top, ms[w * kRows + r]);
        }
        float weight[kAttentionWarps];
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttentionWarps; ++w) {
            const float mw = ms[w * kRows + r];
            weight[w] = mw == -infinity() ? 0.0f : __expf(mw - top);
            total = fmaf(weight[w], ls[w * kRows + r], total);
        }
        const std::int64_t row = (static_cast<std::int64_t>(b) * p.heads + head[r]) * sq + position[r];
        float* part = final ? nullptr : partial + (row * gridDim.y + split) * (dv + 2);
        if (!final && lane == 0) {
            part[0] = top;
            part[1] = total;
        }
        const float inverse = 1.0f / total;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int e = c * 32 + lane;
            if (e >= dv) {
                continue;
            }
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttentionWarps; ++w) {
                value = fmaf(weight[w], sums[(w * kRows + r) * dv + e], value);
            }
            if (final) {
                // Rows that attend nothing: 0 / 0 = NaN, as softmax over no keys.
                out[row * dv + e] = Traits<TQ>::store(total == 0.0f ? quiet_nan() : value * inverse);
            } else {
                part[2 + e] = value;
            }
        }
    }
}

/// Merges the partial results of the splits: one block per query row. Splits past the keys in use hold nothing and
/// are skipped; with only one split in use, the attention kernel wrote the result itself.
template <class TQ>
__global__ void attention_combine_kernel(TQ* __restrict__ out, const float* __restrict__ partial, AttentionParams p,
                                         int splits, std::int64_t split_size) {
    __shared__ float weight[kMaxSplits];
    const int active = active_splits(p, keys_in_use(p, false), splits, split_size);
    if (active == 1) {
        return;
    }
    const std::int64_t row = blockIdx.x;
    const std::int64_t dv = p.dv;
    const float* parts = partial + row * splits * (dv + 2);
    float m = -infinity();
    for (int s = static_cast<int>(threadIdx.x); s < active; s += static_cast<int>(blockDim.x)) {
        m = fmaxf(m, parts[s * (dv + 2)]);
    }
    m = block_reduce(m, [](float a, float b) { return fmaxf(a, b); }, -infinity());
    float total = 0.0f;
    for (int s = static_cast<int>(threadIdx.x); s < active; s += static_cast<int>(blockDim.x)) {
        const float ms = parts[s * (dv + 2)];
        const float w = ms == -infinity() ? 0.0f : expf(ms - m);
        weight[s] = w;
        total += w * parts[s * (dv + 2) + 1];
    }
    total = block_reduce(total, [](float a, float b) { return a + b; }, 0.0f);  // also publishes `weight`
    for (std::int64_t e = threadIdx.x; e < dv; e += blockDim.x) {
        float value = 0.0f;
#pragma unroll 4
        for (int s = 0; s < active; ++s) {
            value = fmaf(weight[s], parts[s * (dv + 2) + 2 + e], value);
        }
        out[row * dv + e] = Traits<TQ>::store(total == 0.0f ? quiet_nan() : value / total);
    }
}

template <class TQ, class TKV, int kRows, int kChunks>
cudaError_t launch_attention_rows(void* out, const void* q, const void* k, const void* v, const void* mask,
                                  const AttentionParams& p, const AttentionLaunch& l, void* workspace,
                                  cudaStream_t stream) {
    auto* kernel = attention_kernel<TQ, TKV, kRows, kChunks>;
    if (l.shared > 48 * 1024) {
        if (const cudaError_t error =
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(l.shared));
            error != cudaSuccess) {
            return error;
        }
    }
    const dim3 grid(static_cast<unsigned>(l.blocks), static_cast<unsigned>(l.splits));
    kernel<<<grid, kAttentionWarps * 32, l.shared, stream>>>(static_cast<TQ*>(out), static_cast<const TQ*>(q),
                                                             static_cast<const TKV*>(k), static_cast<const TKV*>(v),
                                                             mask, p, l, static_cast<float*>(workspace));
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess || l.splits == 1) {
        return error;
    }
    const std::int64_t rows = p.batch * p.heads * p.sq;
    attention_combine_kernel<TQ><<<static_cast<unsigned>(rows), 64, 0, stream>>>(
        static_cast<TQ*>(out), static_cast<const float*>(workspace), p, l.splits, l.split_size);
    return cudaGetLastError();
}

template <class TQ, class TKV, int kRows>
cudaError_t launch_attention_chunks(void* out, const void* q, const void* k, const void* v, const void* mask,
                                    const AttentionParams& p, const AttentionLaunch& l, void* workspace,
                                    cudaStream_t stream) {
    switch (l.chunks) {
    case 2:
        return launch_attention_rows<TQ, TKV, kRows, 2>(out, q, k, v, mask, p, l, workspace, stream);
    case 4:
        return launch_attention_rows<TQ, TKV, kRows, 4>(out, q, k, v, mask, p, l, workspace, stream);
    default:
        return launch_attention_rows<TQ, TKV, kRows, 8>(out, q, k, v, mask, p, l, workspace, stream);
    }
}

template <class TQ, class TKV>
cudaError_t launch_attention(void* out, const void* q, const void* k, const void* v, const void* mask,
                             const AttentionParams& p, const AttentionLaunch& l, void* workspace, cudaStream_t stream) {
    switch (l.rows) {
    case 1:
        return launch_attention_chunks<TQ, TKV, 1>(out, q, k, v, mask, p, l, workspace, stream);
    case 2:
        return launch_attention_chunks<TQ, TKV, 2>(out, q, k, v, mask, p, l, workspace, stream);
    case 4:
        return launch_attention_chunks<TQ, TKV, 4>(out, q, k, v, mask, p, l, workspace, stream);
    default:
        return launch_attention_chunks<TQ, TKV, 8>(out, q, k, v, mask, p, l, workspace, stream);
    }
}

}  // namespace

cudaError_t rope(void* y, const void* x, const void* cos, const void* sin, Scalar type, const RopeParams& params,
                 cudaStream_t stream) {
    std::int64_t numel = 1;
    for (int d = 0; d < params.rank; ++d) {
        numel *= params.dims[d];
    }
    if (numel == 0) {
        return cudaSuccess;
    }
    const std::int64_t rows = numel / params.dims[params.rank - 1];
    return dispatch_float(type, [&](auto tag) {
        using T = decltype(tag);
        rope_kernel<T><<<blocks_for(numel), kThreads, 0, stream>>>(static_cast<T*>(y), static_cast<const T*>(x),
                                                                   static_cast<const T*>(cos),
                                                                   static_cast<const T*>(sin), params, rows);
        return cudaGetLastError();
    });
}

cudaError_t cache_update(void* cache, Scalar cache_type, const void* x, Scalar x_type, const void* cos, const void* sin,
                         const CacheUpdateParams& params, cudaStream_t stream) {
    if (params.rank < 1 || params.rank > kMaxRank) {
        return cudaErrorInvalidValue;
    }
    std::int64_t n = 1;
    for (int d = 0; d < params.rank; ++d) {
        n *= params.dims[d];
    }
    // At least one thread checks the start (and reports a bad one) even when nothing is written.
    return dispatch_float(x_type, [&](auto x_tag) {
        using TX = decltype(x_tag);
        return dispatch_float(cache_type, [&](auto cache_tag) {
            using TC = decltype(cache_tag);
            cache_update_kernel<TX, TC><<<blocks_for(n), kThreads, 0, stream>>>(
                static_cast<TC*>(cache), static_cast<const TX*>(x), static_cast<const TX*>(cos),
                static_cast<const TX*>(sin), params, n);
            return cudaGetLastError();
        });
    });
}

cudaError_t slice_update(void* y, const void* update, const SliceUpdateParams& params, cudaStream_t stream) {
    const std::int64_t bytes = params.outer * params.length * params.inner_bytes;
    auto launch = [&](auto word) {
        using W = decltype(word);
        const std::int64_t words_per_row = params.inner_bytes / static_cast<std::int64_t>(sizeof(W));
        const std::int64_t n = bytes / static_cast<std::int64_t>(sizeof(W));
        // At least one thread checks the start (and reports a bad one) even when nothing is written.
        slice_update_kernel<W><<<blocks_for(n), kThreads, 0, stream>>>(
            static_cast<std::uint8_t*>(y), static_cast<const std::uint8_t*>(update), params, words_per_row, n);
        return cudaGetLastError();
    };
    if (params.inner_bytes % 16 == 0) {
        return launch(uint4{});
    }
    if (params.inner_bytes % 4 == 0) {
        return launch(std::uint32_t{});
    }
    if (params.inner_bytes % 2 == 0) {
        return launch(std::uint16_t{});
    }
    return launch(std::uint8_t{});
}

std::size_t attention_workspace(const AttentionParams& params, int sm_count) {
    const AttentionLaunch l = plan(params, sm_count);
    if (l.splits == 1) {
        return 0;
    }
    return sizeof(float) *
           static_cast<std::size_t>(params.batch * params.heads * params.sq * l.splits * (params.dv + 2));
}

cudaError_t attention(void* out, const void* q, const void* k, const void* v, const void* mask, Scalar q_type,
                      Scalar kv_type, const AttentionParams& params, int sm_count, void* workspace,
                      cudaStream_t stream) {
    if (params.d > kAttentionMaxHead || params.dv > kAttentionMaxHead || params.kv_heads <= 0 ||
        params.heads % params.kv_heads != 0) {
        return cudaErrorInvalidValue;
    }
    if (params.batch * params.heads * params.sq == 0 || params.dv == 0) {
        return cudaSuccess;
    }
    if (params.sq >= kFlashMinRows && flash_attention_supported(params, q_type, kv_type, params.arch)) {
        return flash_attention(out, q, k, v, mask, q_type, kv_type, params, stream);
    }
    const AttentionLaunch l = plan(params, sm_count);
    constexpr std::int64_t kLimit = std::int64_t{1} << 30;  // 32-bit indices of rows and heads in the kernel
    if (params.batch * params.heads * params.sq >= kLimit || l.blocks >= kLimit) {
        return cudaErrorInvalidValue;
    }
    if (q_type == kv_type) {
        return dispatch_float(q_type, [&](auto tag) {
            using T = decltype(tag);
            return launch_attention<T, T>(out, q, k, v, mask, params, l, workspace, stream);
        });
    }
    if (q_type != Scalar::kF32) {
        return cudaErrorInvalidValue;
    }
    return dispatch_float(kv_type, [&](auto tag) {
        using T = decltype(tag);
        return launch_attention<float, T>(out, q, k, v, mask, params, l, workspace, stream);
    });
}

}  // namespace ii::cuda
