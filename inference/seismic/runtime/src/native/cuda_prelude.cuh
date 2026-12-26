
#if defined(__MACACC__)
// ---------------------------------------------------------------------------
// Seismic CUDA device library for MetaX (MACA CUDA compatibility, via cucc).
// MetaX's hardware wave holds 64 lanes; its CUDA-compatibility intrinsics
// expose two independent 32-lane halves for shuffles and reductions. This
// prelude keeps the NVIDIA prelude's 32-lane warp contract:
//   - shuffles/reductions select the half-warp overloads (unsigned masks);
//   - ballot/activemask/match_any widen the 32-bit mask to both halves and
//     shift the result of the caller's half into a 32-bit word;
//   - cp.async copies synchronously, ldmatrix and mma are scalar emulations
//     with the documented fragment layouts;
//   - inline PTX is replaced with CUDA intrinsics or portable arithmetic.
// ---------------------------------------------------------------------------
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float seismic_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}
__device__ __forceinline__ unsigned short seismic_f32_to_bf16(float value) {
    return __bfloat16_as_ushort(__float2bfloat16(value));
}
__device__ __forceinline__ float seismic_f16_to_f32(unsigned short value) {
    return __half2float(__ushort_as_half(value));
}
__device__ __forceinline__ unsigned short seismic_f32_to_f16(float value) {
    return __half_as_ushort(__float2half_rn(value));
}

__device__ __forceinline__ unsigned seismic_pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    unsigned result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}
__device__ __forceinline__ unsigned seismic_pack_f16x2(float lo, float hi) {
    __half2 packed = __floats2half2_rn(lo, hi);
    unsigned result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}
__device__ __forceinline__ float2 seismic_unpack_bf16x2(unsigned pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
__device__ __forceinline__ float2 seismic_unpack_f16x2(unsigned pair) {
    const float lo = __half2float(__ushort_as_half((unsigned short)(pair & 0xffffu)));
    const float hi = __half2float(__ushort_as_half((unsigned short)(pair >> 16)));
    return make_float2(lo, hi);
}

__device__ __forceinline__ unsigned seismic_fma_f16x2(unsigned a, unsigned b, unsigned c) {
    __half2 ha, hb, hc;
    __builtin_memcpy(&ha, &a, sizeof(ha));
    __builtin_memcpy(&hb, &b, sizeof(hb));
    __builtin_memcpy(&hc, &c, sizeof(hc));
    __half2 result = __hfma2(ha, hb, hc);
    unsigned out;
    __builtin_memcpy(&out, &result, sizeof(out));
    return out;
}
__device__ __forceinline__ unsigned seismic_fma_bf16x2(unsigned a, unsigned b, unsigned c) {
    __nv_bfloat162 ha, hb, hc;
    __builtin_memcpy(&ha, &a, sizeof(ha));
    __builtin_memcpy(&hb, &b, sizeof(hb));
    __builtin_memcpy(&hc, &c, sizeof(hc));
    __nv_bfloat162 result = __hfma2(ha, hb, hc);
    unsigned out;
    __builtin_memcpy(&out, &result, sizeof(out));
    return out;
}
__device__ __forceinline__ unsigned seismic_mul_f16x2(unsigned a, unsigned b) {
    __half2 ha, hb;
    __builtin_memcpy(&ha, &a, sizeof(ha));
    __builtin_memcpy(&hb, &b, sizeof(hb));
    __half2 result = __hmul2(ha, hb);
    unsigned out;
    __builtin_memcpy(&out, &result, sizeof(out));
    return out;
}
__device__ __forceinline__ unsigned seismic_sub_f16x2(unsigned a, unsigned b) {
    __half2 ha, hb;
    __builtin_memcpy(&ha, &a, sizeof(ha));
    __builtin_memcpy(&hb, &b, sizeof(hb));
    __half2 result = __hsub2(ha, hb);
    unsigned out;
    __builtin_memcpy(&out, &result, sizeof(out));
    return out;
}

__device__ __forceinline__ float seismic_fma_rn(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
__device__ __forceinline__ float seismic_mul_rn(float a, float b) {
    return __fmul_rn(a, b);
}
__device__ __forceinline__ float seismic_add_rn(float a, float b) {
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float seismic_ex2_approx(float x) { return exp2f(x); }
__device__ __forceinline__ float seismic_lg2_approx(float x) { return log2f(x); }
__device__ __forceinline__ float seismic_rcp_approx(float x) { return 1.0f / x; }
__device__ __forceinline__ float seismic_rsqrt_approx(float x) { return rsqrtf(x); }
__device__ __forceinline__ float seismic_tanh_approx(float x) { return tanhf(x); }

__device__ __forceinline__ unsigned seismic_shared_address(const void* shared) {
    return (unsigned)__cvta_generic_to_shared(shared);
}

__device__ __forceinline__ unsigned seismic_ld_nc_u32(const void* global) {
    return __ldg(reinterpret_cast<const unsigned*>(global));
}
__device__ __forceinline__ uint2 seismic_ld_nc_v2(const void* global) {
    return __ldg(reinterpret_cast<const uint2*>(global));
}
__device__ __forceinline__ uint4 seismic_ld_nc_v4(const void* global) {
    return __ldg(reinterpret_cast<const uint4*>(global));
}
__device__ __forceinline__ unsigned seismic_ld_nc_na_u32(const void* global) {
    return __ldg(reinterpret_cast<const unsigned*>(global));
}
__device__ __forceinline__ uint2 seismic_ld_nc_na_v2(const void* global) {
    return __ldg(reinterpret_cast<const uint2*>(global));
}
__device__ __forceinline__ uint4 seismic_ld_nc_na_v4(const void* global) {
    return __ldg(reinterpret_cast<const uint4*>(global));
}

__device__ __forceinline__ void seismic_prefetch_l2(const void* global) { (void)global; }

// MetaX's cucc reports __CUDA_ARCH__ 800: programmatic dependent launch is
// unavailable, so the dependency calls are no-ops (the same as the NVIDIA
// prelude below __CUDA_ARCH__ 900).
__device__ __forceinline__ void seismic_dependency_wait() {}
__device__ __forceinline__ void seismic_dependents_launch() {}
__device__ __forceinline__ void seismic_dependency_start() {}
#define SEISMIC_PROGRAMMATIC_DEPENDENCY

__device__ __forceinline__ void seismic_cp_async_16(void* shared, const void* global) {
    *reinterpret_cast<uint4*>(shared) = *reinterpret_cast<const uint4*>(global);
}
__device__ __forceinline__ void seismic_cp_async_16_zfill(void* shared, const void* global,
                                                          unsigned source_bytes) {
    uint4 value = make_uint4(0u, 0u, 0u, 0u);
    if (source_bytes >= 16u) {
        value = *reinterpret_cast<const uint4*>(global);
    } else if (source_bytes > 0u) {
        unsigned char* destination = reinterpret_cast<unsigned char*>(&value);
        const unsigned char* source = reinterpret_cast<const unsigned char*>(global);
        for (unsigned byte = 0; byte < source_bytes; ++byte) {
            destination[byte] = source[byte];
        }
    }
    *reinterpret_cast<uint4*>(shared) = value;
}
__device__ __forceinline__ void seismic_cp_async_commit() {}
template <int PENDING>
__device__ __forceinline__ void seismic_cp_async_wait() {}
__device__ __forceinline__ void seismic_cp_async_wait_all() {}

// Lane-local 32-lane warp helpers: MetaX's half-warp intrinsics take an
// unsigned 32-bit mask and operate within each 32-lane half of a 64-lane wave.
__device__ __forceinline__ unsigned seismic_metax_lane() { return __lane_id() & 31u; }
__device__ __forceinline__ unsigned seismic_metax_half_shift() {
    return (__lane_id() & 32u) ? 32u : 0u;
}

__device__ __forceinline__ unsigned seismic_shfl_xor_u32(unsigned value, unsigned lane_mask) {
    return __shfl_xor_sync(0xffffffffu, value, (int)lane_mask);
}
__device__ __forceinline__ unsigned seismic_shfl_idx_u32(unsigned value, unsigned source_lane) {
    return __shfl_sync(0xffffffffu, value, (int)source_lane);
}
__device__ __forceinline__ unsigned seismic_shfl_down_u32(unsigned value, unsigned delta) {
    return __shfl_down_sync(0xffffffffu, value, delta);
}
__device__ __forceinline__ unsigned seismic_shfl_up_u32(unsigned value, unsigned delta) {
    return __shfl_up_sync(0xffffffffu, value, delta);
}
__device__ __forceinline__ float seismic_shfl_xor_f32(float value, unsigned lane_mask) {
    return __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(value), lane_mask));
}
__device__ __forceinline__ float seismic_shfl_idx_f32(float value, unsigned source_lane) {
    return __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(value), source_lane));
}
__device__ __forceinline__ float seismic_shfl_down_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_down_u32(__float_as_uint(value), delta));
}
__device__ __forceinline__ float seismic_shfl_up_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_up_u32(__float_as_uint(value), delta));
}

__device__ __forceinline__ float seismic_warp_sum_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = seismic_add_rn(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}
__device__ __forceinline__ float seismic_warp_max_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = fmaxf(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}

__device__ __forceinline__ unsigned seismic_redux_add_u32(unsigned value) {
    return __reduce_add_sync(0xffffffffu, value);
}
__device__ __forceinline__ unsigned seismic_redux_min_u32(unsigned value) {
    return __reduce_min_sync(0xffffffffu, value);
}
__device__ __forceinline__ unsigned seismic_redux_max_u32(unsigned value) {
    return __reduce_max_sync(0xffffffffu, value);
}
__device__ __forceinline__ int seismic_redux_add_s32(int value) {
    return __reduce_add_sync(0xffffffffu, value);
}
__device__ __forceinline__ int seismic_redux_min_s32(int value) {
    return __reduce_min_sync(0xffffffffu, value);
}
__device__ __forceinline__ int seismic_redux_max_s32(int value) {
    return __reduce_max_sync(0xffffffffu, value);
}

__device__ __forceinline__ int seismic_dp4a_s8(int a, int b, int acc) {
    for (int byte = 0; byte < 4; ++byte) {
        const int ai = (int)(signed char)((a >> (8 * byte)) & 0xff);
        const int bi = (int)(signed char)((b >> (8 * byte)) & 0xff);
        acc += ai * bi;
    }
    return acc;
}
__device__ __forceinline__ int seismic_dp4a_u8s8(unsigned a, int b, int acc) {
    for (int byte = 0; byte < 4; ++byte) {
        const int ai = (int)(unsigned char)((a >> (8 * byte)) & 0xff);
        const int bi = (int)(signed char)((b >> (8 * byte)) & 0xff);
        acc += ai * bi;
    }
    return acc;
}

// ldmatrix: scalar loads with the documented lane layout.
__device__ __forceinline__ const unsigned short* seismic_metax_matrix_row(const void* shared,
                                                                         int matrix, int row) {
    const int source = matrix * 8 + row;
    const unsigned long long address =
        __shfl_sync(0xffffffffu, (unsigned long long)(const void*)shared, source);
    return (const unsigned short*)(unsigned long long)address;
}
__device__ __forceinline__ unsigned seismic_metax_pair(const unsigned short* row, int c0, int c1) {
    return (unsigned)row[c0] | ((unsigned)row[c1] << 16);
}
__device__ __forceinline__ void seismic_ldmatrix_x1(unsigned (&fragment)[1], const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int row = lane >> 2;
    const int pair = lane & 3;
    const unsigned short* source = seismic_metax_matrix_row(shared, 0, row);
    fragment[0] = seismic_metax_pair(source, 2 * pair, 2 * pair + 1);
}
__device__ __forceinline__ void seismic_ldmatrix_x2(unsigned (&fragment)[2], const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int row = lane >> 2;
    const int pair = lane & 3;
    for (int matrix = 0; matrix < 2; ++matrix) {
        const unsigned short* source = seismic_metax_matrix_row(shared, matrix, row);
        fragment[matrix] = seismic_metax_pair(source, 2 * pair, 2 * pair + 1);
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x4(unsigned (&fragment)[4], const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int row = lane >> 2;
    const int pair = lane & 3;
    for (int matrix = 0; matrix < 4; ++matrix) {
        const unsigned short* source = seismic_metax_matrix_row(shared, matrix, row);
        fragment[matrix] = seismic_metax_pair(source, 2 * pair, 2 * pair + 1);
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x1_trans(unsigned (&fragment)[1],
                                                          const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int column = lane >> 2;
    const int row = 2 * (lane & 3);
    const unsigned short* low = seismic_metax_matrix_row(shared, 0, row);
    const unsigned short* high = seismic_metax_matrix_row(shared, 0, row + 1);
    fragment[0] = (unsigned)low[column] | ((unsigned)high[column] << 16);
}
__device__ __forceinline__ void seismic_ldmatrix_x2_trans(unsigned (&fragment)[2],
                                                          const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int column = lane >> 2;
    const int row = 2 * (lane & 3);
    for (int matrix = 0; matrix < 2; ++matrix) {
        const unsigned short* low = seismic_metax_matrix_row(shared, matrix, row);
        const unsigned short* high = seismic_metax_matrix_row(shared, matrix, row + 1);
        fragment[matrix] = (unsigned)low[column] | ((unsigned)high[column] << 16);
    }
}
__device__ __forceinline__ void seismic_ldmatrix_x4_trans(unsigned (&fragment)[4],
                                                          const void* shared) {
    const int lane = (int)seismic_metax_lane();
    const int column = lane >> 2;
    const int row = 2 * (lane & 3);
    for (int matrix = 0; matrix < 4; ++matrix) {
        const unsigned short* low = seismic_metax_matrix_row(shared, matrix, row);
        const unsigned short* high = seismic_metax_matrix_row(shared, matrix, row + 1);
        fragment[matrix] = (unsigned)low[column] | ((unsigned)high[column] << 16);
    }
}

// Scalar emulation of the warp-level tensor-core MMA with the exact fragment
// layouts the NVIDIA prelude documents. Each 32-lane warp executes
// independently; the lane layout matches mma.sync.
__device__ __forceinline__ float2 seismic_metax_unpack_pair(unsigned word, bool bf16) {
    return bf16 ? seismic_unpack_bf16x2(word) : seismic_unpack_f16x2(word);
}

template <bool BF16>
__device__ __forceinline__ void seismic_metax_mma_m16n8k16_f32(float (&acc)[4],
                                                               const unsigned (&a)[4],
                                                               const unsigned (&b)[2]) {
    const int lane = (int)seismic_metax_lane();
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int column0 = 2 * thread;
    const int column1 = column0 + 1;
    float a_row_g[16];
    float a_row_g8[16];
    float b_col0[16];
    float b_col1[16];
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        const int source = group * 4 + tp;
        const float2 p0 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[0], source), BF16);
        const float2 p2 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[2], source), BF16);
        const float2 p1 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[1], source), BF16);
        const float2 p3 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[3], source), BF16);
        a_row_g[2 * tp] = p0.x;
        a_row_g[2 * tp + 1] = p0.y;
        a_row_g[8 + 2 * tp] = p2.x;
        a_row_g[8 + 2 * tp + 1] = p2.y;
        a_row_g8[2 * tp] = p1.x;
        a_row_g8[2 * tp + 1] = p1.y;
        a_row_g8[8 + 2 * tp] = p3.x;
        a_row_g8[8 + 2 * tp + 1] = p3.y;
    }
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        const int source0 = column0 * 4 + tp;
        const int source1 = column1 * 4 + tp;
        const float2 q0 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[0], source0), BF16);
        const float2 q1 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[1], source0), BF16);
        const float2 r0 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[0], source1), BF16);
        const float2 r1 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[1], source1), BF16);
        b_col0[2 * tp] = q0.x;
        b_col0[2 * tp + 1] = q0.y;
        b_col0[8 + 2 * tp] = q1.x;
        b_col0[8 + 2 * tp + 1] = q1.y;
        b_col1[2 * tp] = r0.x;
        b_col1[2 * tp + 1] = r0.y;
        b_col1[8 + 2 * tp] = r1.x;
        b_col1[8 + 2 * tp + 1] = r1.y;
    }
    float c00 = acc[0], c01 = acc[1], c10 = acc[2], c11 = acc[3];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        c00 = __fmaf_rn(a_row_g[k], b_col0[k], c00);
        c01 = __fmaf_rn(a_row_g[k], b_col1[k], c01);
        c10 = __fmaf_rn(a_row_g8[k], b_col0[k], c10);
        c11 = __fmaf_rn(a_row_g8[k], b_col1[k], c11);
    }
    acc[0] = c00;
    acc[1] = c01;
    acc[2] = c10;
    acc[3] = c11;
}

__device__ __forceinline__ void seismic_mma_m16n8k16_f16(float (&acc)[4], const unsigned (&a)[4],
                                                         const unsigned (&b)[2]) {
    seismic_metax_mma_m16n8k16_f32<false>(acc, a, b);
}
__device__ __forceinline__ void seismic_mma_m16n8k16_bf16(float (&acc)[4], const unsigned (&a)[4],
                                                          const unsigned (&b)[2]) {
    seismic_metax_mma_m16n8k16_f32<true>(acc, a, b);
}

// Single-column MMA for one-row GEMV blocks (`SharedRow` / `S8Rows<true>`):
// every one-row block replicates the same activation column across all B
// fragment columns, and the epilogue stores only column 0 (on lanes t = 0).
// Keeping the exact per-k accumulation order preserves bit-identical results
// with the multi-row GEMV path while halving the FMA chain and B shuffles.
template <bool BF16>
__device__ __forceinline__ void seismic_metax_mma_m16n8k16_f32_one(float (&acc)[4],
                                                                  const unsigned (&a)[4],
                                                                  const unsigned (&b)[2]) {
    const int lane = (int)seismic_metax_lane();
    const int group = lane >> 2;
    const int thread = lane & 3;
    (void)thread;
    float a_row_g[16];
    float a_row_g8[16];
    float b_col0[16];
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        const int source = group * 4 + tp;
        const float2 p0 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[0], source), BF16);
        const float2 p2 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[2], source), BF16);
        const float2 p1 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[1], source), BF16);
        const float2 p3 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, a[3], source), BF16);
        a_row_g[2 * tp] = p0.x;
        a_row_g[2 * tp + 1] = p0.y;
        a_row_g[8 + 2 * tp] = p2.x;
        a_row_g[8 + 2 * tp + 1] = p2.y;
        a_row_g8[2 * tp] = p1.x;
        a_row_g8[2 * tp + 1] = p1.y;
        a_row_g8[8 + 2 * tp] = p3.x;
        a_row_g8[8 + 2 * tp + 1] = p3.y;
        const float2 q0 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[0], tp), BF16);
        const float2 q1 = seismic_metax_unpack_pair(__shfl_sync(0xffffffffu, b[1], tp), BF16);
        b_col0[2 * tp] = q0.x;
        b_col0[2 * tp + 1] = q0.y;
        b_col0[8 + 2 * tp] = q1.x;
        b_col0[8 + 2 * tp + 1] = q1.y;
    }
    float c00 = acc[0], c10 = acc[2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        c00 = __fmaf_rn(a_row_g[k], b_col0[k], c00);
        c10 = __fmaf_rn(a_row_g8[k], b_col0[k], c10);
    }
    acc[0] = c00;
    acc[2] = c10;
}

__device__ __forceinline__ void seismic_mma_m16n8k16_f16_one(float (&acc)[4], const unsigned (&a)[4],
                                                            const unsigned (&b)[2]) {
    seismic_metax_mma_m16n8k16_f32_one<false>(acc, a, b);
}
__device__ __forceinline__ void seismic_mma_m16n8k16_bf16_one(float (&acc)[4], const unsigned (&a)[4],
                                                             const unsigned (&b)[2]) {
    seismic_metax_mma_m16n8k16_f32_one<true>(acc, a, b);
}
__device__ __forceinline__ void seismic_mma_m16n8k16_f16_acc16(unsigned (&acc)[2],
                                                               const unsigned (&a)[4],
                                                               const unsigned (&b)[2]) {
    float wide[4];
    const float2 c0 = seismic_unpack_f16x2(acc[0]);
    const float2 c1 = seismic_unpack_f16x2(acc[1]);
    wide[0] = c0.x;
    wide[1] = c0.y;
    wide[2] = c1.x;
    wide[3] = c1.y;
    seismic_metax_mma_m16n8k16_f32<false>(wide, a, b);
    acc[0] = seismic_pack_f16x2(wide[0], wide[1]);
    acc[1] = seismic_pack_f16x2(wide[2], wide[3]);
}

__device__ __forceinline__ int seismic_metax_s8_byte(unsigned word, int byte) {
    return (int)(signed char)((word >> (8 * byte)) & 0xffu);
}

__device__ __forceinline__ void seismic_metax_mma_m16n8k16_s8_accum(int (&acc)[4], unsigned a0,
                                                                  unsigned a1, unsigned b) {
    const int lane = (int)seismic_metax_lane();
    const int group = lane >> 2;
    const int thread = lane & 3;
    const int column0 = 2 * thread;
    const int column1 = column0 + 1;
    int a_row_g[16];
    int a_row_g8[16];
    int b_col0[16];
    int b_col1[16];
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        const unsigned wa0 = __shfl_sync(0xffffffffu, a0, group * 4 + tp);
        const unsigned wa1 = __shfl_sync(0xffffffffu, a1, group * 4 + tp);
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
            a_row_g[4 * tp + byte] = seismic_metax_s8_byte(wa0, byte);
            a_row_g8[4 * tp + byte] = seismic_metax_s8_byte(wa1, byte);
        }
        const unsigned wb0 = __shfl_sync(0xffffffffu, b, column0 * 4 + tp);
        const unsigned wb1 = __shfl_sync(0xffffffffu, b, column1 * 4 + tp);
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
            b_col0[4 * tp + byte] = seismic_metax_s8_byte(wb0, byte);
            b_col1[4 * tp + byte] = seismic_metax_s8_byte(wb1, byte);
        }
    }
    int c00 = acc[0], c01 = acc[1], c10 = acc[2], c11 = acc[3];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        c00 += a_row_g[k] * b_col0[k];
        c01 += a_row_g[k] * b_col1[k];
        c10 += a_row_g8[k] * b_col0[k];
        c11 += a_row_g8[k] * b_col1[k];
    }
    acc[0] = c00;
    acc[1] = c01;
    acc[2] = c10;
    acc[3] = c11;
}

__device__ __forceinline__ void seismic_mma_m16n8k32_s8(int (&acc)[4], const unsigned (&a)[4],
                                                        const unsigned (&b)[2]) {
    seismic_metax_mma_m16n8k16_s8_accum(acc, a[0], a[1], b[0]);
    seismic_metax_mma_m16n8k16_s8_accum(acc, a[2], a[3], b[1]);
}

// Single-column INT8 MMA for one-row GEMV blocks. The one-row B fragment is
// replicated across all output columns, so every lane already holds the
// activation bytes matching its own A fragment's K slice. Integer addition is
// exact, letting us split K across the four lanes of a row group and reduce
// once; only column 0 products (row g and g + 8) are formed.
__device__ __forceinline__ void seismic_mma_m16n8k32_s8_one(int (&acc)[4], const unsigned (&a)[4],
                                                           const unsigned (&b)[2]) {
    int p0 = 0;
    int p2 = 0;
    p0 = seismic_dp4a_s8(a[0], b[0], p0);
    p0 = seismic_dp4a_s8(a[2], b[1], p0);
    p2 = seismic_dp4a_s8(a[1], b[0], p2);
    p2 = seismic_dp4a_s8(a[3], b[1], p2);
    p0 += (int)seismic_shfl_xor_u32((unsigned)p0, 1u);
    p0 += (int)seismic_shfl_xor_u32((unsigned)p0, 2u);
    p2 += (int)seismic_shfl_xor_u32((unsigned)p2, 1u);
    p2 += (int)seismic_shfl_xor_u32((unsigned)p2, 2u);
    acc[0] += p0;
    acc[2] += p2;
}
__device__ __forceinline__ void seismic_mma_m16n8k16_s8(int (&acc)[4], unsigned a0, unsigned a1,
                                                        unsigned b) {
    seismic_metax_mma_m16n8k16_s8_accum(acc, a0, a1, b);
}

// Whole-warp predicates for the 32-lane halves of a 64-lane wave.
__device__ __forceinline__ unsigned seismic_metax_ballot(unsigned int mask, int predicate) {
    const unsigned long long widened =
        (unsigned long long)mask | ((unsigned long long)mask << 32);
    const unsigned long long full = __ballot_sync(widened, predicate);
    return (unsigned)(full >> seismic_metax_half_shift());
}
__device__ __forceinline__ unsigned seismic_metax_activemask() {
    return (unsigned)(__builtin_mxc_read_xmsk() >> seismic_metax_half_shift());
}
#undef __ballot_sync
#define __ballot_sync(mask, predicate) seismic_metax_ballot((unsigned int)(mask), (predicate))
#define __activemask() seismic_metax_activemask()
// `__match_any_sync` already carries a 32-lane half-warp overload for
// unsigned masks, and `__shfl_*_sync`/`__reduce_*_sync` do too.

#else

// ---------------------------------------------------------------------------
// Seismic CUDA device library. Every native CUDA source receives this prelude
// ahead of its generated ABI macros; sources compile under NVRTC with no
// vendor headers. Warp-collective helpers require all 32 lanes of the warp to
// execute them convergently. Global pointers are generic pointers into global
// memory; shared pointers are generic pointers into shared memory.
// ---------------------------------------------------------------------------

// Conversions (same rounding as the compiler's PTX emitter).
__device__ __forceinline__ float seismic_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}
__device__ __forceinline__ unsigned short seismic_f32_to_bf16(float value) {
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}
__device__ __forceinline__ float seismic_f16_to_f32(unsigned short value) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
}
__device__ __forceinline__ unsigned short seismic_f32_to_f16(float value) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

// Packed pairs: `lo` occupies bits 0..15 (the lower address in memory), `hi`
// bits 16..31. Packing rounds to nearest even.
__device__ __forceinline__ unsigned seismic_pack_bf16x2(float lo, float hi) {
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}
__device__ __forceinline__ unsigned seismic_pack_f16x2(float lo, float hi) {
    unsigned result;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}
__device__ __forceinline__ float2 seismic_unpack_bf16x2(unsigned pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
__device__ __forceinline__ float2 seismic_unpack_f16x2(unsigned pair) {
    float lo, hi;
    asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.f32.f16 %0, l;\n\tcvt.f32.f16 %1, h;\n\t}"
        : "=f"(lo), "=f"(hi)
        : "r"(pair));
    return make_float2(lo, hi);
}

// Explicitly rounded arithmetic. Formation runs with `--fmad=false`, so a
// fused multiply-add happens only where a kernel writes `seismic_fma_rn`.
__device__ __forceinline__ float seismic_fma_rn(float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}
__device__ __forceinline__ float seismic_mul_rn(float a, float b) {
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}
__device__ __forceinline__ float seismic_add_rn(float a, float b) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// Hardware approximations (MUFU). Not correctly rounded: admitted only where
// an entry's precision gate allows them. Subnormals are preserved.
__device__ __forceinline__ float seismic_ex2_approx(float x) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_lg2_approx(float x) {
    float result;
    asm("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_rcp_approx(float x) {
    float result;
    asm("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_rsqrt_approx(float x) {
    float result;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_tanh_approx(float x) {
    float result;
    asm("tanh.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

// Address spaces.
__device__ __forceinline__ unsigned seismic_shared_address(const void* shared) {
    unsigned long long address;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(shared));
    return (unsigned)address;
}

// Non-coherent (read-only path) global loads. The memory must not be written
// while the kernel runs. `_na` does not allocate in L1 (streamed data).
__device__ __forceinline__ unsigned seismic_ld_nc_u32(const void* global) {
    unsigned value;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(global));
    return value;
}
__device__ __forceinline__ uint2 seismic_ld_nc_v2(const void* global) {
    uint2 value;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(global));
    return value;
}
__device__ __forceinline__ uint4 seismic_ld_nc_v4(const void* global) {
    uint4 value;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(global));
    return value;
}
__device__ __forceinline__ unsigned seismic_ld_nc_na_u32(const void* global) {
    unsigned value;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(global));
    return value;
}
__device__ __forceinline__ uint2 seismic_ld_nc_na_v2(const void* global) {
    uint2 value;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(global));
    return value;
}
__device__ __forceinline__ uint4 seismic_ld_nc_na_v4(const void* global) {
    uint4 value;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(global));
    return value;
}

// Prefetch the line holding `global` into L2.
__device__ __forceinline__ void seismic_prefetch_l2(const void* global) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(global));
}

// Programmatic dependent launch (sm_90 and later). In a replayed submission,
// a launch of a module that declares SEISMIC_PROGRAMMATIC_DEPENDENCY may start
// while the launch before it is still running. Before `seismic_dependency_wait`
// returns it may read only weights (which no launch of a submission writes)
// and what launches before its predecessor wrote, and may write nothing; the
// call returns once its predecessor has completed with its writes visible.
// A declaring module calls it unconditionally in every block of every one of
// its kernels, typically after issuing its first weight loads, which then
// overlap the predecessor's tail. Without a programmatic predecessor (another
// module, a launch-by-launch submission, an older device) it returns at once.
//
// `seismic_dependents_launch` lets the next launch start once every block of
// this launch has called it (or exited). A kernel calls it only after its own
// wait, so at most two launches run at once and a launch's predecessor's
// predecessor has always completed when it starts.
__device__ __forceinline__ void seismic_dependency_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void seismic_dependents_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// Both, for a kernel with nothing to issue before its wait.
__device__ __forceinline__ void seismic_dependency_start() {
    seismic_dependency_wait();
    seismic_dependents_launch();
}
// The module-level declaration the loader reads (`cuModuleGetGlobal`).
#if __CUDA_ARCH__ >= 900
#define SEISMIC_PROGRAMMATIC_DEPENDENCY extern "C" __device__ unsigned seismic_programmatic_dependency = 1u;
#else
#define SEISMIC_PROGRAMMATIC_DEPENDENCY
#endif

// Asynchronous 16-byte global-to-shared copies (L2 only, bypassing L1). Both
// addresses are 16-byte aligned. `_zfill` copies `source_bytes` (0..16) bytes
// and writes zeros for the rest; `global` must still be a valid address.
// A copy is complete for the issuing thread after the wait that retires its
// group; other threads observe it only after a following barrier.
__device__ __forceinline__ void seismic_cp_async_16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 ::"r"(seismic_shared_address(shared)), "l"(global)
                 : "memory");
}
__device__ __forceinline__ void seismic_cp_async_16_zfill(void* shared, const void* global,
                                                          unsigned source_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(seismic_shared_address(shared)), "l"(global), "r"(source_bytes)
                 : "memory");
}
__device__ __forceinline__ void seismic_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
// Wait until at most `PENDING` committed groups are still in flight.
template <int PENDING>
__device__ __forceinline__ void seismic_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
}
__device__ __forceinline__ void seismic_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// Warp shuffles over the full warp. Out-of-range `up`/`down` sources return
// the caller's own value.
__device__ __forceinline__ unsigned seismic_shfl_xor_u32(unsigned value, unsigned lane_mask) {
    unsigned result;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(lane_mask));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_idx_u32(unsigned value, unsigned source_lane) {
    unsigned result;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(source_lane));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_down_u32(unsigned value, unsigned delta) {
    unsigned result;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(delta));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_up_u32(unsigned value, unsigned delta) {
    unsigned result;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(delta));
    return result;
}
__device__ __forceinline__ float seismic_shfl_xor_f32(float value, unsigned lane_mask) {
    return __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(value), lane_mask));
}
__device__ __forceinline__ float seismic_shfl_idx_f32(float value, unsigned source_lane) {
    return __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(value), source_lane));
}
__device__ __forceinline__ float seismic_shfl_down_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_down_u32(__float_as_uint(value), delta));
}
__device__ __forceinline__ float seismic_shfl_up_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_up_u32(__float_as_uint(value), delta));
}

// Butterfly reductions: every lane receives the result, combined in the fixed
// order xor 16, 8, 4, 2, 1 (bitwise identical on every lane and every run).
__device__ __forceinline__ float seismic_warp_sum_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = seismic_add_rn(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}
__device__ __forceinline__ float seismic_warp_max_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = fmaxf(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}

// Integer warp reductions in one instruction; every lane receives the result.
__device__ __forceinline__ unsigned seismic_redux_add_u32(unsigned value) {
    unsigned result;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}
__device__ __forceinline__ unsigned seismic_redux_min_u32(unsigned value) {
    unsigned result;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}
__device__ __forceinline__ unsigned seismic_redux_max_u32(unsigned value) {
    unsigned result;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}
__device__ __forceinline__ int seismic_redux_add_s32(int value) {
    int result;
    asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}
__device__ __forceinline__ int seismic_redux_min_s32(int value) {
    int result;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}
__device__ __forceinline__ int seismic_redux_max_s32(int value) {
    int result;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
}

// Four-way byte dot products accumulated into `acc`: bytes of `a` and `b` in
// little-endian order, signed (s8) or unsigned (u8).
__device__ __forceinline__ int seismic_dp4a_s8(int a, int b, int acc) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
}
__device__ __forceinline__ int seismic_dp4a_u8s8(unsigned a, int b, int acc) {
    int result;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
}

// ldmatrix: 8x8 matrices of 16-bit elements from shared memory. Lane
// 8*i + r supplies the 16-byte-aligned address of row r of matrix i (lanes
// 0..7 for x1, 0..15 for x2, all for x4). Register i of lane l receives, from
// matrix i, row l/4, columns 2*(l%4) and 2*(l%4)+1 (low half first); with
// `_trans`, column l/4, rows 2*(l%4) and 2*(l%4)+1.
__device__ __forceinline__ void seismic_ldmatrix_x1(unsigned (&fragment)[1], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                 : "=r"(fragment[0])
                 : "r"(seismic_shared_address(shared)));
}
__device__ __forceinline__ void seismic_ldmatrix_x2(unsigned (&fragment)[2], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1])
                 : "r"(seismic_shared_address(shared)));
}
__device__ __forceinline__ void seismic_ldmatrix_x4(unsigned (&fragment)[4], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(seismic_shared_address(shared)));
}
__device__ __forceinline__ void seismic_ldmatrix_x1_trans(unsigned (&fragment)[1],
                                                          const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];"
                 : "=r"(fragment[0])
                 : "r"(seismic_shared_address(shared)));
}
__device__ __forceinline__ void seismic_ldmatrix_x2_trans(unsigned (&fragment)[2],
                                                          const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1])
                 : "r"(seismic_shared_address(shared)));
}
__device__ __forceinline__ void seismic_ldmatrix_x4_trans(unsigned (&fragment)[4],
                                                          const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(seismic_shared_address(shared)));
}

// Warp-level tensor-core MMA, acc += A * B, with lane l = 4g + t (g = l/4,
// t = l%4). Accumulator (16x8 f32 or s32): acc[0], acc[1] = row g, columns
// 2t, 2t+1; acc[2], acc[3] = row g+8, same columns.
//
// m16n8k16, 16-bit elements (f16 or bf16), each register a packed pair with
// the lower k in the low half:
//   A (16x16, row-major): a[0] = row g, k 2t..2t+1; a[1] = row g+8, k 2t..2t+1;
//                         a[2] = row g, k 2t+8..2t+9; a[3] = row g+8, k 2t+8..2t+9.
//   B (16x8, k by n):     b[0] = column g, k 2t..2t+1; b[1] = column g, k 2t+8..2t+9.
//
// m16n8k32, signed 8-bit elements, four per register with the lowest k in the
// lowest byte:
//   A (16x32): a[0] = row g, k 4t..4t+3; a[1] = row g+8, k 4t..4t+3;
//              a[2] = row g, k 4t+16..4t+19; a[3] = row g+8, k 4t+16..4t+19.
//   B (32x8):  b[0] = column g, k 4t..4t+3; b[1] = column g, k 4t+16..4t+19.
__device__ __forceinline__ void seismic_mma_m16n8k16_f16(float (&acc)[4], const unsigned (&a)[4],
                                                         const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#if __CUDA_ARCH__ >= 800
// m16n8k16 F16 MMA with F16 accumulator: acc[0] = packed f16x2 {row g, cols 2t..2t+1},
// acc[1] = packed f16x2 {row g+8, cols 2t..2t+1}.
__device__ __forceinline__ void seismic_mma_m16n8k16_f16_acc16(unsigned (&acc)[2],
                                                               const unsigned (&a)[4],
                                                               const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, "
        "{%6, %7}, {%0, %1};"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif
__device__ __forceinline__ void seismic_mma_m16n8k16_bf16(float (&acc)[4], const unsigned (&a)[4],
                                                          const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void seismic_mma_m16n8k32_s8(int (&acc)[4], const unsigned (&a)[4],
                                                        const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// m16n8k16, signed 8-bit elements: one k16 half of the m16n8k32 operands
// above, a = {a[0], a[1]} (or {a[2], a[3]}) and b = b[0] (or b[1]).
__device__ __forceinline__ void seismic_mma_m16n8k16_s8(int (&acc)[4], unsigned a0, unsigned a1, unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ unsigned seismic_fma_f16x2(unsigned a, unsigned b, unsigned c) {
    unsigned value;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(a), "r"(b), "r"(c));
    return value;
}
__device__ __forceinline__ unsigned seismic_fma_bf16x2(unsigned a, unsigned b, unsigned c) {
    unsigned value;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(a), "r"(b), "r"(c));
    return value;
}
__device__ __forceinline__ unsigned seismic_mul_f16x2(unsigned a, unsigned b) {
    unsigned value;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(value) : "r"(a), "r"(b));
    return value;
}
__device__ __forceinline__ unsigned seismic_sub_f16x2(unsigned a, unsigned b) {
    unsigned value;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(value) : "r"(a), "r"(b));
    return value;
}

#endif
