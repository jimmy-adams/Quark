#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <ATen/cuda/CUDAContext.h>

#include <math.h>

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <ATen/ATen.h>

#define TORCH_CHECK_SHAPES(__x, __dim_x, __y, __dim_y, __scale_y) TORCH_CHECK((__x).size(__dim_x) == (__y).size(__dim_y) * __scale_y, #__x " and " #__y " have incompatible shapes")
#define TORCH_CHECK_DTYPE(__x, __dtype) TORCH_CHECK((__x).dtype() == torch::__dtype, #__x " is incorrect datatype, must be " #__dtype)

#define FLOAT16_MANTISSA_BITS 10
#define FLOAT16_EXP_BITS 5
#define FLOAT16_EXP_BIAS 15

#define FLOAT4_MANTISSA_BITS 1
#define FLOAT4_EXP_BITS 2
#define FLOAT4_EXP_BIAS 1

#define FLOAT8_E8M0_MAX_EXP 127

#define BFLOAT16_MANTISSA_BITS 7
#define BFLOAT16_EXP_BITS 8
#define BFLOAT16_EXP_BIAS 127

#define FLOAT16_VAL_TO_ADD (1 << (FLOAT16_MANTISSA_BITS - FLOAT4_MANTISSA_BITS - 1))
#define FLOAT16_SIGN_EXPONENT_MASK (((1 << (FLOAT16_EXP_BITS + 1)) - 1) << FLOAT16_MANTISSA_BITS)

#define BFLOAT16_VAL_TO_ADD (1 << (BFLOAT16_MANTISSA_BITS - FLOAT4_MANTISSA_BITS - 1))
#define BFLOAT16_SIGN_EXPONENT_MASK (((1 << (BFLOAT16_EXP_BITS + 1)) - 1) << BFLOAT16_MANTISSA_BITS)

#ifndef func_defined_common
#define func_defined_common

template <typename T>
__device__ int bf16_or_half2int_rn(const T h);

template <typename T>
__device__ T float_to_bf16_or_half(const float x);

template <typename T>
__device__ float bf16_or_half_to_float(const T x);

template <typename T>
__device__ T shfl_xor_bf16_or_half(T x, int laneMask);

template <>
__device__ int bf16_or_half2int_rn(const __half h) {
    return __half2int_rn(h);
}

template<typename float_type, typename scale_type>
__device__ float_type e8m0_to_half(scale_type scale);

template <>
__device__ int bf16_or_half2int_rn(const __nv_bfloat16 h) {
    // __bfloat162int_rn is not implemented in ROCm hip/amd_detail/amd_hip_bf16.h.
    return __float2int_rn(__bfloat162float(h));
}

template <>
__device__ __half float_to_bf16_or_half(const float x) {
    return __float2half(x);
}

template <>
__device__ __nv_bfloat16 float_to_bf16_or_half(const float x) {
    return __float2bfloat16(x);
}

template <>
__device__ float bf16_or_half_to_float(const __half x) {
    return __half2float(x);
}

template <>
__device__ float bf16_or_half_to_float(const __nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __half shfl_xor_bf16_or_half(__half x, int laneMask) {
    return __shfl_xor(x, laneMask);
}

template <>
__device__ __nv_bfloat16 shfl_xor_bf16_or_half(__nv_bfloat16 x, int laneMask) {
    return __ushort_as_bfloat16(__shfl_xor(__bfloat16_as_ushort(x), laneMask));
}

template <>
__device__ __half e8m0_to_half(__half scale) {
    return scale;
}

template <>
__device__ __nv_bfloat16 e8m0_to_half(__nv_bfloat16 scale) {
    return scale;
}

template <>
__device__ __half e8m0_to_half(uint8_t scale) {
    int16_t scale_exp = (int16_t)scale - 127;

    __half scale_half = __float2half(powf(2.0, (float)scale_exp));

    return scale_half;
}

template <>
__device__ __nv_bfloat16 e8m0_to_half(uint8_t scale) {
    int16_t scale_exp = (int16_t)scale - 127;

    __nv_bfloat16 scale_half = __float2bfloat16(powf(2.0, (float)scale_exp));

    return scale_half;
}

#endif
