#ifdef USE_CUDA

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

// Required for ::cuda::std::is_same_v, used only for Nvidia GPUs.
// `cuda/std/type_traits` is not properly transpiled on AMD platforms (fatal
// error: 'cuda/std/type_traits' file not found), and likely requires
// https://github.com/ROCm/libhipcxx that is not shipped as part of ROCm.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_HCC__)
#include <cuda/std/type_traits>
#endif

#define TORCH_CHECK_SHAPES(__x, __dim_x, __y, __dim_y, __scale_y) \
  TORCH_CHECK(                                                    \
    (__x).size(__dim_x) == (__y).size(__dim_y) * __scale_y,       \
    #__x " and " #__y " have incompatible shapes"                 \
  )
#define TORCH_CHECK_DTYPE(__x, __dtype)              \
  TORCH_CHECK(                                       \
    (__x).dtype() == torch::__dtype,                 \
    #__x " is incorrect datatype, must be " #__dtype \
  )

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

#define FLOAT16_VAL_TO_ADD \
  (1 << (FLOAT16_MANTISSA_BITS - FLOAT4_MANTISSA_BITS - 1))
#define FLOAT16_SIGN_EXPONENT_MASK \
  (((1 << (FLOAT16_EXP_BITS + 1)) - 1) << FLOAT16_MANTISSA_BITS)

#define BFLOAT16_VAL_TO_ADD \
  (1 << (BFLOAT16_MANTISSA_BITS - FLOAT4_MANTISSA_BITS - 1))
#define BFLOAT16_SIGN_EXPONENT_MASK \
  (((1 << (BFLOAT16_EXP_BITS + 1)) - 1) << BFLOAT16_MANTISSA_BITS)

#ifndef func_defined_common
#define func_defined_common

// ---------------------------------------------------------------------------
// FP4 (e2m1) bit layout: [sign : 1 | exp : 2 | mantissa : 1]. See the
// `FLOAT4_*` macros above for the per-field widths/biases.
// ---------------------------------------------------------------------------
constexpr uint32_t FP4_NUM_BITS =
  1 + FLOAT4_EXP_BITS + FLOAT4_MANTISSA_BITS;  // 4
constexpr uint32_t FP4_SIGN_BIT_POS =
  FLOAT4_EXP_BITS + FLOAT4_MANTISSA_BITS;  // 3
constexpr uint8_t FP4_EXP_MASK =
  static_cast<uint8_t>((1u << FLOAT4_EXP_BITS) - 1u);  // 0b11
constexpr uint8_t FP4_MANTISSA_MASK =
  static_cast<uint8_t>((1u << FLOAT4_MANTISSA_BITS) - 1u);  // 0b1
constexpr uint8_t FP4_VAL_MASK =
  static_cast<uint8_t>((1u << FP4_NUM_BITS) - 1u);          // 0xF
constexpr uint32_t FP4_PER_BYTE = CHAR_BIT / FP4_NUM_BITS;  // 2

// FP4 e2m1 unbiased exponent range: smallest non-zero subnormal magnitude is
// 0.5 = 2**-1, largest finite magnitude is 6.0 (mantissa=1, exp=3) which has
// unbiased exponent 2.
constexpr int32_t FP4_MAX_NORMAL_EXP_UNBIASED =
  static_cast<int32_t>((1u << FLOAT4_EXP_BITS) - 1u) -
  static_cast<int32_t>(FLOAT4_EXP_BIAS);  // 2
constexpr int32_t FP4_MIN_NONZERO_EXP_UNBIASED =
  1 - static_cast<int32_t>(FLOAT4_EXP_BIAS) -
  static_cast<int32_t>(FLOAT4_MANTISSA_BITS);  // -1

// fp16 and bf16 are 16-bit types whose sign bit lives in the MSB. Both
// `FLOAT16_EXP_BITS + FLOAT16_MANTISSA_BITS` and the bf16 equivalent are 15.
constexpr uint32_t HALF_SIGN_BIT_POS = 15;

// MX block / scale group layout. See OCP MX spec.
constexpr uint32_t MXFP4_GROUP_SIZE = 32;

// CUDA / HIP warp width. All currently supported architectures use 32-lane
// warps for the warp-level shuffles used in this file.
constexpr uint32_t WARP_SIZE = 32;

template <typename T>
__device__ int bf16_or_half2int_rn(const T h);

template <typename T>
__device__ T float_to_bf16_or_half(const float x);

template <typename T>
__device__ float bf16_or_half_to_float(const T x);

template <typename T>
__device__ T shfl_xor_bf16_or_half(T x, int laneMask);

template <typename float_type, typename scale_type>
__device__ float_type e8m0_to_half(scale_type scale);

// Definitions

template <>
inline __device__ int bf16_or_half2int_rn(const __half h) {
  return __half2int_rn(h);
}

template <>
inline __device__ int bf16_or_half2int_rn(const __nv_bfloat16 h) {
  // __bfloat162int_rn is not implemented in ROCm hip/amd_detail/amd_hip_bf16.h.
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __float2int_rn(__bfloat162float(h));
#else
  printf(
    "ERROR in bf16_or_half2int_rn: compute capability does not support "
    "bfloat16.\n"
  );
  assert(1);
#endif
}

template <>
inline __device__ __half float_to_bf16_or_half(const float x) {
  return __float2half(x);
}

template <>
inline __device__ __nv_bfloat16 float_to_bf16_or_half(const float x) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __float2bfloat16(x);
#else
  printf(
    "ERROR in float_to_bf16_or_half: compute capability does not support "
    "bfloat16.\n"
  );
  assert(1);
#endif
}

template <>
inline __device__ float bf16_or_half_to_float(const __half x) {
  return __half2float(x);
}

template <>
inline __device__ float bf16_or_half_to_float(const __nv_bfloat16 x) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __bfloat162float(x);
#else
  printf(
    "ERROR in bf16_or_half_to_float: compute capability does not support "
    "bfloat16.\n"
  );
  assert(1);
#endif
}

template <>
inline __device__ __half shfl_xor_bf16_or_half(__half x, int laneMask) {
#if defined USE_ROCM
  // `__shfl_xor_sync` does not exist for float16 in rocm 6.3.
  return __shfl_xor(x, laneMask);
#else
  return __shfl_xor_sync(0xffffffff, x, laneMask);
#endif
}

template <>
inline __device__ __nv_bfloat16
shfl_xor_bf16_or_half(__nv_bfloat16 x, int laneMask) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)

#if defined USE_ROCM
  // `__shfl_xor_sync` does not exist for float16 in rocm 6.3.
  return __ushort_as_bfloat16(__shfl_xor(__bfloat16_as_ushort(x), laneMask));
#else
  return __ushort_as_bfloat16(
    __shfl_xor_sync(0xffffffff, __bfloat16_as_ushort(x), laneMask)
  );
#endif

#else
  printf(
    "ERROR in shfl_xor_bf16_or_half: compute capability does not support "
    "bfloat16.\n"
  );
  assert(1);
#endif
}

template <>
inline __device__ __half e8m0_to_half(__half scale) {
  return scale;
}

template <>
inline __device__ __nv_bfloat16 e8m0_to_half(__nv_bfloat16 scale) {
  return scale;
}

template <>
inline __device__ __half e8m0_to_half(uint8_t scale) {
  int16_t scale_exp = (int16_t)scale - 127;

  int16_t scale_biased = scale_exp + FLOAT16_EXP_BIAS;

  // Exactly representable scales in fp16: 2**(-15 - 10 + 1), ..., 2**15.
  // Round to 0 and 2**15.

  // Handle scales larger than 2**15.
  uint16_t scale_bits = (scale_exp > FLOAT16_EXP_BIAS) * 0x7800;

  // Scales within [2**0, ..., 2**15].
  scale_bits =
    scale_bits + (scale_biased << FLOAT16_MANTISSA_BITS) *
                   (scale_biased > 0 && scale_exp <= FLOAT16_EXP_BIAS);

  // Scales within [2**(-127), ..., 2**(-1)], with rounding to 0.
  scale_bits = scale_bits + (scale_biased <= 0 &&
                             scale_biased >= 1 - FLOAT16_MANTISSA_BITS) *
                              (1 << (FLOAT16_MANTISSA_BITS + scale_biased - 1));

  __half scale_half = *(__half*)(&scale_bits);

  return scale_half;
}

template <>
inline __device__ __nv_bfloat16 e8m0_to_half(uint8_t scale) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  int16_t scale_exp = (int16_t)scale - 127;

  __nv_bfloat16 scale_half = __float2bfloat16(powf(2.0, (float)scale_exp));

  scale_exp = scale_exp + BFLOAT16_EXP_BIAS;

  // Exactly representable scales in bf16: 2**(-127 - 7 + 1), ..., 2**127. All
  // good!
  uint16_t scale_bits = (scale_exp << BFLOAT16_MANTISSA_BITS) * (scale_exp > 0);
  scale_bits = scale_bits + (scale_exp <= 0) *
                              (1 << (BFLOAT16_MANTISSA_BITS + scale_exp - 1));

  return scale_half;
#else
  printf(
    "ERROR in e8m0_to_half: compute capability does not support bfloat16.\n"
  );
  assert(1);
#endif
}

// CUDA compute capabilities <sm_80 (e.g. V100, etc.) do not support bfloat16
// math. As `__CUDA_ARCH__` is only defined in device code, we handle the checks
// here.
template <typename float_type>
__device__ float_type hmul_impl(float_type a, float_type b) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __hmul(a, b);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return __hmul(a, b);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

template <typename float_type>
__device__ float_type hdiv_impl(float_type a, float_type b) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __hdiv(a, b);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return __hdiv(a, b);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

template <typename float_type>
__device__ float_type hmax_impl(float_type a, float_type b) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __hmax(a, b);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return __hmax(a, b);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

template <typename float_type>
__device__ float_type habs_impl(float_type a) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return __habs(a);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return __habs(a);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

template <typename float_type>
__device__ float_type hlog2_impl(float_type a) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return hlog2(a);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return hlog2(a);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

template <typename float_type>
__device__ float_type hfloor_impl(float_type a) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
  defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  return hfloor(a);
#else
  if constexpr (::cuda::std::is_same_v<float_type, __half>) {
    return hfloor(a);
  } else {
    printf("ERROR: compute capability does not support bfloat16.\n");
    assert(1);
  }
#endif
}

#endif
#endif
