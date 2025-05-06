#include <cuda_runtime.h>
#include <cuda_fp16.h>
// #include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <ATen/cuda/CUDAContext.h>

#include <math.h>

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <ATen/ATen.h>

#ifndef func_defined_qdq
#define func_defined_qdq

template<typename float_type, uint32_t half_exp_bits, uint32_t half_mantissa_bits, uint32_t half_exp_bias>
__device__ float_type fp16_to_fp4_simulate(float_type* val);

template<typename float_type, uint32_t half_exp_bits, uint32_t half_mantissa_bits, uint32_t half_exp_bias, uint16_t val_to_add, uint16_t sign_exponent_mask>
__global__ void qdq_mxfp4_kernel(float_type* inp, float_type* out);

// in place
void qdq_mxfp4_(torch::Tensor a, int group_size);

// out of place
torch::Tensor qdq_mxfp4(torch::Tensor a, int group_size);

#endif
