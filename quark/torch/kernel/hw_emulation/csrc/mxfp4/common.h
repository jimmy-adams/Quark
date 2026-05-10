// Torch-facing helpers shared by the MXFP4 host wrappers.
//
// This header only exposes pieces that talk to libtorch: the include
// umbrella for `torch::Tensor` / `TORCH_CHECK` / `torch::Half` /
// `torch::BFloat16` and the `TORCH_CHECK_*` validation macros built on top.

#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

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
