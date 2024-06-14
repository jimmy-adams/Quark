//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#include <ATen/ATen.h>
#include <torch/extension.h>

torch::Tensor fake_quantize_per_tensor_affine(const torch::Tensor& input, const torch::Tensor& scale, const torch::Tensor& zero_point, int64_t quant_min, int64_t quant_max, int64_t round_mode);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fake_quantize_per_tensor_affine", &fake_quantize_per_tensor_affine, "fake_quantize_per_tensor_affine function",
        py::arg("inputs"),
        py::arg("scale"),
        py::arg("zero_point"),
        py::arg("quant_min"),
        py::arg("quant_max"),
        py::arg("round_mode")
  );
}
