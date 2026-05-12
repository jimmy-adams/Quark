//
// Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Minimal PyInit__C stub. Stable-ABI extensions register ops via
// STABLE_TORCH_LIBRARY static constructors and don't need Python module
// init, but Windows setuptools links with /EXPORT:PyInit__C and fails if
// the symbol is missing — so we provide one.
//

#include <Python.h>

static struct PyModuleDef _pyinit_module_def = {
  PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr
};

extern "C"
#ifdef _WIN32
  __declspec(dllexport)
#endif
  PyObject* PyInit__C(void) {
  return PyModule_Create(&_pyinit_module_def);
}
