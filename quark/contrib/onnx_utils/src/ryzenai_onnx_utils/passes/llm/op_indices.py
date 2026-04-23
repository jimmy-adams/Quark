# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Per-operator dtype boundary indices.

Defines which inputs/outputs of each op type need dtype normalization,
exported under two named views for the two consumers:

* ``INPUT_INDICES_TRANSFORMATION`` / ``OUTPUT_INDICES_TRANSFORMATION``
  — used by ``add_fp16_casts`` to normalize FP16 graph boundaries.

* ``INPUT_INDICES_BF16_CASTS`` / ``OUTPUT_INDICES_BF16_CASTS``
  — used by ``make_bf16_cast_wrapped_node`` to wrap eager-pass replacement nodes
  with FP16↔BF16 casts.  For most ops these are identical to the
  transformation indices.  ``QMoE`` is an exception: the router input
  (index 1) needs FP16 normalization but does NOT need a BF16 wrapper
  because the eager pass handles it conditionally at runtime.
"""

from copy import deepcopy

_INPUT_INDICES = {
    "Add": [0, 1],
    "Div": [0, 1],
    "GroupQueryAttention": [0, 1, 2],
    "MatMul": [0],
    "MatMulNBits": [0],
    "Mul": [0, 1],
    "Pow": [0, 1],
    "QMoE": [0, 1],
    "QMoEBf": [0, 1],
    "RotaryEmbedding": [0],
    "Sigmoid": [0],
    "SimplifiedLayerNormalization": [0],
    "SkipSimplifiedLayerNormalization": [0, 1],
    "Sqrt": [0],
    "Sum": [0, 1],  # sum technically has variadic inputs
    "Tanh": [0],
}

_OUTPUT_INDICES = {
    "Add": [0],
    "Div": [0],
    "GroupQueryAttention": [0],
    "MatMul": [0],
    "MatMulNBits": [0],
    "Mul": [0],
    "Pow": [0],
    "QMoE": [0],
    "QMoEBf": [0],
    "RotaryEmbedding": [0],
    "Sigmoid": [0],
    "SimplifiedLayerNormalization": [0],
    "SkipSimplifiedLayerNormalization": [0, 3],
    "Sqrt": [0],
    "Sum": [0],
    "Tanh": [0],
}

INPUT_INDICES_ABSORB_CASTS = deepcopy(_INPUT_INDICES)
OUTPUT_INDICES_ABSORB_CASTS = deepcopy(_OUTPUT_INDICES)

# we generally shouldn't absorb transposes into adjacent ops as they are
# potentially significant. However, RoPE can have "pointless" transposes we can
# absorb (and drop).
_absorb_transposes = ["RotaryEmbedding"]
INPUT_INDICES_ABSORB_TRANSPOSES = {k: _INPUT_INDICES[k] for k in _absorb_transposes}
OUTPUT_INDICES_ABSORB_TRANSPOSES = {k: _OUTPUT_INDICES[k] for k in _absorb_transposes}

INPUT_INDICES_ABSORB_RESHAPES = deepcopy(_INPUT_INDICES)
OUTPUT_INDICES_ABSORB_RESHAPES = deepcopy(_OUTPUT_INDICES)

INPUT_INDICES_BF16_CASTS = deepcopy(_INPUT_INDICES)
OUTPUT_INDICES_BF16_CASTS = deepcopy(_OUTPUT_INDICES)
# only wrap activation (index 0) with BF16; router (index 1) will add it as needed
INPUT_INDICES_BF16_CASTS["QMoE"] = [0]
