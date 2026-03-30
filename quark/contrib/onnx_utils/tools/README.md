# onnx_utils tools

Standalone utilities for model preparation and diagnostics.

## Transaction Binary Filtering Scripts

These scripts filter `dyn_bins.zip` (the full set of pre-compiled NPU transaction
binaries shipped with DynamicDispatch) down to only the binaries a specific model
needs, producing a compact `txn_bins.zip` placed in the model's `cache/` directory.

They use DynamicDispatch's `llm_txn_query` Python API to query the exact transaction
keys each operator requires, eliminating hard-coded key-name conventions.

### Scripts

| Script | Purpose |
|---|---|
| `filter_model_bins.py` | **Unified entry point.** Auto-detects model type (eager vs fused prefill) by inspecting the ONNX graph, delegates to the appropriate filtering logic, and merges results into a single `txn_bins.zip`. |
| `filter_eager_bins.py` | Filters bins for **eager-mode prefill** ops (`GQO`, `SSMLP`, `MatMulNBitsBf`, etc.) by walking the ONNX graph and querying DD op `schemas` per node. |
| `filter_fusion_bins.py` | Filters bins for **fused ops** (`FLATMHA`, `FlatMLP`, `FlatRMSAdd`, `FLATMHATTFT`, etc.) using `*_meta.json` files from the model cache and DD schema introspection. Includes shape-aware post-filtering to narrow bins to only the model's declared dynamic shapes. |

### Usage

```bash
# Recommended: use filter_model_bins.py (handles both eager and fused automatically)
python tools/filter_model_bins.py \
    --model  D:\Phi-4-mini-reasoning_fusion\model.onnx \
    --bins   path/to/dyn_bins.zip

# Standalone eager-only filtering
python tools/filter_eager_bins.py \
    --model  D:\Phi-4-mini-reasoning_fusion\model.onnx \
    --bins   path/to/dyn_bins.zip

# Standalone fusion-only filtering
python tools/filter_fusion_bins.py \
    --model-dir  D:\Phi-4-mini-reasoning_fusion \
    --bins       path/to/dyn_bins.zip
```

Output defaults to `<model-dir>/cache/txn_bins.zip`. Use `--output` to override.

### Requirements

- `ryzenai_dynamic_dispatch` Python package (provides `dd.llm_txn_query` API)
- `onnx` Python package
- Access to `dyn_bins.zip` (from a DynamicDispatch build)
