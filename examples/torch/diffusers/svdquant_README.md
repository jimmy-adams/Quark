# testSVDQuant.py — Command-Line Reference

Test SVDQuant with multiple quantization modes for diffusion models.

**Supported models:** Stable Diffusion XL (SDXL), FLUX.1-dev, Stable Diffusion 3

**Supported quantization modes:** `w4a16`, `w4a4`, `mxfp4`, `nvfp4`

---

## Quick Start

```bash
#Recommended 10-20 min test: FLUX.1-dev with w4a4 and mxfp4
python testSVDQuant.py \
    --model_id black-forest-labs/FLUX.1-dev \
    --modes w4a4 mxfp4 \
    --smooth_alpha 0.5 \
    --n_calib_prompts 15 \
    --n_steps 20 \
    --n_gen_steps 50

# SDXL with default script settings (runs all three modes: w4a16, w4a4, mxfp4)
python testSVDQuant.py

# SDXL with GPTQ rounding and COCO2014 calibration
python testSVDQuant.py \
    --use_gptq \
    --use_coco2014 \
    --n_calib_prompts 10 \
    --modes w4a16
```

---

## Flags

### Model & Pipeline

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model_id` | `str` | `stabilityai/stable-diffusion-xl-base-1.0` | HuggingFace model ID. The model type (SDXL / FLUX / SD3) is auto-detected from this string. |
| `--module_name` | `str` | auto-detected | Which pipeline module to quantize. Choices: `unet`, `transformer`, `vae`. Auto-detected when omitted (`unet` for SDXL, `transformer` for FLUX/SD3). |
| `--device` | `str` | `cuda` | Torch device to use (e.g. `cuda`, `cuda:0`, `cpu`). |

### Quantization Modes

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--modes` | `str` (space-separated) | `w4a16 w4a4 mxfp4` | One or more quantization modes to test. Each mode gets its own run with a fresh pipeline load. Choices: `w4a16`, `w4a4`, `mxfp4`, `nvfp4` (any key in `QUANT_MODE_TO_SCHEME`). |

### SVDQuant Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--svd_rank` | `int` | `32` | Rank of the low-rank (SVD) decomposition. Higher values preserve more information but increase the correction branch size. |
| `--smooth_alpha` | `float` | `0.5` | Global alpha for activation smoothing. Only used as the initial/fallback value when `--search_alpha` is enabled. |
| `--search_alpha / --no-search_alpha` | flag | disabled | When enabled, searches per-layer for the smoothing alpha that minimises post-SVD MSE. Enable with `--search_alpha`; by default uses the fixed `--smooth_alpha` everywhere. |
| `--alpha_candidates` | `float` (space-separated) | `None` (linspace 0.05–0.95) | Custom candidate values for the per-layer alpha search. Ignored when `--no-search_alpha` is set. |
| `--alpha_search_max_samples` | `int` | `8` | Number of cached input activations per layer used during alpha search. More samples give a better estimate but use more memory. |

### GPTQ Rounding (optional)

By default, residual weights are rounded with RTN (round-to-nearest). Pass `--use_gptq` to switch to GPTQ.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--use_gptq` | flag | off | Enable GPTQ for rounding residual weights instead of RTN. |
| `--gptq_n_bits` | `int` | `4` | Target bit-width for GPTQ quantization. |
| `--gptq_symmetric` | `bool` | `True` | Use symmetric quantization in GPTQ. |
| `--gptq_group_size` | `int` | `-1` | Group size for GPTQ. `-1` means per-channel; a positive value (e.g. `128`) uses per-group quantization. |
| `--gptq_blocksize` | `int` | `128` | Number of columns processed per GPTQ block (Hessian inversion block size). |
| `--gptq_percdamp` | `float` | `0.01` | Hessian damping percentage. Larger values improve numerical stability at the cost of accuracy. |
| `--gptq_actorder` | flag | off | Reorder columns by activation importance before GPTQ (activation ordering). |

### Calibration

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--use_coco2014` | flag | off | Use COCO2014 captions as calibration prompts instead of the built-in prompt list. Requires the dataset to be downloaded (see `COCO2014_SETUP.md`). |
| `--coco2014_dir` | `str` | `<repo>/inference/text_to_image/coco2014` | Path to the `coco2014/` directory that contains `captions/captions_source.tsv`. Only relevant when `--use_coco2014` is set. Refer to https://quark.docs.amd.com/latest/pytorch/example_quark_torch_diffusers.html for instructions on how to download it|
| `--n_calib_prompts` | `int` | `3` | Number of calibration prompts. Fewer prompts means faster calibration. |
| `--n_steps` | `int` | `10` | Number of diffusion inference steps per calibration prompt. Fewer steps means faster calibration. |

### Image Generation & Output

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--n_gen_steps` | `int` | auto (`50` for FLUX, `30` otherwise) | Number of inference steps for the post-quantization test image. |
| `--test_prompt` | `str` | `"A serene mountain lake at sunset with snow-capped peaks reflecting in the water"` | Prompt used to generate the test image after quantization. |
| `--seed` | `int` | `42` | Random seed for reproducibility (applies to PyTorch and the image generator). |
| `--output_dir` | `str` | `./test_svdquant_results` | Base directory for results. Each mode creates a subdirectory (e.g. `./test_svdquant_results/w4a16/`). |

---

## Configuration Deep Dive

The script builds two config objects for each quantization mode: an `SVDQuantConfig` (controlling the SVD low-rank decomposition and smoothing) and a `QConfig` (controlling the actual weight/activation quantization).

### SVDQuantConfig

`SVDQuantConfig` drives the `SVDQuantProcessor` — the pre-quantization step that decomposes eligible `nn.Linear` layers into a low-rank correction branch + a smoothed residual.

```python
from quark.torch.quantization.config.config import SVDQuantConfig

# Example: FLUX.1-dev with fixed alpha (recommended)
svd_config = SVDQuantConfig(
    name="svdquant",
    svd_rank=32,                  # --svd_rank
    smooth_alpha=0.5,             # --smooth_alpha
    search_alpha=False,           # --no-search_alpha (use fixed smooth_alpha)
    alpha_candidates=None,        # --alpha_candidates (only used when search_alpha=True)
    alpha_search_max_samples=8,   # --alpha_search_max_samples
    exclude_patterns=[            # model-type-dependent; set by the script per model
        "*x_embedder*",
        "*context_embedder*",
        "*time_text_embed*",
        "*norm_out*",
        "*proj_out*",
        "*norm1.linear*",
        "*norm1_context.linear*",
    ],
    min_layer_size=256,           # layers smaller than this are skipped
    use_gptq=False,               # --use_gptq
    gptq_n_bits=4,                # --gptq_n_bits
    gptq_symmetric=True,          # --gptq_symmetric
    gptq_group_size=-1,           # --gptq_group_size
    gptq_blocksize=128,           # --gptq_blocksize
    gptq_percdamp=0.01,           # --gptq_percdamp
    gptq_actorder=False,          # --gptq_actorder
)
```

| Field | CLI Flag | Effect |
|-------|----------|--------|
| `svd_rank` | `--svd_rank` | Number of singular values kept in the low-rank correction branch. Higher = better accuracy, larger model. |
| `smooth_alpha` | `--smooth_alpha` | Controls the activation-vs-weight balance in smoothing: `s = act_max^α / weight_max^(1-α)`. |
| `search_alpha` | `--search_alpha` | When `True`, overrides `smooth_alpha` per layer by grid-searching the alpha that minimises post-SVD output MSE on cached calibration inputs. |
| `alpha_candidates` | `--alpha_candidates` | Explicit list of alpha values to try during search. Defaults to 19 uniformly-spaced values in [0.05, 0.95]. |
| `alpha_search_max_samples` | `--alpha_search_max_samples` | How many calibration inputs to cache per layer for the alpha search. More = slower but more robust. |
| `exclude_patterns` | — (set by script) | Glob patterns for layers to skip during SVD decomposition. The script selects these per model type (SDXL, FLUX, SD3); you can pass any patterns when using the config programmatically. See table below. |
| `min_layer_size` | — (set by script, 256) | Minimum `min(in_features, out_features)` for a layer to be eligible. |
| `use_gptq` | `--use_gptq` | When `True`, uses GPTQ (Hessian-based column-wise optimisation) to quantise residual weights instead of RTN. |
| `gptq_*` | `--gptq_*` | Fine-grained GPTQ knobs (bit-width, symmetry, group size, block size, damping, activation ordering). |

### QConfig (Quantization Config)

`QConfig` tells Quark's `ModelQuantizer` how to quantize weights and activations after SVDQuant has been applied.

```python
from quark.torch.quantization.config.config import QConfig, QLayerConfig

# build_quant_layer_config() returns a QLayerConfig for the mode:
quant_layer_config = build_quant_layer_config("w4a4")

# Example: FLUX.1-dev
quant_config = QConfig(
    global_quant_config=quant_layer_config,  # applied to all eligible layers
    layer_type_quant_config={},              # per-type overrides (Conv2d override only needed for SDXL)
    layer_quant_config={                     # per-name (glob) overrides
        "*norm1.linear*": QLayerConfig(weight=quant_layer_config.weight),      # weight-only
        "*norm1_context.linear*": QLayerConfig(weight=quant_layer_config.weight),
    },
    exclude=[                                # layers excluded from quantization
        "*x_embedder*",
        "*context_embedder*",
        "*time_text_embed*",
        "*norm_out*",
        "*proj_out*",
        "*correction*",                      # always exclude the SVD correction branch
    ],
)
```

| Field | Purpose |
|-------|---------|
| `global_quant_config` | A `QLayerConfig` applied to every layer by default. Defines the weight and (optionally) activation `QTensorConfig`. |
| `layer_type_quant_config` | Overrides `global_quant_config` for specific `nn.Module` subclasses. The script uses this to disable activation quantization on `nn.Conv2d` in SDXL's UNet. |
| `layer_quant_config` | Overrides by layer name (supports glob patterns). Used to force W4A16 on specific layers (e.g. FLUX norm layers) even when the global mode includes activation quantization. |
| `exclude` | List of glob patterns for layers to skip entirely during quantization. Always includes `*correction*` to protect the SVD low-rank branch. |

### Quantization Modes Explained

Each `--modes` value maps to a predefined `QLayerConfig` via `build_quant_layer_config()`:

| Mode | Scheme Name | Weights | Activations | Details |
|------|------------|---------|-------------|---------|
| `w4a16` | `int4_wo_64` | INT4, symmetric, group_size=64 | None (native dtype, not quantized) | Weight-only quantization. Fastest, simplest. |
| `w4a4` | `int4_wa_64` | INT4, symmetric, group_size=64 | INT4, dynamic, group_size=64 | Both weights and activations are INT4. Activation quantization is dynamic (computed at inference). |
| `mxfp4` | `mxfp4` | OCP MXFP4, static | OCP MXFP4, dynamic | OCP Microscaling FP4 format (block_size=32, E8M0 shared exponent). Both weights and activations. |
| `nvfp4` | `fp4_block16_scale_e4m3` | FP4, group_size=16, FP8 E4M3 scale | FP4, dynamic, group_size=16, FP8 E4M3 scale | Two-stage quantization: FP4 per-group with FP8 E4M3 per-tensor scale quantization. |

### Exclude Patterns by Model Type

The script selects patterns via three Python dictionaries (`SVDQUANT_EXCLUDE_PATTERNS`, `QUANT_EXCLUDE_PATTERNS`, `QUANT_W4A16_OVERRIDE_PATTERNS`) keyed by model type. If the detected model type is not found, it falls back to the SDXL patterns. These are the defaults the script uses:

**SVDQuant exclude patterns** (layers skipped during SVD decomposition):

| Model Type | Excluded Layer Patterns |
|------------|------------------------|
| SDXL | `*time_embedding*`, `*add_time_proj*`, `*conv_in*`, `*conv_out*`, `*time_proj*`, `*add_embedding*` |
| FLUX | `*x_embedder*`, `*context_embedder*`, `*time_text_embed*`, `*norm_out*`, `*proj_out*`, `*norm1.linear*`, `*norm1_context.linear*` |
| SD3 | `*time_text_embed*`, `*context_embedder*`, `*pos_embed*`, `*norm_out*`, `*proj_out*` |

**Quantization exclude patterns** (layers skipped during weight/activation quantization):

| Model Type | Excluded Layer Patterns |
|------------|------------------------|
| SDXL | `*time_embedding*`, `*time_emb_proj*`, `*conv_in*`, `*conv_out*`, `*conv_shortcut*`, `*add_embedding*`, `*attn2.to_k*`, `*attn2.to_v*`, `*correction*` |
| FLUX | `*x_embedder*`, `*context_embedder*`, `*time_text_embed*`, `*norm_out*`, `*proj_out*`, `*correction*` |
| SD3 | `*time_text_embed*`, `*context_embedder*`, `*pos_embed*`, `*norm_out*`, `*proj_out*`, `*correction*` |

> **Note:** `*correction*` must always be excluded from quantization — it protects the SVD low-rank correction branch (`ErrorCorrectedModule.correction`) that SVDQuant inserts. The script adds this automatically.

**W4A16 override patterns** (forced to weight-only even when the global mode quantizes activations):

| Model Type | Override Patterns |
|------------|-------------------|
| FLUX | `*norm1.linear*`, `*norm1_context.linear*` |

### Automatic Layer-Type Overrides

When the selected mode quantizes activations (i.e. `w4a4` or `mxfp4`) and the model is SDXL, `nn.Conv2d` layers are automatically switched to weight-only quantization (no activation quant). This is because INT4/MXFP4 activation quantization is not well-suited to convolutional layers in the UNet.

### Using SVDQuant on Other Models

Since the Quark library is model-agnostic, you can apply SVDQuant to any model. When writing your own script (or extending `testSVDQuant.py`), the only model-specific decisions are:

1. **Which layers to exclude from SVD** — typically small projection heads, embedding layers, and normalization layers that are sensitive to decomposition.
2. **Which layers to exclude from quantization** — similar set, plus `*correction*` (always required).
3. **Which layers to override to weight-only** — layers where activation quantization hurts quality (e.g. normalization projections).

To add a new model to `testSVDQuant.py`, add entries to the three pattern dictionaries and to `DEFAULT_MODULE_FOR_MODEL`. To use SVDQuant programmatically on an arbitrary model, pass your own patterns directly to `SVDQuantConfig(exclude_patterns=[...])` and `QConfig(exclude=[...])`.

### Programmatic Usage

If you want to use the configs directly in your own script instead of going through the CLI, here is the full flow for FLUX.1-dev. The key helper classes (`UnetInputCapture`, `CapturedDataset`, `WrappingModel`, `custom_collate_fn`) are defined in `testSVDQuant.py` and can be imported or copied.

```python
import torch
from torch.utils.data import DataLoader
from diffusers import FluxPipeline
from quark.torch import ModelQuantizer, save_params
from quark.torch.quantization.config.config import QConfig, QLayerConfig, SVDQuantConfig
from quark.torch.algorithm.svdquant.svdquant import (
    SVDQuantProcessor,
    build_quant_layer_config,
)

# Helper classes from testSVDQuant.py (see that file for full implementations)
from testSVDQuant import (
    UnetInputCapture,
    CapturedDataset,
    WrappingModel,
    custom_collate_fn,
    generate_image,
)

device = "cuda"

# 1. Load pipeline
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.bfloat16,
    device_map="balanced",
)
transformer = pipe.transformer

# 2. Collect calibration data by hooking into the transformer
capturer = UnetInputCapture()
capturer.register(transformer)

prompts = ["A serene lake reflecting mountains at sunset", ...]  # 15 prompts
for prompt in prompts:
    generate_image(pipe, prompt, model_type="flux", n_steps=20, seed=42, device=device)

capturer.remove()
calib_dataset = CapturedDataset(capturer.captured[:200], torch.device(device))

# 3. Wrap the transformer so it can consume captured calibration tuples
wrapped_model = WrappingModel(transformer)
dataloader = DataLoader(calib_dataset, batch_size=1, shuffle=False, collate_fn=custom_collate_fn)

# 4. Build SVDQuant config and apply
svd_config = SVDQuantConfig(
    svd_rank=32,
    smooth_alpha=0.5,
    search_alpha=False,
    exclude_patterns=["*x_embedder*", "*context_embedder*", "*time_text_embed*",
                      "*norm_out*", "*proj_out*", "*norm1.linear*",
                      "*norm1_context.linear*"],
)

processor = SVDQuantProcessor(
    model=wrapped_model,
    quant_algo_config=svd_config,
    calib_data=dataloader,
)
processor.apply()

# 5. Build quantization config and quantize
layer_cfg = build_quant_layer_config("w4a4")
quant_config = QConfig(
    global_quant_config=layer_cfg,
    layer_quant_config={
        "*norm1.linear*": QLayerConfig(weight=layer_cfg.weight),
        "*norm1_context.linear*": QLayerConfig(weight=layer_cfg.weight),
    },
    exclude=["*x_embedder*", "*context_embedder*", "*time_text_embed*",
             "*norm_out*", "*proj_out*", "*correction*"],
)

quantizer = ModelQuantizer(quant_config)
quantized_wrapped = quantizer.quantize_model(wrapped_model, dataloader)

# 6. Extract the quantized transformer and put it back into the pipeline
quantized_transformer = quantized_wrapped.inner_model
pipe.transformer = quantized_transformer

# 7. Freeze and save
frozen = ModelQuantizer.freeze(quantized_transformer)
save_params(frozen, model_type="transformer", export_dir="./output")
```

---
