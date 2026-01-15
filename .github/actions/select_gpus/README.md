# Select GPUs Action

A reusable GitHub Actions workflow step that selects GPU IDs for the `CUDA_VISIBLE_DEVICES` environment variable based on the required number of GPUs and the runner's configuration.

## Overview

This action intelligently selects GPU devices by:

- Detecting available GPUs (NVIDIA or ROCm)
- Determining the appropriate GPU IDs based on the runner name
- Calculating stride to distribute GPUs across multiple runners
- Returning a comma-separated list of GPU IDs suitable for `CUDA_VISIBLE_DEVICES`

## Usage

### Basic Usage

```yaml
- name: Select GPU(s) for CUDA_VISIBLE_DEVICES
  id: select_gpus
  uses: ./.github/actions/select_gpus
  with:
    required-gpus: 1
```

### With Explicit Stride

```yaml
- name: Select GPU(s) for CUDA_VISIBLE_DEVICES
  id: select_gpus
  uses: ./.github/actions/select_gpus
  with:
    required-gpus: 4
    stride: 2
```

### Using the Output

The selected GPU IDs are available via the `ids` output:

```yaml
- name: Run tests with selected GPUs
  env:
    CUDA_VISIBLE_DEVICES: ${{ steps.select_gpus.outputs.ids }}
  run: |
    # Your test commands here
    python -m pytest tests/
```

## Inputs

| Input | Required | Description | Default |
|-------|----------|-------------|---------|
| `required-gpus` | Yes | Number of GPUs required to run the test. Use `0` for CPU-only tests. | - |
| `stride` | No | Stride for GPU selection. If not provided, stride will be calculated automatically based on available GPUs divided by required GPUs. | `""` (auto-calculated) |

## Outputs

| Output | Description |
|--------|-------------|
| `ids` | Comma-separated list of GPU IDs (e.g., `"0,1,2,3"`). Empty string if no GPUs are required or available. |

## Examples

### Single GPU Selection

```yaml
- name: Select GPU for CUDA_VISIBLE_DEVICES
  id: select_gpus
  uses: ./.github/actions/select_gpus
  with:
    required-gpus: 1

- name: Run single GPU test
  env:
    CUDA_VISIBLE_DEVICES: ${{ steps.select_gpus.outputs.ids }}
  run: python test_single_gpu.py
```

### Multiple GPU Selection

```yaml
- name: Select 4 GPUs for CUDA_VISIBLE_DEVICES
  id: select_gpus
  uses: ./.github/actions/select_gpus
  with:
    required-gpus: 4

- name: Run multi-GPU test
  env:
    CUDA_VISIBLE_DEVICES: ${{ steps.select_gpus.outputs.ids }}
  run: python test_multi_gpu.py
```

### CPU-Only Tests

```yaml
- name: Select GPUs (CPU-only)
  id: select_gpus
  uses: ./.github/actions/select_gpus
  with:
    required-gpus: 0

- name: Run CPU-only test
  env:
    CUDA_VISIBLE_DEVICES: ${{ steps.select_gpus.outputs.ids }}
  run: python test_cpu.py
```

## How It Works

1. **GPU Detection**: The action uses `.github/scripts/select_gpus.py` to detect available GPUs:
   - Checks for ROCm devices using `rocm-smi`
   - Falls back to NVIDIA devices using `nvidia-smi` if ROCm is not available

2. **Runner Identification**: The action extracts the GPU ID from the `RUNNER_NAME` environment variable, which follows the pattern `<HOSTNAME>-<RUNNER_ID_NUMBER>`.

3. **Stride Calculation**: If stride is not provided, it's calculated as `available_gpus / required_gpus` to evenly distribute GPUs across runners.

4. **GPU ID Generation**: GPU IDs are generated starting from the runner's assigned GPU ID, incrementing by the stride for each additional required GPU.

## Notes

- The action requires the `.github/scripts/select_gpus.py` script to be present in the repository
- The action works with both NVIDIA and AMD ROCm GPU systems
- If no GPUs are detected or `required-gpus` is `0`, the `ids` output will be an empty string
- The action is designed to work in GitHub Actions environments where `RUNNER_NAME` is set

## See Also

- `.github/scripts/select_gpus.py` - The underlying script that performs GPU detection and selection
