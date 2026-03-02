# Dynamic Docker Image Selection Configuration

This directory contains the configuration file for dynamic Docker image selection in Quark CI/CD pipelines.

## Overview

The dynamic Docker image selection system allows CI/CD workflows to automatically select the most appropriate Docker image based on hardware type, OS version, Python version, PyTorch version, ONNX Runtime version, and Transformers version. The system:

- **Requires exact matches**: At least one image must match exactly the specified parameters, or CI/CD will fail
- **Prioritizes public images** (like `rocm/pytorch`) over private images (like `amd_quark`) when suitable matches are available
- **Selects the most specific match** when multiple candidates exist (more matching fields = more specific)
- **Includes registry URLs** (e.g., `docker.io`, `xcoartifactory.xilinx.com/uai-docker-local`) in the selection
- **Raises errors** if no match is found or if multiple candidates have the same specificity and public/private status

## Configuration File

### File: `docker_image_mapping.yaml`

This YAML file contains mappings from version combinations to Docker images. Each mapping entry includes:

- `hardware_type`: Hardware type (e.g., `rocm-6.4`, `cpu`, `cuda-11.8.0`)
- `os_version`: OS version (e.g., `ubuntu-22.04`, `ubuntu-24.04`)
- `python_version`: Python version (e.g., `3.12`)
- `pytorch_version`: PyTorch version (e.g., `2.9.0`)
- `onnxruntime_version`: ONNX Runtime version (optional, can be `null` for public images)
- `transformers_version`: Transformers version (optional, can be `null` for public images)
- `registry`: Registry URL (e.g., `docker.io`, `xcoartifactory.xilinx.com/uai-docker-local`)
- `image`: Docker image name (e.g., `rocm/pytorch`, `amd_quark`)
- `tag`: Docker image tag
- `is_public`: Boolean indicating if image is public (`true`) or private (`false`)
- `description`: Human-readable description

### Example Entry (Public Image)

```yaml
- hardware_type: rocm-7.1.1
  os_version: ubuntu-24.04
  python_version: "3.12"
  pytorch_version: "2.9.1"
  onnxruntime_version: null  # null means "any version is acceptable"
  transformers_version: null  # null means "any version is acceptable"
  registry: docker.io
  image: rocm/pytorch
  tag: rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.9.1
  is_public: true
  description: Public ROCm PyTorch image for ROCm 7.1.1
```

### Example Entry (Private Image)

```yaml
- hardware_type: rocm-6.4
  os_version: ubuntu-22.04
  python_version: "3.12"
  pytorch_version: "2.9.0"
  onnxruntime_version: "1.22.2"
  transformers_version: "5.2.0"
  registry: xcoartifactory.xilinx.com/uai-docker-local
  image: amd_quark
  tag: latest-rocm6.4-base-py3.12-torch2.9.0-onnxruntime1.22.2-ubuntu22.04
  is_public: false
  description: Private Quark image for ROCm 6.4 with latest versions
```

## Adding New Mappings

To add a new Docker image mapping:

**Edit `docker_image_mapping.yaml`** in this directory

**Add a new entry** to the `mappings` array:

```yaml
# Public ROCm PyTorch image for ROCm 7.2.0
- hardware_type: rocm-7.2.0
  os_version: ubuntu-24.04
  python_version: "3.12"
  pytorch_version: "2.10.0"
  onnxruntime_version: null  # null means "any version is acceptable"
  transformers_version: null  # null means "any version is acceptable"
  registry: docker.io
  image: rocm/pytorch
  tag: rocm7.2.0_ubuntu24.04_py3.12_pytorch_release_2.10.0
  is_public: true
  description: Public ROCm PyTorch image for ROCm 7.2.0
```

**Test the mapping**:

```bash
python .github/scripts/select_docker_image/select_docker_image.py \
    --hardware-type rocm-7.2.0 \
    --os-version ubuntu-24.04 \
    --python-version 3.12 \
    --pytorch-version 2.10.0
```

## Matching Rules

### Required Fields (Must Match Exactly)

The following fields **must** match exactly for an entry to be considered:

- `hardware_type` (e.g., `rocm-6.4`, `cpu`, `cuda-11.8.0`)
- `os_version` (e.g., `ubuntu-22.04`)
- `python_version` (e.g., `3.12`)
- `pytorch_version` (e.g., `2.9.0`)

### Optional Fields (ONNX Runtime and Transformers Versions)

Optional fields follow these rules:

- **If NOT specified in input**: Ignored (not checked, don't affect matching)
- **If specified in input**: Must match exactly
  - If entry has a value: Must match exactly, adds to specificity if matches
  - If entry has `null`: Matches any value (value doesn't matter), but doesn't add to specificity
  - If entry has a value but doesn't match: Invalid match (rejected)

### Specificity Calculation

Specificity is the number of fields that match exactly:

- **Required fields**: 4 (hardware_type, os_version, python_version, pytorch_version)
- **Optional fields**: Up to 2 additional (onnxruntime_version, transformers_version)
- **Maximum specificity**: 6 (all fields match)

Higher specificity = more specific match. When multiple candidates exist, the one with the highest specificity is selected.

### Selection Priority

1. **First**: Select candidates with highest specificity
2. **Second**: Prefer public images (`is_public: true`) over private images (`is_public: false`)
3. **Third**: If multiple candidates have same specificity and public/private status, **raise an error**

## Registry Support

- **Public images** (`is_public: true`):
  - Typically use `docker.io` (can be omitted in image:tag format)
  - Do NOT require docker login before `docker pull`

- **Private images** (`is_public: false`):
  - Use internal registries (e.g., `xcoartifactory.xilinx.com/uai-docker-local`)
  - Must include registry in full image:tag
  - Require authentication before `docker pull`

## Error Handling

The system will fail with clear error messages in these scenarios:

1. **No match found**: If no mapping exists for the requested parameters, CI/CD will fail with a message listing the requested parameters
2. **Ambiguous candidates**: If multiple candidates have the same specificity and public/private status, an error is raised listing all ambiguous candidates

## Related Files

- **Selection Script**: `.github/scripts/select_docker_image/select_docker_image.py`
- **CI/CD Wrapper Scripts**:
  - `.github/scripts/select_docker_image_for_ci.py`
  - `.github/scripts/docker_login_and_pull.py`
- **Unit Tests**: `test/test_for_ci/test_select_docker_image.py`

## Best Practices

1. **Use descriptive comments**: Add comments above each mapping entry explaining when it should be used
2. **Prefer public images**: When suitable public images exist, use them instead of creating private ones
3. **Be specific**: Include optional version fields when possible to increase specificity
4. **Test before committing**: Always test new mappings before committing to ensure they work correctly
5. **Document changes**: Update this README.md or related documentation when adding significant new mappings

## Troubleshooting

### Issue: "No matching Docker image found"

**Solution**: Add an appropriate mapping to `docker_image_mapping.yaml` for the requested configuration. The script requires an exact match and will not proceed without one.

### Issue: "Multiple Docker image candidates found"

**Solution**: The mapping file has ambiguous entries. Review `docker_image_mapping.yaml` and ensure each combination of parameters maps to exactly one image, or adjust the mappings to have different specificity (e.g., add optional version fields to one entry).

### Issue: Public image selected but docker pull fails

**Solution**: Verify the public image tag exists and is accessible. Consider adding the image to an internal registry or updating the mapping to use an internal image.
