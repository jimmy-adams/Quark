# AGENTS.md

Guidance for AI coding agents working with AMD Quark.

## Project Overview

AMD Quark is a cross-platform model quantization toolkit supporting PyTorch and ONNX models. It quantizes models to INT4, INT8, FP8, and MX formats using algorithms like AWQ, GPTQ, QuaRot, and AdaQuant.

## Quick Start

```bash
# Recommended: install torch first (tools/ci/install_torch.sh, or
# `pip install torch --index-url ...` for your accelerator), then:
pip install --no-build-isolation -e .

# Fallback (no --no-build-isolation): pip pulls torch from PyPI into an
# isolated build env -- defaults to CUDA on Linux. Set PIP_EXTRA_INDEX_URL
# to override the build-env torch (e.g. ROCm).
#
# Override the auto-detected accelerator: QUARK_ACCELERATOR=cpu|cuda|rocm
# (e.g. QUARK_ACCELERATOR=cpu forces a CPU wheel from a GPU-torch env).

# Install test dependencies
pip install -r ./test/requirements.txt
```

## Essential Commands

```bash
# Run linting (REQUIRED before every commit)
./tools/run_linting.sh

# Run tests
pytest test/test_for_torch/   # PyTorch backend
pytest test/test_for_onnx/    # ONNX backend

# Build docs
cd docs && ./build_docs.sh
```

## Architecture

Two independent backends:

- **PyTorch** (`quark/torch/`): Eager + FX graph quantization, exports to ONNX/GGUF
- **ONNX** (`quark/onnx/`): Graph-level quantization of ONNX models

Key APIs:

- `quark/torch/quantization/api.py` - PyTorch ModelQuantizer
- `quark/onnx/quantization/api.py` - ONNX ModelQuantizer

## Detailed Guides

For in-depth documentation, see:

- [Architecture](docs/ai-guides/architecture.md) - Backend structure, config system, export formats
- [Coding Conventions](docs/ai-guides/coding-conventions.md) - Style, docstrings, version requirements
- [Testing Patterns](docs/ai-guides/testing-patterns.md) - Device handling, fixtures, coverage
- [PR Workflow](docs/ai-guides/pr-workflow.md) - Branches, commits, release notes

## Claude Code Skill System

Claude Code users have additional support via an in-tree skill system covering PTQ planning, environment preflight, install, debug, and export workflows. See [CLAUDE.md](CLAUDE.md#agent-skills) for details.
