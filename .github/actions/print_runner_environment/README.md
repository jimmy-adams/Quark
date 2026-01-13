# GitHub Actions Environment & Workspace Debugger

A composite GitHub Action that prints comprehensive diagnostic information about the GitHub Actions runner environment. This action is designed to help debug CI failures by providing visibility into runner configuration, permissions, filesystem, and environment variables.

## Features

This action collects and displays:

- **User & Identity**: User name, UID/GID, groups, and permissions
- **Filesystem & Paths**: Current directory, workspace paths, and GitHub Actions environment variables
- **Shell Details**: Shell type, version, and PATH configuration
- **Git Configuration**: Git version and configuration (system, global, and local) with origins
- **Workspace Contents**: Directory listing with permissions and metadata
- **GPU Diagnostics**: Optional NVIDIA and ROCm GPU availability checks (non-blocking)

## Supported Platforms

- ✅ Linux runners (Ubuntu)
- ✅ macOS runners
- ✅ Windows runners (PowerShell)

## Usage

### Basic Usage

Add this step to your workflow to print all diagnostic information:

```yaml
- name: Print Runner Environment
  uses: ./.github/actions/print_runner_environment
```

### With Custom Options

```yaml
- name: Print Runner Environment
  uses: ./.github/actions/print_runner_environment
  with:
    include_gpu: true          # Include GPU diagnostics (default: true)
    max_workspace_depth: 3     # Limit workspace listing depth (default: 0 = unlimited)
```

### Example Workflow

```yaml
name: Debug CI Failure

on:
  workflow_dispatch:

jobs:
  debug:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Print Runner Environment
        uses: ./.github/actions/print_runner_environment
        with:
          include_gpu: true
          max_workspace_depth: 2

      # Your other steps here...
```

## Inputs

| Input | Description | Required | Default |
|-------|-------------|----------|---------|
| `include_gpu` | Whether to include GPU diagnostics (NVIDIA/ROCm). Set to `false` to skip GPU checks. | No | `"true"` |
| `max_workspace_depth` | Maximum depth for workspace directory listing. Set to `0` for unlimited depth. Useful for large repositories to reduce output size. | No | `"0"` |

## Output

The action prints diagnostic information to the workflow logs in the following sections:

1. **🧑 USER & IDENTITY**: User account information and permissions
2. **📁 FILESYSTEM & PATHS**: Current directory, workspace paths, and GitHub Actions environment variables
3. **🐚 SHELL DETAILS**: Shell type, version, and PATH
4. **⚙️ GIT CONFIG (WITH ORIGINS)**: Git version and configuration with file origins
5. **🔒 WORKSPACE CONTENTS & PERMISSIONS**: Directory listing with file permissions and metadata
6. **🏎️ GPU DIAGNOSTICS**: GPU availability checks (if enabled)

## Notes

- **Non-blocking**: GPU diagnostics are best-effort and will not fail the workflow if GPU tools are unavailable
- **Error Handling**: All commands are wrapped in error handling to prevent the action from failing due to missing tools or permissions
- **Large Workspaces**: For very large repositories, consider setting `max_workspace_depth` to limit output size
- **Security**: This action prints environment variables and file listings. Be cautious when using in public repositories or with sensitive data

## Troubleshooting

### Action fails with permission errors

The action uses error handling to prevent failures, but if you encounter issues:

- Check that the runner has appropriate permissions
- Verify that required tools (git, etc.) are available

### Too much output in logs

If the workspace listing is too verbose:

- Set `max_workspace_depth` to a smaller value (e.g., `2` or `3`)
- This limits the recursive directory listing depth

### GPU diagnostics not showing

- Ensure `include_gpu: true` is set (or omitted, as it's the default)
- GPU diagnostics are only available on runners with GPU hardware
- The action gracefully handles missing GPU tools without failing

## License

This action is part of the Quark project and follows the same license terms.
