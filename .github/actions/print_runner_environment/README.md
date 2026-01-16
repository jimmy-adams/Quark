# GitHub Actions Environment & Workspace Debugger

A composite GitHub Action that prints comprehensive diagnostic information about the GitHub Actions runner environment. This action is designed to help debug CI failures by providing visibility into runner configuration, permissions, filesystem, and environment variables.

## Features

This action collects and displays (all sections can be individually enabled/disabled):

- **User & Identity**: User name, UID/GID, groups, and permissions
- **Filesystem & Paths**: Current directory, workspace paths, and GitHub Actions environment variables
- **Shell Details**: Shell type, version, and PATH configuration
- **Git Configuration**: Git version and configuration (system, global, and local) with origins
- **Workspace Contents**: Directory listing with permissions and metadata (configurable depth)
- **GPU Diagnostics**: Optional NVIDIA and ROCm GPU availability checks (non-blocking, best-effort)

## Supported Platforms

- ✅ Linux runners (Ubuntu)
- ✅ macOS runners
- ✅ Windows runners (PowerShell)

## Usage

### Basic Usage

Add this step to your workflow to print all diagnostic information:

```yaml
- name: Checkout source-code
  uses: actions/checkout@v4
- name: Print Runner Environment
  uses: ./.github/actions/print_runner_environment
```

### With Custom Options

```yaml
- name: Checkout source-code
  uses: actions/checkout@v4
- name: Print Runner Environment
  uses: ./.github/actions/print_runner_environment
  with:
    print_gpu_info: true           # Include GPU diagnostics (default: true)
    max_workspace_depth: 3         # Limit workspace listing depth (default: 3, 0 = unlimited)
    print_workspace_content: false # Skip workspace contents section
    print_git_info: false          # Skip git config section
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
      - name: Checkout source-code
        uses: actions/checkout@v4
      - name: Print Runner Environment
        uses: ./.github/actions/print_runner_environment
        with:
          print_gpu_info: true
          max_workspace_depth: 2
          print_workspace_content: true
          print_git_info: true

      # Your other steps here...
```

## Inputs

| Input | Description | Required | Default |
|-------|-------------|----------|---------|
| `print_user_info` | Whether to print user identity section. | No | `"true"` |
| `print_filesystem_info` | Whether to print filesystem & paths section. | No | `"true"` |
| `print_shell_info` | Whether to print shell details section. | No | `"true"` |
| `print_git_info` | Whether to print git config section. | No | `"true"` |
| `print_workspace_content` | Whether to print workspace contents & permissions section. | No | `"true"` |
| `print_gpu_info` | Whether to print GPU diagnostics section (NVIDIA/ROCm). Set to `false` to skip GPU checks. | No | `"true"` |
| `max_workspace_depth` | Maximum depth for workspace directory listing. Set to `0` for unlimited depth. Useful for large repositories to reduce output size. | No | `"3"` |

## Output

The action prints diagnostic information to the workflow logs in the following sections (all can be individually enabled/disabled):

1. **🧑 USER & IDENTITY**: User account information and permissions
2. **📁 FILESYSTEM & PATHS**: Current directory, workspace paths, and GitHub Actions environment variables
3. **🐚 SHELL DETAILS**: Shell type, version, and PATH
4. **⚙️ GIT CONFIG (WITH ORIGINS)**: Git version and configuration with file origins
5. **🔒 WORKSPACE CONTENTS & PERMISSIONS**: Directory listing with file permissions and metadata (configurable depth)
6. **🏎️ GPU DIAGNOSTICS**: GPU availability checks (if enabled, best-effort, non-blocking)

## Notes

- **Selective Output**: Each section can be individually enabled/disabled using the corresponding `print_*` input
- **Non-blocking**: GPU diagnostics are best-effort and will not fail the workflow if GPU tools are unavailable (expected on CPU-only runners)
- **Error Handling**: All commands are wrapped in error handling to prevent the action from failing due to missing tools or permissions
- **Large Workspaces**: Default workspace depth is 3 levels. For very large repositories, consider reducing `max_workspace_depth` or disabling `print_workspace_content` entirely
- **Security**: This action prints environment variables and file listings. Be cautious when using in public repositories or with sensitive data
- **Git Compatibility**: Works with older Git versions (uses `--system`, `--global`, `--local` flags instead of `--scope`)

## Troubleshooting

### Error: Can't find 'action.yml', 'action.yaml' or 'Dockerfile'

If the workspace fails with "Error: Can't find 'action.yml', 'action.yaml' or 'Dockerfile' under '*/.github/actions/print_runner_environment'. Did you forget to run actions/checkout before running your local action?"

The action requires actions/checkout Github Action to be run before it so that the action's files are present in the runner's workspace.

- Make sure the Github Workflow runs the `actions/checkout` before running the action. E.g., add `uses: actions/checkout@v4` to yourt yaml.

### Action fails with permission errors

The action uses error handling to prevent failures, but if you encounter issues:

- Check that the runner has appropriate permissions
- Verify that required tools (git, etc.) are available

### Too much output in logs

If the workspace listing is too verbose:

- Set `max_workspace_depth` to a smaller value (e.g., `1` or `2`)
- Or disable the workspace contents section entirely: `print_workspace_content: false`
- You can also disable other sections you don't need (e.g., `print_git_info: false`, `print_shell_info: false`)

### GPU diagnostics not showing

- Ensure `print_gpu_info: true` is set (or omitted, as it's the default)
- GPU diagnostics are only available on runners with GPU hardware
- The action gracefully handles missing GPU tools without failing (expected on CPU-only runners)
- On CPU-only servers, you'll see messages like "NVIDIA-SMI not available (expected on non-GPU runners)" - this is normal and the action will not fail

## License

This action is part of the Quark project and follows the same license terms.
