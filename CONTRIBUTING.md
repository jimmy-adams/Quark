# Contributing to Quark

Welcome to the Quark project! We're excited to have you on board and look forward to your contributions. This document is designed to give you a clear understanding of the project's development process and how you can contribute effectively.

## Developing Quark

Although Quark is not available publicly, you can still contribute to Quark as Team Member who can work directly on the repo or as an external contributor through a Github fork.

### Using AI Coding Assistants

This repository supports AI coding assistants (Claude Code, Cursor, Copilot, Codex, etc.) through the [AGENTS.md](AGENTS.md) open standard.

Detailed guides are available in [docs/ai-guides/](docs/ai-guides/):

* **[architecture.md](docs/ai-guides/architecture.md)** - Backend structure, key file locations
* **[coding-conventions.md](docs/ai-guides/coding-conventions.md)** - Code style tools, docstring format
* **[testing-patterns.md](docs/ai-guides/testing-patterns.md)** - Test utilities, coverage requirements
* **[pr-workflow.md](docs/ai-guides/pr-workflow.md)** - Accountability, branch naming, release notes

**Important**: AI-assisted PRs require human review of every changed line. See [pr-workflow.md](docs/ai-guides/pr-workflow.md) for accountability requirements.

### Setup the development environment

**Get the Source Code as a Quark team member:**

```bash
git clone --recursive https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark
cd Quark
# if you are updating an existing checkout
git submodule sync
git submodule update --init --recursive
```

**Get the Source Code as an external contributor:**

External contributors don't have write permission on Quark, so you will need to fork the Quark project on your GitHub account and follow the instructions at [Connecting to GitHub with SSH](https://docs.github.com/en/authentication/connecting-to-github-with-ssh) to setup your SSH authentication credentials.

```bash
git clone --recursive https://gitenterprise.xilinx.com/USERNAME/Quark
cd Quark
# if you are updating an existing checkout
git submodule sync
git submodule update --init --recursive
```

**Install Prerequisites:**

If you are installing from source, you will need:

* Python 3.11, 3.12 or 3.13 is required. Python 3.14 is not supported at the moment.
* Install PyTorch >= 2.2.0
* Install ONNX >= 1.16.0, <=1.19
* Install ONNX Runtime >= 1.22.2, <=1.25.1
* Install ONNX Runtime Extensions >= 0.4.2

We recommend installing Quark on a [Miniforge](https://github.com/conda-forge/miniforge) environment and the steps below will show how to do it, but you can also try [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) or [Anaconda](https://www.anaconda.com/docs/getting-started/anaconda/install).

```bash
pip install -r requirements.txt
```

Please refer to our [Installation Guide](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs/install.html) for more information.

**Create your own branch and build Quark:**

Create a new branch according to our [Branching Strategy](#branching-strategy).

```bash
git checkout -b a-new-branch-name
# Recommended: install torch matching your accelerator first, then:
pip install --no-build-isolation -e .
```

`--no-build-isolation` reuses the active env's torch (so the wheel's `_C`
links against the exact torch you've chosen). Plain `pip install -e .` also
works — pip pulls torch into an isolated build env from PyPI's default index
(CUDA-tagged on Linux x86_64, CPU elsewhere); set `PIP_EXTRA_INDEX_URL` (e.g.
`https://download.pytorch.org/whl/rocm7.1`) to swap the build-env torch
variant.

The build auto-detects the installed torch's accelerator family and tags the
wheel accordingly. Set `QUARK_ACCELERATOR=cpu|cuda|rocm` to force a different
family — common case: `QUARK_ACCELERATOR=cpu` to produce a CPU-only wheel from
a GPU-torch host. `cuda`/`rocm` are sanity-checked against the installed torch.

### Develop in your branch

At this point you are all set to start coding. Once you are done, there are a couple extra steps before you can create a Pull Request:

#### Code linting

Once you are done, run code linting to properly format the code and perform static analysis on the code. Linting is also executed in the CI when you open a pull request and will prevent the PR from being merged with any unformatted code.

```bash
./tools/run_linting.sh
```

#### Run unit tests

Run the unit tests before pushing the PR to save time and CI resources. The tests are also executed in the CI when you open a pull request and will prevent PRs with failing tests from being merged.

```bash
pip install -r ./test/requirements.txt
```

If you add a new feature or fix a bug that was not detected by existing tests, please add related unit test cases in `./test/`. The CI checks code coverage and will prevent the PR from being merged if the coverage drops from **95%**.

#### Update documentation

Documents must be updated if you've added or changed APIs, so that other users will know how to use new APIs according to docs.

For more details about how to write, build and preview the documents, please refer to [Writing documentation](#writing-documentation).

#### Update your branch

Quark code might have changed from the moment you started your branch. Rebase to the main branch regularly during development and before pushing the Pull Request.

**Rebase as a Quark team member:**

```bash
git pull --rebase origin main
```

**Rebase as an external contributor:**

```bash
git remote add upstream https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark
git fetch upstream

git pull --rebase upstream main
```

### Push your changes

This is the last step before you can create a Pull Request.

```bash
git push -u origin a-new-branch-name
```

#### Create a Pull Request

Go to Quark Github page and click on *Pull Requests* tab, then *New Pull Request* and select your branch before clicking on *Create Pull Request*.

**Summarize your contribution in the pull request title and description:**

* Use clear labels to categorize commits: [fix], [feat], [docs], [style], [refactor], [test].
* Use the *One story, one commit* philosophy (single bug fix or feature per PR). Break them in individual PRs instead!
* If your pull request addresses an issue, mention the issue number in the PR description to make sure they are linked.

Example: *\[feat\]\[export\]: Support internal format for quantized model*

#### CI Checks

Each Pull Request triggers several CI checks, including code builds, unit test, code linting, Markdown linting, spelling, document generation, etc.

Some checks are **optional**, while others are **required**. If any *required* CI check fails, the merge will be blocked until you fix the issues.

Each check generate:

* Logs that are useful for debugging and/or identifying the issue
* Code coverage reports (a URL is posted as a comment in the PR)
* Document preview (a URL is posted as a comment in the PR)

**Triggering Kernel Build Tests:**

The kernel build tests (`ci_build_with_kernels.yml`) are automatically triggered when files related to kernel compilation are modified (e.g., files under `quark/torch/kernel/**`, `quark/onnx/operators/custom_ops/**`, etc.). However, you can also manually trigger these tests in two ways:

**Option 1: Using GitHub Label**
Add the `include-quark-kernel-build` label to your Pull Request. When this label is present, the kernel build tests will run regardless of which files were modified, allowing you to validate kernel compilation even when making changes to unrelated parts of the codebase.

To trigger kernel builds using the label:

1. Add the `include-quark-kernel-build` label to your Pull Request
2. The workflow will automatically detect the label and trigger all kernel build jobs
3. The label can be added or removed at any time; adding it will trigger a new workflow run

**Option 2: Using GitHub Actions workflow_dispatch**
You can manually trigger the kernel build workflow directly from the GitHub Actions interface:

1. Go to the **Actions** tab in the GitHub repository
2. Select the **Build and test Quark kernel compilation** workflow from the left sidebar
3. Click **Run workflow** button
4. Select the branch you want to run the workflow on (e.g., your feature branch or `main`)
5. Click **Run workflow** to start the execution

This method allows you to trigger kernel builds without creating a Pull Request or modifying any files.

**`QUARK_BUILD_DISABLE_JIT_FALLBACK` Environment Variable:**

When a pre-compiled stable-ABI (Application Binary Interface) extension is not found at runtime, Quark normally falls back to JIT-compiling it from source. Setting `QUARK_BUILD_DISABLE_JIT_FALLBACK=1` disables that fallback and raises a `RuntimeError` instead.

The flag gates both stable-ABI surfaces that the wheel pre-compiles:

* `quark.torch.kernel.hw_emulation._C` — torch hardware-emulation kernels
* `quark.onnx.operators.custom_ops._C` — ONNX custom ops (stable-ABI surface only; the legacy ORT lib at `libcustom_ops{,_gpu}` is always JIT-compiled and is not affected)

This is used in CI for PyTorch >= 2.10, where both stable-ABI extensions are expected to be present, to catch packaging or build issues that would otherwise be silently masked by JIT compilation.

* **Values**: `1` (disable JIT fallback), `0` or unset (allow JIT fallback)
* **Default**: Unset (JIT fallback is allowed)

```bash
# Error if the precompiled extension is missing (CI mode)
QUARK_BUILD_DISABLE_JIT_FALLBACK=1 python -c "import quark"

# Allow JIT fallback (default behavior)
python -c "import quark"
```

**`QUARK_REPO_ROOT` Environment Variable:**

`quark.common.utils.testing_utils.find_repo_root()` walks up from its own `__file__` looking for a `pyproject.toml` / `setup.py` marker. That fails for wheel installs — no marker exists above `site-packages/` — so set `QUARK_REPO_ROOT` to short-circuit the walk-up. CI sets it automatically via `_ci_build_and_unittest.yml`.

* **Values**: Absolute path to a directory containing `pyproject.toml` or `setup.py`
* **Default**: Unset (walks up from `__file__`)

##### CI Verbosity Control

All CI workflows set `QUARK_CI_VERBOSE=0` to reduce log noise. This environment variable controls two things:

* **Bash tracing**: When `QUARK_CI_VERBOSE=1`, scripts enable `set -x` so every command is printed before execution. When set to `0` (default), scripts use `set +x` for quieter output.
* **Pytest output**: When `QUARK_CI_VERBOSE=1`, pytest runs with `-s` (verbose, live stdout). When set to `0` (default), pytest runs with `-q --tb=line --color=no` (compact output, one-line tracebacks).

To enable verbose output for local debugging, export the variable before running scripts:

```bash
# Verbose mode (for debugging)
export QUARK_CI_VERBOSE=1

# Quiet mode (default)
export QUARK_CI_VERBOSE=0
```

##### Debugging CI warnings and errors

The PR can raise warnings and/errors that must be addressed. Below is a summary of the main ones:

**Needs Rebase:**

If you see "This branch is out-of-date with the base branch" in the PR status, it means the target branch of your PR has been updated after you created the PR.
Please use "Update with rebase" instead of "Update branch" or "Update with merge commit".

Alternatively, users can use the `/rebase` slash command by commenting `/rebase` on the pull request. This will automatically rebase the PR branch onto the base branch. The workflow will add a hooray reaction to your comment when the rebase is successful.

**Needs Reviewers:**

Each PR must be reviewed by at least one other code owner. Please refer to `./CODEOWNERS` file.

**Diff Coverage rate:**

Automatic code coverage analysis is performed for each PR. Your PR will receive a comment, which contains a link to the coverage report. It shows the coverage rate of your new code by unit test cases in `./test/*`.

If the diff coverage rate is lower than **95%**, the CI check will fail and you will need to add unit test cases to increase coverage again.

**Markdown linting:**

Automatic [Markdown](https://wikipedia.org/wiki/Markdown) and [CommonMark](https://commonmark.org/) linting are performed for each PR. When an issue is found in any Markdown files, the check will fail until you fix the issue.

The current linter used for Markdown is `markdownlint`, which uses the [following rules](https://github.com/DavidAnson/markdownlint/blob/main/doc/Rules.md).

`markdownlint` can also be installed and run locally using the [markdownlint extension](https://marketplace.visualstudio.com/items?itemName=DavidAnson.vscode-markdownlint) on [Visual Studio Code](https://code.visualstudio.com/Download).

For more information, please refer to [markdownlint](https://github.com/DavidAnson/markdownlint), [markdownlint-cli2](<https://github.com/DavidAnson/markdownlint-cli2>) and [markdownlint-cli2-action](https://github.com/DavidAnson/markdownlint-cli2-action>).

**Spelling:**

Code and documentation spelling is performed for each PR. When a spelling or unknown word/acronym is detected, the CI check will fail.

***Spelling errors***
View the “Details” for a spell check and fix the misspelled words.

***New words or Acronyms***
Spell check may flag errors if it does not recognize a word. The reason could be that the word is not familiar to the dictionary used or an unfamiliar acronym.

To get spell check to recognize this word, add it to the `.wordlist.txt` file, located at the root of the project.

***Special keywords***
If the word is not meant to be a dictionary word (see the Keyword examples below), but is still valid technical terminology, wrap the word with the backtick (`) key.

***Keyword examples***

* File or folder names
* Commands or arguments
* Code blocks
* Names of executables or binaries

The spellcheck configuration is maintained at `.spellcheck.yaml`. For more information, please refer to [PySpelling](https://facelessuser.github.io/pyspelling/>) and [spellcheck-github-actions](https://github.com/rojopolis/spellcheck-github-actions>).

**Code Merging:**

After the steps above, the Quark team will review and eventually approve your PR. You can merge now. Please use the "Squash and Merge strategy" to reduce the number of commits and keep the history clean.

If your code is merged into `main` or `release/*` branches, you will receive a regression test result by email. If the regression test has errors related to your code, please fix it.

## Writing documentation

**Documentation format:**

Quark uses [reStructuredText and Sphinx](https://www.sphinx-doc.org/en/master/usage/restructuredtext/index.html) as its markup language. Thus, ensure that the newly added documentation files are in `.rst` format.

### Writing tutorials using Jupyter Notebooks

Tutorials are written as Jupyter Notebooks (`.ipynb` files), and placed under `tutorials/` at the root of the project.
Quark's tutorials are compiled to `.rst` and finally to HTML pages by Sphinx with the rest of the documentation build.
Tutorials are published to Quark's web documentation, and appear under the Tutorials subsection in the navigation panel.
Notebooks are also executed by the CI. This will help show code snippets that need to be updated when Quark's API is updated.

> [!IMPORTANT] During the documentation build process, the `tutorials/` folder is copied from the project root to `docs/source/tutorials/` before Sphinx processes the files. This means:
> Tutorial files are stored at the root (`tutorials/`) for better visibility to developers
> During build, they are copied to `docs/source/tutorials/` where Sphinx expects them
> When referencing tutorials in hyperlinks or paths within notebooks, use paths relative to `docs/source/tutorials/` (e.g., `tutorials/torch/quickstart_tutorial/quickstart_tutorial.ipynb`) rather than the root `tutorials/` path, since that's where they will be located in the built documentation

* Each tutorial should be hosted on folder of its own
* If your notebooks require `pip` packages, such as `matplotlib`, create a `requirements.txt` file inside the tutorial folder with all dependencies needed.
* Be sure to *clear the output* of any local Notebook cell executions before uploading the Notebook - there is a pre-commit hook for this in place
* In case you need to publish `code` cell that should not be executed, tag it with `skip-execution` as shown. Note this is dangerous because CI will not be able to validate that block is correct.

    ```json
    {
    "cell_type": "code",
    "execution_count": null,
    "id": "6",
    "metadata": {
        "tags": [
        "skip-execution"
        ]
    },
    "outputs": [],
    "source": [
        "!mkdir -p val_data && tar -xzf val_images.tar.gz -C val_data"
    ]
    },
    ```

#### Style Guide

* The goal of tutorials is to bring first-time users into Quark, showcase what Quark's features are, and demonstrate how to use them, and explain why you might want to use features.
* There should be a statement of what the reader will learn or achieve at the top of the tutorial.
* Tutorials should assume the user may be a new user of Python, PyTorch, and new to quantization. Assumed knowledge should be stated at the start of the tutorial, and may link to other tutorials to do first.
* The writing tone should be welcoming and engaging in a light fun way with a goal to stimulate interest.
* The tutorial should get the user engaged by asking them to try different options, or use their own input. This creates emotional investment in the exercise.
* There should be a troubleshooting subsection after technical sections.
* The end of the tutorial should summarize key lessons, provide caveats and warnings, and raise questions which can link to other pages or tutorials.

### Tutorial building

Quark build is integrated with [MyST-NB](https://myst-nb.readthedocs.io/en/latest/) extension to leverage Sphinx and Docutils for compiling Jupyter Notebooks into high quality documentation formats.

#### Build Process

The tutorial build process works as follows:

1. **Source Location**: Tutorial files are stored in the `tutorials/` folder at the project root for better visibility and accessibility to developers.

2. **Build-time Copy**: During the documentation build (via `docs/build_docs.sh`), the entire `tutorials/` folder is copied from the root to `docs/source/tutorials/` before Sphinx processes the files. This ensures Sphinx can find all tutorial files in the expected location.

3. **Sphinx Processing**: Sphinx then processes the tutorials from `docs/source/tutorials/` and compiles them into the final documentation.

**CI Build Runners**: When Jupyter notebooks need to be executed during the documentation build (either because they were modified or because the build is forced), the CI workflow uses GitHub Runners with the `build_jupyter_notebooks` label. These runners provide more compute resources than the standard documentation build runners, as notebook execution requires significant computational power to run the code cells, download datasets, and load models.

**Hyperlink Guidelines**: When creating hyperlinks or referencing other **tutorials** within notebook files, always use paths relative to `docs/source/tutorials/` (e.g., `docs/source/tutorials/torch/quickstart_tutorial/quickstart_tutorial.ipynb`) rather than the repository root `tutorials/` path. This is because the built documentation will have tutorials located at `docs/source/tutorials/`, and links need to work in the final HTML output.

#### Build Options

The tutorials embedded with Quark download the datasets and load models, which can take a lot of time. You can control how Jupyter notebooks are built using environment variables (for local runs), GitHub labels (for pull requests), or workflow_dispatch inputs (for manual workflow runs). By default, tutorials are not built by the CI, unless the PR itself modifies files under `quark/tutorials` folder.

##### GitHub Labels for Tutorial Building (Pull Requests)

You can control Jupyter notebook builds in CI by adding labels to your pull request:

**`include-jupyter-notebook-build`**

Forces the CI to build **all** Jupyter notebooks in the tutorials folder, regardless of whether they were modified in the PR.

* **Type**: Boolean
* **Default**: `false`
* **When to use**: When you want to ensure all tutorials are executed and validated, even if you didn't modify them
* **Effect**: All `*.ipynb` files under `docs/source/tutorials/` are executed with their outputs included in the documentation
* **Note**: This will significantly increase CI build time as all notebooks are executed

**`skip-jupyter-notebook-build`**

Skips execution of all Jupyter notebooks and converts them to ReStructuredText without execution.

* **Type**: Boolean
* **Default**: `false`
* **When to use**: When you want a faster documentation build and don't need notebook outputs
* **Effect**: All `*.ipynb` files are converted to `.rst` files without execution, creating documentation pages with source code only
* **Note**: This is much faster but although ReStructuredText syntax is checked, it won't validate that notebooks execute correctly.

**Important**: These two labels are mutually exclusive and cannot be used together. If both labels are present on a PR, the CI build will fail with an error message.

##### Workflow Dispatch Inputs for Tutorial Building (Manual Runs)

When manually triggering the documentation workflow via `workflow_dispatch`, you can control Jupyter notebook builds using the following inputs:

**`include-jupyter-notebook-build`**

Forces the CI to build **all** Jupyter notebooks in the tutorials folder, regardless of whether they were modified.

* **Type**: Boolean
* **Default**: `false`
* **When to use**: When you want to ensure all tutorials are executed and validated in a manual workflow run
* **Effect**: All `*.ipynb` files under `docs/source/tutorials/` are executed with their outputs included in the documentation
* **Note**: This will significantly increase CI build time as all notebooks are executed

**`skip-jupyter-notebook-build`**

Skips execution of all Jupyter notebooks and converts them to ReStructuredText without execution.

* **Type**: Boolean
* **Default**: `false`
* **When to use**: When you want a faster documentation build and don't need notebook outputs
* **Effect**: All `*.ipynb` files are converted to `.rst` files without execution, creating documentation pages with source code only
* **Note**: This is much faster but won't validate that notebooks execute correctly

**Important**: These two inputs are mutually exclusive and cannot both be set to `true` at the same time. If both inputs are set to `true`, the CI build will fail with an error message.

**Note**: For pull requests, use GitHub labels instead. For manual workflow runs, use these workflow_dispatch inputs. The input names match the label names exactly (e.g., `include-jupyter-notebook-build` label = `include-jupyter-notebook-build` input).

##### Environment Variables for Tutorial Building

The following environment variables control how Jupyter notebooks are processed during documentation build:

**`QUARK_SPHINX_SKIP_BUILD_TUTORIALS`**

Controls whether to execute Jupyter notebooks (slow build) or convert them to ReStructuredText without execution (fast build).

* **Values**: `1`, `true`, `yes` (skip execution), `0`, `false`, `off` or unset (execute notebooks)
* **Default**: Unset (notebooks are executed)

When set to `1`, `true`, or `yes`:

* All `*.ipynb` files are converted to `.rst` files using `nbconvert` without execution
* This creates documentation pages with the notebook source code but no executed outputs
* Much faster build time, useful for quick documentation previews

When unset or set to `0`, `false`, or `off`:

* Notebooks are executed and their outputs are included in the documentation
* Local `requirements.txt` files in tutorial directories are automatically installed
* Notebook cell outputs are cleared before execution

**Examples:**

```bash
# Skip all notebook execution (fast build)
QUARK_SPHINX_SKIP_BUILD_TUTORIALS=1 ./build_docs.sh

# Execute all notebooks (full build with outputs)
QUARK_SPHINX_SKIP_BUILD_TUTORIALS=0 ./build_docs.sh

# Or simply don't set it (defaults to execution)
./build_docs.sh
```

**`QUARK_SPHINX_FORCE_BUILD_TUTORIALS`**

Forces building **all** Jupyter notebooks regardless of modification status. This takes precedence over `QUARK_SPHINX_SKIP_BUILD_TUTORIALS` and `QUARK_SPHINX_MODIFIED_TUTORIALS`.

* **Values**: `1`, `true`, `yes` (force build all), `0`, `false`, `off` or unset (use default/modified behavior)
* **Default**: Unset (uses default behavior based on other environment variables)

When set to `1`, `true`, or `yes`:

* All `*.ipynb` files are executed, regardless of whether they appear in `QUARK_SPHINX_MODIFIED_TUTORIALS`
* This is equivalent to using the `include-jupyter-notebook-build` GitHub label
* Useful for ensuring all tutorials are validated in CI

**Examples:**

```bash
# Force build all notebooks
QUARK_SPHINX_FORCE_BUILD_TUTORIALS=1 ./build_docs.sh

# Use default behavior (only modified notebooks)
QUARK_SPHINX_FORCE_BUILD_TUTORIALS=0 ./build_docs.sh
```

**`QUARK_SPHINX_MODIFIED_TUTORIALS`**

Selectively build only specific notebooks when `QUARK_SPHINX_SKIP_BUILD_TUTORIALS` is not set and `QUARK_SPHINX_FORCE_BUILD_TUTORIALS` is not set. This is useful for CI/CD pipelines that only want to execute notebooks that were modified in a pull request.

* **Values**: Space-separated list of notebook paths relative to repository root
* **Default**: Unset (all notebooks are executed when `QUARK_SPHINX_SKIP_BUILD_TUTORIALS` is not set)

When set:

* Only notebooks listed in this variable are executed
* All other notebooks are converted to `.rst` without execution
* Paths must be relative to the repository root (e.g., `docs/source/tutorials/torch/quickstart_tutorial/quickstart_tutorial.ipynb`)
* **Note**: This is ignored if `QUARK_SPHINX_FORCE_BUILD_TUTORIALS` is set to `1`

**Examples:**

```bash
# Execute only specific notebooks
QUARK_SPHINX_MODIFIED_TUTORIALS="docs/source/tutorials/torch/quickstart_tutorial/quickstart_tutorial.ipynb docs/source/tutorials/onnx/image_classification/onnx_image_classification_tutorial.ipynb" ./build_docs.sh

# Execute multiple notebooks (space-separated)
QUARK_SPHINX_MODIFIED_TUTORIALS="docs/source/tutorials/torch/llm_ptq/llm_tutorial/llm_tutorial.ipynb docs/source/tutorials/torch/diffusion_tutorial/diffusion_tutorial.ipynb" ./build_docs.sh
```

**`QUARK_DOC_FAIL_ON_WARNING`**

Controls whether the documentation build should fail when Sphinx warnings are encountered.

* **Values**: `1`, `true`, `yes` (fail on warnings), `0`, `false`, `off` or unset (continue on warnings)
* **Default**: Unset (warnings do not fail the build)

When set to `1`, `true`, or `yes`:

* Build fails if any Sphinx warnings are encountered
* Useful for catching documentation issues early (e.g., broken references, heading length mismatches)
* Uses `--keep-going --fail-on-warning --nitpicky` flags

**Examples:**

```bash
# Fail build on any warnings (strict mode)
QUARK_DOC_FAIL_ON_WARNING=1 ./build_docs.sh

# Allow warnings (default behavior)
QUARK_DOC_FAIL_ON_WARNING=0 ./build_docs.sh
```

**`QUARK_SPHINX_BUILD_SKIP_AUTOAPI`**

Skips the automatic API documentation generation from source code docstrings, significantly reducing build time.

* **Values**: `1`, `true`, `yes` (skip API docs), `0`, `false`, `off` or unset (generate API docs)
* **Default**: Unset (API documentation is generated)

**Examples:**

```bash
# Skip API documentation generation (faster build)
QUARK_SPHINX_BUILD_SKIP_AUTOAPI=1 ./build_docs.sh

# Generate full documentation including API (slower but complete)
./build_docs.sh
```

#### Combining Environment Variables

You can combine multiple environment variables for different build scenarios:

```bash
# Fast build: skip tutorials and API docs, allow warnings
QUARK_SPHINX_SKIP_BUILD_TUTORIALS=1 QUARK_SPHINX_BUILD_SKIP_AUTOAPI=1 ./build_docs.sh

# Strict build: execute all notebooks, generate API docs, fail on warnings
QUARK_SPHINX_SKIP_BUILD_TUTORIALS=0 QUARK_DOC_FAIL_ON_WARNING=1 ./build_docs.sh

# Force build all notebooks: execute all notebooks regardless of modification status
QUARK_SPHINX_FORCE_BUILD_TUTORIALS=1 QUARK_DOC_FAIL_ON_WARNING=1 ./build_docs.sh

# Selective build: execute only modified notebooks, skip API docs
QUARK_SPHINX_MODIFIED_TUTORIALS="docs/source/tutorials/torch/quickstart_tutorial/quickstart_tutorial.ipynb" QUARK_SPHINX_BUILD_SKIP_AUTOAPI=1 ./build_docs.sh
```

**Priority order**: When multiple variables conflict, the priority is:

1. `QUARK_SPHINX_FORCE_BUILD_TUTORIALS=1` (highest priority - builds all notebooks)
2. `QUARK_SPHINX_SKIP_BUILD_TUTORIALS=1` (skips all notebooks)
3. `QUARK_SPHINX_MODIFIED_TUTORIALS` (builds only specified notebooks)
4. Default behavior (builds all notebooks if none of the above are set)

**Note**:

* GitHub labels (`include-jupyter-notebook-build` and `skip-jupyter-notebook-build`) override environment variables when set on a pull request
* Workflow_dispatch inputs (`include-jupyter-notebook-build` and `skip-jupyter-notebook-build`) override environment variables when set on a manual workflow run
* The input names match the label names exactly (e.g., `include-jupyter-notebook-build` label = `include-jupyter-notebook-build` input = `QUARK_SPHINX_FORCE_BUILD_TUTORIALS=1`)

#### Adding New Tutorials

For each jupyter notebook, update the appropriate tutorial index file:

* PyTorch tutorials: Add entries to `docs/source/tutorials_pytorch.rst` or the appropriate category `_toc.rst` file
* ONNX tutorials: Add entries to `docs/source/tutorials_onnx.rst` or the appropriate category `_toc.rst` file

Example for adding a PyTorch tutorial to the LLM category:

```restructuredtext
# In docs/source/tutorial_torch_llm_toc.rst
.. toctree::
   :maxdepth: 1

   tutorials/torch/llm_ptq/new_tutorial
```

By adding the tutorial path, the file will be compiled as a Jupyter Notebook tutorial when `QUARK_SPHINX_SKIP_BUILD_TUTORIALS` is not set or set to `0`.

### Collapsible sections

Collapsible sections can be added with:

```text
.. container:: toggle

    .. container:: header

        //

    .. code-block:: python

        print("this code block will be collapsed by default")
```

### Referencing the API documentation in the documentation

It is possible to link to elements documented in the API reference (https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs/pytorch/pytorch_apis.html):

* For classes, e.g. using ``` :py:class:`.QTensorConfig` ``` or ``` :py:class:`.quark.torch.quantization.config.config.Config` ``` (as `Config` exists in multiple namespaces, `quark.onnx.quantization.config.config.Config`, `quark.torch.pruning.config.PConfig`, `quark.torch.quantization.config.config.Config`, etc).
* For functions, e.g. using ``` :py:func:`quark.torch.export.api.save_params` ```.
* For class methods, e.g. using ``` :py:meth:`.export_safetensors` ```.

See Sphinx documentation for cross-references: https://www.sphinx-doc.org/en/master/usage/domains/python.html#cross-referencing-python-objects

### Building documentation

Quark uses Sphinx to build the documentation and you can build it for local visualization.
The documentation is also also generated by the CI when you open/update a pull request.

To build the documentation, first build and install Quark.
Next, install the documentation build prerequisites.

```bash
# TODO: Install latest `pip` when https://github.com/jazzband/pip-tools/issues/2252 is fixed
pip install --upgrade pip==25.2 pip-tools
cd docs
./install_requirements.sh
./build_docs.sh
```

The build processes generates ".html" pages from the `.rst` files and save them into `./_docs_build/html`.
To preview the documentation, open `./_docs_build/html/index.html` in your browser.

By default, `sphinx-build` do not fail the build when warnings are raised, and as a result some syntax errors silently causes rendering issues on the final documentation pages.
Common issues are headings length not matching the heading title, *.rst pages not being included by any table of content, etc.
You can set the `QUARK_DOC_FAIL_ON_WARNING=1` environment variable to fail the documentation build when warnings are raised.

The documentation builds both documentation pages under the ``./docs`` folder, but also the API pages based on Quark's source code. The latter can take several minutes to build. In case you don't need to preview the API documentation, users can run ``QUARK_SPHINX_BUILD_SKIP_AUTOAPI=1 ./build_docs.sh``, which will greatly reduce the build time.

This [page](https://docs.espressif.com/projects/esp-docs/en/latest/troubleshooting/troubleshooting.html) has a good summary of the main issues and fixes for Sphinx builds. This is a good start if you don't understand why the documentation build is failing.

## API documentation

The API documentation source is at https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/tree/main/docs/source/autoapi and is automatically generated using the docstrings in source files, through sphinx-autoapi & autodoc.

Please refer to https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html#directives for details.

When creating a new source-code file/python module that is not already documented, you can either add it to one of the pages in `docs/source/autoapi`, or create a new `.rst` page for it, with e.g. the content:

```text
.. automodule:: quark.onnx.quantization.api
   :members:
   :member-order: bysource
```

If you add a new page, you will need to add it to a `toctree`. There are https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/docs/source/autoapi/pytorch_apis.rst for Quark-PyTorch APIs and https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/docs/source/autoapi/onnx_apis.rst for Quark-ONNX APIs:

```text
.. toctree::
   :maxdepth: 1

   Pruning <../autoapi/quark/torch/pruning/api/index.rst>
   Quantization <../autoapi/quark/torch/quantization/api/index.rst>
   Export <../autoapi/quark/torch/export/api/index.rst>
   Pruner Configuration <../autoapi/quark/torch/pruning/config/index.rst>
   Quantizer Configuration <../autoapi/quark/torch/quantization/config/config/index.rst>
   Exporter Configuration <../autoapi/quark/torch/export/config/config/index.rst>
```

Although not supported yet, documentation pages can be customized beyond `.. automodule::` (e.g. to group functions or classes together, add text/info in-between classes documentation, etc.). This is the approach in [Transformers](https://huggingface.co/docs/transformers/model_doc/auto) or [PyTorch](https://docs.pytorch.org/docs/stable/tensors.html) to have a great API documentation.

## Writing docstrings

Quark uses Sphinx style for docstrings. Refer to [Official Sphinx docstrings documentation](https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html) for more information about the syntax.

If you are using VS code, the [Python Docstring](https://marketplace.visualstudio.com/items?itemName=njpwerner.autodocstring) extension can be used to auto-generate a docstring snippet once a function/class has been written. If you want the extension to generate docstrings in Sphinx format, you must set the "autoDocstring.docstringFormat": "sphinx" setting, under File > Preferences > Settings.

Example:

```python
def foo(inp: str, log_path: pathlib.Path = "sentence.log") -> None:
    """
    Writes ``inp`` into a new file located at ``log_path``.

    :param str inp: The input sentence.
    :param pathlib.Path log_path: The path to write the sentence to. Defaults to ``"sentence.log"``.

    :return: None
    """
```

**Note that classes `__init__` docstrings should be placed under the class definition, NOT under the `__init__` method. Example:

```python
class OnnxQuantizer:
    """
    The ONNX quantizer.

    :param str model_path: Path to the model to quantize.
    """
    def __init(self, model_path: str):
        pass
```

**Docstrings should indicate the TYPE and DEFAULT of each arguments (see the examples above). As reStructuredText is used, inline code samples require double backticks to render properly**. Example: ```The tuple ``(4, 8, 10)`` is properly rendered with Sphinx + reStructuredText.```.

### `@add_start_docstring` decorator

One can use the decorator `@add_start_docstring("String to add at the beginning of a docstring")` to e.g. add the same text to the beginning of the docstring of many functions/methods that need to be documented.

This decorator adds text to the beginning of a docstring if it already exists, or create the docstring if it does not.

Example:

```python
from dataclasses import dataclass
from quark.common.utils.doc import add_start_docstring

DATA_TYPE_SPEC_DOCSTRING = r"""Helper class to define a :py:class:`.QTensorConfig` using {0}.

Example:

.. code-block:: python

    quantization_spec = {1}({2}).to_quantization_spec()
"""

@dataclass
@add_start_docstring(
    DATA_TYPE_SPEC_DOCSTRING.format("MX OCP data type using FP8E5M2", "OCP_MXFP8E5M2Spec", r"""
        ch_axis=-1,
        is_dynamic=False
    """))
class OCP_MXFP8E5M2Spec:
    is_dynamic: bool = True
    ch_axis: int = -1
    scale_calculation_mode: str = "even"
```

## Branching strategy

The protected branches are `main`, `feature/*` and `release/*`.
You need to submit a PR (Pull Request) to update these branches.

**Main Branch**:

This branch should remain stable and ready for deployment at any time.
Only merge commits that have been thoroughly reviewed and tested are accepted here.

**Feature Branches (feature/\<description\>)**:

Feature branches are for the development of new features (e.g. `feature/AWQ).

**Release Branches (release/\<description\>)**:

The release branch is created when the codebase is ready for a new official release.
No new features should be added in this branch. After the release is completed, the release branch will be merged into main.
Future minor releases are done on top of the original release branch.

**Temporary Personal Development Branches**:

Use the format username/\<description\> for personal tasks (e.g. luow/FP8_kv_cache).
These branches will be deleted automatically after merging back to a longer-term branch or the main branch.

## Install Quark binaries from Artifactory

The CI workflow builds and uploads wheel package to [Artifactory](https://xcoartifactory.xilinx.com/ui/packages) server.
You can visit [Artifactory](https://xcoartifactory.xilinx.com/ui/packages) and search for `Quark`and download the
version you want or use the following script.

Below are instructions of how to download and install quark from Artifactory using CLI, for stable or nightly releases.
The stable release are built from `release/*` branch, and is uploaded to artifactory on each push.
The nightly builds come from `main` branch, and is uploaded to artifactory on a daily basis.

**Install Stable Release**:

Use the [Artifactory](https://xcoartifactory.xilinx.com/ui/packages) page to search for all available quark releases.

For installing the latest amd-quark from `pip install`, users can run

```bash
pip install amd-quark --no-cache --trusted-host xcoartifactory.xilinx.com -i https://xcoartifactory.xilinx.com/artifactory/api/pypi/uai-pip-local/simple/
```

**Install Latest Nightly Release**:

For installing the latest nightly build (aka amd-quark-nightly) from `pip install`, users can run:

```bash
pip install amd-quark-nightly --pre --no-cache --trusted-host xcoartifactory.xilinx.com -i https://xcoartifactory.xilinx.com/artifactory/api/pypi/uai-pip-local/simple/
```

**Install Previous Stable Releases**:

The process is identical to the latest stable release, but you must select an older version instead.

```bash
QUARK_VERSION="0.1.0"
wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}?lastModified" --insecure | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"

pip install amd_quark*.whl
```

## WiKi

The Quark [Wiki page](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/wiki) provides extra information, including the official documentation page, code coverage reports and regression test report.

**Documentation:**

Quark documentation page includes the installation guide, user guide, API references, examples, etc.

**Coverage**:

The coverage test report shows the coverage of all code by unit test cases. If you have any concerns about the coverage for a specific code file, you can click on that file, and the uncovered sections will be highlighted in red.

**Test Reports**:

The regression test report of Quark includes an overview, detailed information and the regression environment with all log files.

For more information, please refer to [wiki](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/wiki)

## Issues

If you find a bug in the code/documentation, would like to request a new feature or any other inquiry, please [open an issue](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues/new/choose).
The more information you provide, the faster we can resolve the issue.

## License

By contributing to Quark, you agree that your contributions will be licensed under the terms specified in the `LICENSE` file located in the root directory of this source tree.

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
