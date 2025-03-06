# Contributing to Quark

Welcome to the Quark project! We're excited to have you on board and look forward to your contributions.
This document is designed to give you a clear understanding of the project's development process and how you can
contribute effectively.

## Developing Quark

Although Quark is not available publicly, you can still contribute to Quark as Team Member who can work directly
on the repo or as an external contributor through a Github fork.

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

External contributors don't have write permission on Quark, so you will need to fork the Quark project on your
GitHub account and follow the instructions at
[Connecting to GitHub with SSH](https://docs.github.com/en/authentication/connecting-to-github-with-ssh) to setup
your SSH authentication credentials.

```bash
git clone --recursive https://gitenterprise.xilinx.com/USERNAME/Quark
cd Quark
# if you are updating an existing checkout
git submodule sync
git submodule update --init --recursive
```

**Install Prerequisites:**

If you are installing from source, you will need:

* Python 3.9, 3.10, 3.11 or 3.12 is required. Python 3.13 is not supported at the moment.
* Install PyTorch >= 2.2.0
* Install ONNX >= 1.16.0
* Install ONNX Runtime >= 1.17.0, <=1.20.1
* Install ONNX Runtime Extensions >= 0.4.2

We highly recommend installing an [Anaconda](https://docs.anaconda.com/anaconda/install/)  environment.

```bash
pip install -r requirements.txt
```

Please refer to our [Installation Guide](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs/install.html)
for more information.

**Create your own branch and build Quark:**

Create a new branch according to our [Branching Strategy](#branching-strategy).

```bash
git checkout -b a-new-branch-name
pip install -e .
```

### Develop in your branch

At this point you are all set to start coding. Once you are done, there are a couple extra steps before you can create
a Pull Request:

#### Code linting

Once you are done, run code linting to properly format the code and perform static analysis on the code.
Linting is also executed in the CI when you open a pull request and will prevent the PR from being merged with any
unformatted code.

```bash
./tools/pre_commit.sh
```

#### Run unit tests

Run the unit tests before pushing the PR to save time and CI resources.
The tests are also executed in the CI when you open a pull request and will prevent PRs with failing tests from
being merged.

```bash
./test/install_requirements.sh
./test/run_all_test.sh
```

If you add a new feature or fix a bug that was not detected by existing tests, please add related unit test cases in
`./test/`. The CI checks code coverage and will prevent the PR from being merged if the coverage drops from 95%.

#### Update documentation

Documents must be updated if you've added or changed APIs, so that other users will know how to use new APIs according
to docs.

For more details about how to write, build and preview the documents, please refer to
[Writing documentation](#writing-documentation).

#### Update your branch

Quark code might have changed from the moment you started your branch. Rebase to the main branch regularly during
development and before pushing the Pull Request.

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

Go to Quark Github page and click on *Pull Requests* tab, then *New Pull Request* and select your branch before
clicking on *Create Pull Request*.

**Summarize your contribution in the pull request title and description:**

* Use clear labels to categorize commits: [fix], [feat], [docs], [style], [refactor], [test].
* Use the *One story, one commit* philosophy (single bug fix or feature per PR). Break them in individual PRs instead!
* If your pull request addresses an issue, mention the issue number in the PR description to make sure they are linked.

Example: *\[feat\]\[export\]: Support internal format for quantized model*

#### CI Checks

Each Pull Request triggers several CI checks, including code builds, unit test,
code linting, Markdown linting, spelling, document generation, etc.

Some checks are **optional**, while others are **required**.
If any *required* CI check fails, the merge will be blocked until you fix the issues.

Each check generate:

* Logs that are useful for debugging and/or identifying the issue
* Code coverage reports (a URL is posted as a comment in the PR)
* Document preview (a URL is posted as a comment in the PR)

For more information about CI, please refer to [CI Workflow](#ci-workflow)

##### Debugging CI warnings and errors

The PR can raise warnings and/errors that must be addressed. Below is a summary of the main ones:

**Needs Rebase:**

If you see "This branch is out-of-date with the base branch" in the PR status, it means the target branch of your PR has
been updated after you created the PR. Please use "Update with rebase" instead of "Update branch" or
"Update with merge commit".

**Needs Reviewers:**

Each PR must be reviewed by at least one other code owner. Please refer to `./CODEOWNERS` file.

**Diff Coverage rate:**

Automatic code coverage analysis is performed for each PR.
Your PR will receive a comment, which contains a link to the coverage report.
It shows the coverage rate of your new code by unit test cases in `./test/*`.

If the diff coverage rate is lower than **95%**, the CI check will fail and you will need to add unit test cases to
increase coverage again.

**Markdown linting:**

Automatic [Markdown](https://wikipedia.org/wiki/Markdown) and [CommonMark](https://commonmark.org/) linting are
performed for each PR. When an issue is found in any Markdown files,
the check will fail until you fix the issue.

The current linter used for Markdown is `markdownlint`, which uses the
[following rules](https://github.com/DavidAnson/markdownlint/blob/main/doc/Rules.md).

`markdownlint` can also be installed and run locally using the
[markdownlint extension](https://marketplace.visualstudio.com/items?itemName=DavidAnson.vscode-markdownlint) on
[Visual Studio Code](https://code.visualstudio.com/Download).

For more information, please refer to [markdownlint](https://github.com/DavidAnson/markdownlint),
[markdownlint-cli2](<https://github.com/DavidAnson/markdownlint-cli2>) and
[markdownlint-cli2-action](https://github.com/DavidAnson/markdownlint-cli2-action>).

**Spelling:**

Code and documentation spelling is performed for eah PR. When a spelling or
unknown word/acronym is detected, the CI check will fail.

***Spelling errors***
View the “Details” for a spell check and fix the misspelled words.

***New words or Acronyms***
Spell check may flag errors if it does not recognize a word.
The reason could be that the word is not familiar to the dictionary used or an unfamiliar acronym.

To get spell check to recognize this word, add it to the `.wordlist.txt` file, located at the root of the project.

***Special keywords***
If the word is not meant to be a dictionary word (see the Keyword examples below),
but is still valid technical terminology, wrap the word with the backtick (`) key.

***Keyword examples***

* File or folder names
* Commands or arguments
* Code blocks
* Names of executables or binaries

The spellcheck configuration is maintained at `.spellcheck.yaml`.
For more information, please refer to [PySpelling](https://facelessuser.github.io/pyspelling/>)
and [spellcheck-github-actions](https://github.com/rojopolis/spellcheck-github-actions>).

**Code Merging:**

After the steps above, the Quark team will review and eventually approve your PR. You can merge now.
Please use the "Squash and Merge strategy" to reduce the number of commits and keep the history clean.

If your code is merged into `main` or `release/*` branches, you will receive a regression test result by email.
If the regression test has errors related to your code, please fix it.

For more information about regression test, please refer to [CI Workflow](#ci-workflow)

## Writing documentation

**Documentation format:**

Quark uses [reStructuredText and Sphinx](https://www.sphinx-doc.org/en/master/usage/restructuredtext/index.html) as its
markup language. Thus, ensure that the newly added documentation files are in ".rst" format.

### Building documentation

Quark uses Sphinx to build the documentation and you can build it for local visualization.
The documentation is also also generated by the CI when you open/update a pull request.

To build the documentation, first build and install Quark.
Next, install the documentation build prerequisites.

```bash
pip install --upgrade pip
cd docs
./install_requirements.sh
./build.sh
```

The build processes generates ".html" pages from the `.rst` files and save them into `./_docs_build/html`.
To preview the documentation, open `./_docs_build/html/index.html` in your browser.

By default, `sphinx-build` do not fail the build when warnings are raised, and as a result some syntax errors silently causes rendering issues on the final documentation pages.
Common issues are headings length not matching the heading title, *.rst pages not being included by any table of content, etc.
You can set the `QUARK_DOC_FAIL_ON_WARNING=1` environment variable to fail the documentation build when warnings are raised.

The documentation builds both documentation pages under the ``./docs`` folder, but also the API pages based on Quark's
source code. The latter can take several minutes to build. In case you don't need to preview the API documentation,
users can run ``QUARK_SKIP_DOC_AUTOAPI=1 ./build.sh``, which will greatly reduce the build time.

## Branching strategy

The protected branches are `main`, `feature/*` and `release/*`.
You need to submit a PR (Pull Request) to update these branches.

**Main Branch**:

This branch should remain stable and ready for deployment at any time.
Only merge commits that have been thoroughly reviewed and tested are accepted here.

**Feature Branches (feature/\<description\>)**:

Feature branches are for the development of new features (e.g. `feature/AWRQ).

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

```bash
QUARK_VERSION="0.2.0"  # Assuming you want to download version 0.2.0.
wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}?lastModified" --insecure | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"

pip install amd_quark*.whl
```

**Install Latest Nightly Release**:

```bash
wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/main/nightly/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/main/nightly?lastModified" --insecure | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"

pip install amd_quark*.whl
```

**Install Previous Stable Releases**:

The process is identical to the latest stable release, but you must select an older version instead.

```bash
QUARK_VERSION="0.1.0"
wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/release/${QUARK_VERSION}?lastModified" --insecure | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"

pip install amd_quark*.whl
```

## CI Workflow

**Supported environment:**

* Python: 3.9
* Operating System: Linux (Ubuntu 20.04), Windows (Windows 11 Enterprise)
* Compute Platform: ROCm (6.1), CPU (AMD EPYC)

> **Note**: Only CPU is supported on Windows.

**CI Checks Triggered by PRs on `release/*` branches or `main` branch:**

| Action                | Event                        | Related scripts                                | Avg. Time |
|-----------------------|------------------------------|------------------------------------------------|-----------|
| CI Code linting       | check code format            |.pre-commit-config.yaml                         | 2min      |
| CI Docs               | build and deploy docs        | ./docs/build.sh                                | 2min      |
| CI Build and UnitTest | build whl and run unit tests | ./tools/ci/unit_test.sh ./test/run_all_test.sh | 9min      |

**CI Checks Triggered by PRs on `release/*` branch:**

| Action                      | Event                                                            | Related scripts                                                   | Avg. Time |
|-----------------------------|------------------------------------------------------------------|-------------------------------------------------------------------|-----------|
| CI Release Build and Upload | build whl, install whl, run unit test, upload whl to artifactory |./tools/packaging.sh ./tools/ci/unit_test.sh ./test/run_all_test.sh| 10min     |

**CI Nightly builds**:

| Action                            | Event                                                                                                                                       | Related scripts                                                                                                                                             | Avg. Time |
|-----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------|
| Nightly Main Build Upload and Reg | build whl, install whl, run unit test, upload whl to artifactory, run regression test of main branch, send mail notify, deploy test reports | ./tools/packaging.sh, ./tools/ci/unit_test.sh, ./test/run_all_test.sh, ./tools/ci/test.sh, internal_scripts in ./examples, ./tools/ci/analyze_reg_result.py | 3.5h      |
| Nightly Release Reg               | run regression test of release/* branch, send mail notify, deploy test reports                                                              | ./tools/ci/test.sh, internal_scripts in ./examples, ./tools/ci/analyze_reg_result.py                                                                        | 3.5h      |

## WiKi

The Quark [Wiki page](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/wiki) provides extra information,
including the official documentation page, code coverage reports and regression test report.

**Documentation:**

Quark documentation page includes the installation guide, user guide, API references, examples, etc.

**Coverage**:

The coverage test report shows the coverage of all code by unit test cases. If you have any concerns about the coverage
for a specific code file, you can click on that file, and the uncovered sections will be highlighted in red.

**Test Reports**:

The regression test report of Quark includes an overview, detailed information and the regression environment
with all log files.

For more information, please refer to [wiki](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/wiki)

## Issues

If you find a bug in the code/documentation, would like to request a new feature or any other inquiry,
please [open an issue](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues/new/choose).
The more information you provide, the faster we can resolve the issue.

## License

By contributing to Quark, you agree that your contributions will be licensed under the terms specified in the `LICENSE`
file located in the root directory of this source tree.

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
