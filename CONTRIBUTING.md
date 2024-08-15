# Contributing to Quark
Welcome to the Quark project! We're excited to have you on board and look forward to your contributions. This document is designed to give you a clear understanding of the project's development process and how you can contribute effectively.

## How-to-contribute-to-Quark

1. Install Prerequisites:<br>
   Please follow the prerequisites instructions in [Installation Guide](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs/install.html).

2. Clone the Quark project and Create your own branch:<br>
   - Clone the repo, then create a new personal development branch or feature branch from the latest main branch, and set up a development environment.
   - About how to name the new branch, please refer to [Branching Strategy](#Branching-Strategy).<br>

     ```bash
     git clone https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark.git
     cd Quark
     git checkout -b a-new-branch-name
     pip install -e .
     ```

3. Develop in your branch:<br>

   - Code quality: <br>

     While working on your branch, please ensure code quality by running code linting and unit tests. These tests will also run in the CI when you open a pull request.

     How to run code linting test in your local environment:
     ```bash
     ./tools/pre_commit.sh
     ```

     How to run unit tests in your local environment:
     ```bash
     ./test/install_requirements.sh
     ./test/run_all_test.sh
     ```

   - If you add a new feature, or you think your code should be tested, please add related unit test cases in ./test/.

   - Documents must be updated if you've changed APIs, so that other contributors will know how to use new APIs according to docs. For more details about how to write, build and preview the documents, please take a look at [Writing-Document](#Writing-Document).<br>

   - Kindly reminder: Please rebase to the main branch regularly during development.
     ```bash
     git pull
     git rebase main
     ```

   - Push to your branch
     ```bash
     git push -u origin a-new-branch-name
     ```

4. Create a Pull Request :<br>

   - Summarize your contribution in the pull request title and description:<br>
    ☐ Use clear labels to categorize commits: [fix], [feat], [docs], [style], [refactor], [test].<br>
    ☐ Example: [feat][export]: Support internal format for quantized model.<br>
    ☐ **One story one commit**<br>
    ☐ If your pull request addresses an issue, please mention the issue number in the pull request description to make sure they are linked.<br>

   - CI Checks:<br>
   Each Pull Request will trigger several CI checks, including unit tests, code linting, build docs.<br>
   If any CI check fails, you will receive mail notifications. Please  check the link in this mail and fix the issues according to error logs.<br>
   All the triggered CI checks must pass before merging.<br>
   For more information about CI, please refer to [CI Workflow](#CI-Workflow)

   - If Needs Rebase:<br>
   If you see 'This branch is out-of-date with the base branch' in the PR status, it means the target branch of your PR has been updated after you created the PR. Please use 'Update with rebase' instead of 'Update branch' or 'Update with merge commit'.

   - Needs Reviewers:<br>
   Each PR must be reviewed by at least one other developer. <br>
   PRs involving collaborative code should include all relevant developers.
   About the codeowner rule, please refer to ./CODEOWNERS file.

   - Diff Coverage rate:<br>
   Your PR will receive a comment, which is a link of diff coverage report. It shows the coverage rate of your new code by unit test cases in ./test/*.<br>
   If the diff coverage rate is lower than **95%**, CI check will fail. So you need to add unit test cases.

   - Code Merging:<br>
   After the steps above, you can merge now. Please use the Squash and Merge strategy to reduce the number of commits and keep the history clean.

   - After Merging:<br>
   If your code is merged into main branch or release/* branch, you will receive regression test result mail at night. If the regression test has errors related to your code, please fix it.<br>
   For more information about regression test, please refer to [CI Workflow](#CI-Workflow)

## Writing-Document
  - Document format<br>
    Please ensure that the newly added documentation files are in '.rst' format.

  - How to build document in your local environment:<br>
    This check will also run in the CI when you open a pull request.
    ```bash
    pip install --upgrade pip
    cd docs
    ./install_requirements.sh
    ./build.sh
    ```
    Then documentation files in '.rst' format will be turned into '.html' format in ./_docs_build/html, and you can click ./_docs_build/html/index.html to preview its layout.

## Branching-Strategy

The protected branches are main, feature/* and release/*. You need to submit a PR (Pull Request) to update these branches.

**Main Branch**: <br>
This branch should remain stable and ready for deployment at any time, usually called main, master, or dev. Only merge commits that have been thoroughly reviewed are accepted here.

**Feature Branches (feature/\<description\>)**: <br>
These branches are for the development of new features or bug fixes. For example, use feature/AWRQ for specific features. If a feature involves multiple contributors, create a feature branch first.

**Release Branches (release/\<description\>)**: <br>
The release branch is created when the codebase is ready for a stable release. No new features should be added in this branch. After the release is completed, the release branch will be merged into main.

**Temporary Personal Development Branches**: <br>
Use the format username/work/\<description\> for personal tasks, such as luow/FP8_kv_cache. These branches will be deleted automatically after merging back to a longer-term branch or the main branch.

## CD-packages

CD workflow will build and upload whl package to artifactory.<br>

Here are instructions of how to download and install quark from artifactory, with stable release versions or unstable nightly versions.<br>

The stable versions are built from release/* branch, will be uploaded to artifactory on each push.<br>

The unstable versions are built from main branch, will be uploaded to artifactory once every night if there are code updates.<br>

**Install Latest Stable Version of Quark**:
  - download the latest package of release.

    ```bash
    wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/0.2.0/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/release/0.2.0?lastModified" --insecure | grep -o 'quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"
    ```

  - Install this whl package:
    ```bash
    pip install [quark whl package].whl
    ```

**Install Latest Unstable Version of Quark**:
  - download the latest package of main.

    ```bash
    wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/main/nightly/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/main/nightly?lastModified" --insecure | grep -o 'quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"
     ```

  - Install this whl package:
    ```bash
    pip install [quark whl package].whl
    ```

**Install Previous Stable Version of Quark**:<br>

   - download the latest package of release v0.1.0.

     ```bash
     wget --no-check-certificate "https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/0.1.0/$(curl -s "https://xcoartifactory/artifactory/api/storage/uai-pip-local/com/amd/quark/release/0.1.0?lastModified" --insecure | grep -o 'quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')"
     ```

   - Install this whl package:
     ```bash
     pip install [quark whl package].whl
     ```
## CI-Workflow

**Supported Envs in CI**:<br>

Python: 3.9

OS: Linux( Ubuntu 20.04 ), Windows( Windows 11 Enterprise )

Compute Platform: ROCm( 6.1 ), CPU( AMD EPYC )

> **Note**: Only CPU is supported on Windows.

**CI Checks Triggered by PRs**:<br>

| Action | Event | Related scripts | Time cost |
|----------|----------|----------|----------|
| CI Code linting | check code format |.pre-commit-config.yaml|2min|
| CI Docs | build and deploy docs |./docs/build.sh|2min|
| CI Build and UnitTest | build whl and run unit tests |./tools/ci/unit_test.sh ./test/run_all_test.sh|9min|

These actions are triggered by: <br>
push or pull request on feature/* branch, release/* branch or main branch; workflow_dispatch

| Action | Event | Related scripts | Time cost |
|----------|----------|----------|----------|
| CI Release Build and Upload | build whl, install whl, run unit test, upload whl to artifactory |./tools/packaging.sh ./tools/ci/unit_test.sh ./test/run_all_test.sh|10min|

This action is triggered by: <br>
push on release/* branch; workflow_dispatch

**CI Checks Scheduled Nightly**:<br>
| Action | Event | Related scripts | Time cost |
|----------|----------|----------|----------|
| Nightly Main Build Upload and Reg | build whl, install whl, run unit test, upload whl to artifactory, run regression test of main branch, send mail notify, deploy testreports |./tools/packaging.sh, ./tools/ci/unit_test.sh, ./test/run_all_test.sh, ./tools/ci/test.sh, internal_scripts in ./examples, ./tools/ci/analyze_reg_result.py|3.5h|
| Nightly Release Reg | run regression test of release/* branch, send mail notify, deploy testreports |./tools/ci/test.sh, internal_scripts in ./examples, ./tools/ci/analyze_reg_result.py|3.5h|


## WiKi
Quark wiki page now provides some useful links, including deployed github pages of docs, coverage reports and regression testreports of important branches.<br>

**Docs**: <br>
This is the Quark documentation page, including installation guide, user guide, APIs, examples, FAQ.

**Coverage**: <br>
This is the coverage test report of Quark.<br>
It shows the coverage of all code by unit test cases. If you have any concerns about the coverage for a specific code file, you can click on that file, and the uncovered sections will be highlighted in red.

**Test Reports**: <br>
This is the regression test report of Quark.<br>
It includes result overview, result details, regression environment and all logfiles.

For more information, please refer to [wiki](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/wiki)

## Issues

If you find a bug or find an issue in docs, or want a new feature, please open an issue at [create issuse](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues/new/choose) according to the templates.<br>


## License
By contributing to Quark, you agree that your contributions will be licensed under the terms specified in the LICENSE file located in the root directory of this source tree.

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
