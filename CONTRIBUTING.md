# Contributing to Quark
Welcome to the Quark project! We're excited to have you on board and look forward to your contributions. This document is designed to give you a clear understanding of the project's development process and how you can contribute effectively.

## Branching Strategy

**Main Branch (main or master)**: This branch should remain stable and ready for deployment at any time. Only merge commits that have been thoroughly reviewed are accepted here..

**Feature Branches (feature/\<description\>)**: These branches are for the development of new features or bug fixes. For example, use feature/AWRQ for specific features. If a feature involves multiple contributors, create a feature branch first.

**Temporary Personal Development Branches**: Use the format username/work/\<description\> for personal tasks, such as luow/FP8_kv_cache. Delete these branches immediately after merging back to a longer-term branch or the main branch.

## Pull Requests
1. Branch Creation:<br>
   Create a new personal development branch or feature branch from the latest main branch.<br>
2. Routine Development:<br>
    Commit your progress regularly on your personal development branches.
    Regularly **rebase(do not merge)** with the main branch to stay updated.<br>

3. Pre-Commit Checks:<br>
    - Run the following script in the project's root directory to ensure code quality:
        ```bash
        ./tools/pre_commit.sh
        ```
    - Configure hooks for mypy for type checking and flake8 for enforcing coding style and checking syntax errors. Resolve any issues before committing.<br>
    - To temporarily disable hooks, use the SKIP environment variable:
        ```bash
        SKIP=flake8,mypy git commit -m "My commit message"
        ```
    - For advanced usage, please refer to [pre-commit](https://pre-commit.com/).

4. Unit testing:<br>
    - Use pytest as the default testing framework for the project. Install pytest with:
        ```shell
        pip install pytest
        ```
    - All test suites are located in the test folder and start with test_. Run the entire test suite with:
        ```shell
        ./test/run_all_test.sh
        ```
5. Commit Message Description:<br>
    - Use clear labels to categorize commits: [fix], [feat], [docs], [style], [refactor], [test].<br>
    - Example: [feat][export]: Support internal format for quantized model.<br>
    - **One story one commit**

6. Code Merging:<br>
    Upon completion of development, submit a PR to the target branch, using the Squash and Merge strategy to reduce the number of commits and keep the history clean. PR must pass automated tests and be reviewed by at least one colleague.

7. Branch Cleanup:<br>
    After merging, promptly remove the temporary development branch to keep the repository clean and manageable.

**Note**:<br>
    1. If you've added code that should be tested, add tests.<br>
    2. If you've changed APIs, update the documentation.<br>
    3. Ensure the test suite passes.<br>


## Code Review
Each PR must be reviewed by at least one other developer. PRs involving collaborative code should include all relevant developers.


## Issues
Use GitHub issues to track public bugs. Provide clear descriptions and instructions for reproducing the issue.

## License
By contributing to Quark, you agree that your contributions will be licensed under the terms specified in the LICENSE file located in the root directory of this source tree.
