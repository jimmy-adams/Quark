# Release pipeline of Quark

Quark project will release roughly on a one month cadence. So we can flow this the guidance doc, to release Quark project.
There are several important time points before and after the release. This document will list what needs to be done according to these time points.

## Before-Release

All preparations before release should be done on internal GHE and servers.

1. CI Code freeze
    * One week before the official code freeze, CI code freeze is required, to make sure the CI is stable for the rest of the release process.
2. Code freeze && Create release branch
    * Create a new release branch. Choose main branch as Source, create a new release branch, named by the number in `./quark/version.txt` file
    * When a release/* branch is created, contributors will receive a mail notification. ( TODO, Not ready yet.)
    * When a release/* branch is created, a release tracker issue will be created at the same time. ( TODO, Not ready yet.)
3. Update the version in main branch
    * Determine version (X.Y.Z) for the **NEXT** release.
    * Update the version number in `./quark/version.txt` file with a single commit on main branch.
4. Legal scan
    * Request a legal scan for the new release branch.
    Contact the Product Manager, provide the repository, branch, and code freeze date, and request a legal scan.
5. Fix issues on main branch and use cherry pick to sync it to release
    * During a release cycle, fixes are often necessary to solve the issues in regressions, legal scan and more. For changes that need to be included in a release after the release branch has been cut, we can use cherry-pick tracker
    * Note that since the release branch has been cut, new features will not be accepted. Only bug fixes are allowed in cherry-pick process.
        * How to use cherry-pick:
            * Submit a PR on the main branch:
                * Ensure you are on the `main` branch, create a new branch
                * Commit your changes and push them to the remote repository.
                * Create a PR (Pull Request) on GitHub.
                * Once the review is approved, successfully merge the PR into the `main` branch.
            * Submit a PR on the release branch and include the main branch PR link:
                * Ensure you are on the `release` branch, then checkout a new branch and pick the commit you wanted:

                ```bash
                git checkout <your-new-branch>
                git cherry-pick <the-main-branch-commit-hash-you-want-to-pick>
                ```

                * Resolve any conflicts.
                * Push the changes to the remote repository and create a new PR, add the `main` branch PR link in PR's description.
                * Once the review is approved, successfully merge the PR into the `release` branch.
6. Full test
    * Full regression tests are required, including all the cases now, running on all the supported platforms as this list:

    | Manufacturer     | Operating System | Processor Type | Supported or not |
    |------------------|------------------|----------------|------------------|
    | AMD              | Linux            | GPU            |      ✔           |
    | NVIDIA           | Linux            | GPU            |      ✔           |
    | AMD              | Linux            | CPU            |      ✔           |
    | INTEL            | Linux            | CPU            |      ✔           |
    | AMD              | Windows          | CPU            |      ✔           |
    | INTEL            | Windows          | CPU            |      ✔           |
    | AMD              | Windows          | GPU            |      ✘           |
    | NVIDIA           | Windows          | GPU            |      ✘           |

7. Prepare introductions for the new features of this version
    * Prepare the new features note, this introduction document will also be released, Quark users can know what is new in this release. So please invite all contributing teams to review it to ensure its quality.
    * Clear the out-of-date introductions in `./docs/source/whats_new.rst` file, add new introduction texts into `./docs/source/whats_new.rst` file and `docs/source/release_note.rst` file.
8. Ready for release

## Official Release

We need to release docs and sources from internal GHE to external github, and release wheel packages to artifactory for internal users.

1. Release in internal Github Enterprise
    * Publish release and create a tag for this release branch, using the introduction texts in `./docs/source/whats_new.rst` file as release describe.
2. Release docs to external github
  The external github repo of documents is: https://github.com/amd/quark-documentation
    * Publish all the files in `./docs` in internal GHE to the `./docs` in external github repo. (TODO , maybe can be done automatically with an action. and needs a token with permission to external github)

## After Release

1. If major bugs reported
    * After release, if internal users reported significant bugs, we can update codes on release branch and provide them the new wheel package. needs full regression test. do not need legal scan, do not need release docs.

<!--
## License
Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
