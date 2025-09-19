#!/usr/bin/env python3

# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import os
import re
import subprocess


def set_output(name: str, val: str) -> None:
    # if the version of runner is higher than 2.297.0, will use 'GITHUB_OUTPUT', otherwise it will use 'set-output name'.
    # more details: https://github.blog/changelog/2022-10-11-github-actions-deprecating-save-state-and-set-output-commands/
    if os.getenv("GITHUB_OUTPUT"):
        with open(str(os.getenv("GITHUB_OUTPUT")), "a") as env:
            print(f"{name}={val}", file=env)
    else:
        print(f"::set-output name={name}::{val}")


def detect_changed_files(event_name: str, ref_name: str, head_ref: str, base_ref: str) -> None:
    if event_name == "pull_request":
        changed_files = (
            subprocess.check_output(["git", "diff", "--name-only", f"origin/{base_ref}", "HEAD"])
            .decode("utf-8")
            .strip()
        )
    elif event_name == "push":
        changed_files = subprocess.check_output(["git", "diff", "--name-only", "HEAD^", "HEAD"]).decode("utf-8").strip()

    print("Changed files:\n", changed_files)

    if re.search(r"^(quark/|test/|setup\.py$|requirements\.txt$|.*\.yml|tools/ci/)", changed_files, re.MULTILINE):
        print("Changes detected in specified paths, running this workflow...")

        if re.search(
            r"^(quark/|test/|setup\.py$|requirements\.txt$|.*\.yml|tools/ci/)", changed_files, re.MULTILINE
        ) and not re.search(r"^(quark/onnx|test/test_for_onnx)", changed_files, re.MULTILINE):
            if re.search(
                r"^(quark/|test/|setup\.py$|requirements\.txt$|.*\.yml|tools/ci/)", changed_files, re.MULTILINE
            ) and not re.search(r"^(quark/torch|test/test_for_torch)", changed_files, re.MULTILINE):
                print(
                    "Changed files are in quark/ or test/ or setup.py or requirements.txt or .*.yml or tools/ci/, so running full unit tests"
                )
                target = "all"
            else:
                print("All changed files are in quark/torch or test/test_for_torch, running quark/torch unit tests")
                target = "torch"
        else:
            print("All changed files are in quark/onnx or test/test_for_onnx, so running quark/onnx unit tests")
            target = "onnx"
    else:
        print(
            "No changed files in quark/ or test/ or setup.py or requirements.txt or .*.yml or tools/ci/, so skip unit tests"
        )
        target = "false"

    return target


def main() -> None:
    event_name = os.getenv("EVENT_NAME")
    ref_name = os.getenv("REF_NAME")
    head_ref = os.getenv("HEAD_REF")
    base_ref = os.getenv("BASE_REF")
    if event_name == "pull_request":
        branch = head_ref
        target = detect_changed_files(event_name, ref_name, head_ref, base_ref)
    elif event_name == "push":
        branch = ref_name
        target = detect_changed_files(event_name, ref_name, head_ref, base_ref)
    else:
        branch = ref_name
        target = "all"
    print(f"detect_changed_files result: branch is {branch}, target is {target}")
    set_output("branch", branch)
    set_output("target", target)


if __name__ == "__main__":
    main()
