#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Script responsible for syncing the private version of AMD Quark with its public version.

This is required because there are files that are not needed or allowed to be hosted outside AMD's environment,
e.g., CI/CD scripts which contains internal server names, internal documentation, etc.

Usage on Linux:

```shell
    cd /path/to/quark/
    python tools/ci/sync_repo_with_filter.py --overwrite-destination --source-dir `pwd` --destination-dir /path/to/public/quark/
```

To get help, run the following:

```shell
    python tools/ci/sync_repo_with_filter.py --help
```
"""

import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
from typing import List
from pathlib import Path


def _load_repo_filter_config(filepath: str = None) -> dict:
    """Load the repo filter configuration from a JSON file.

    Args:
        filepath: The path to the JSON file.
    Returns:
        A dictionary representing the JSON data.
    """

    filepath = filepath or os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "sync_repo_with_filter.json"
    )

    data = None
    try:
        with open(filepath, "r") as f:
            data = json.load(f)
            logger.debug(f"Repository filter configuration loaded from {filepath}:\n{data}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: File not found at {filepath}")
    except json.JSONDecodeError:
        raise json.JSONDecodeError(f"Error: Invalid JSON format in {filepath}")
    return data


def find_files_and_folders_by_pattern(root_dir: str,
                                      pattern: str = None,
                                      expand_folders_to_files: bool = False
                                      ) -> List[str]:
    """Recursively searches for files and/or folders matching a given pattern.

    The pattern can include glob as per Python's glob module.

    Example, assuming a folder structure like this:
        root_dir/
        ├── examples
        │   ├── onnx
        │   │   ├── __init__.py
        │   │   └── internal_scripts
        │   │       └── run.sh
        │   └── torch
        │       └── language_modeling
        │           ├── llm_eval
        │           │   └── internal_scripts
        │           │       ├── quantize_quark.py
        │           │       └── run.sh
        │           ├── llm_pruning
        │           │   └── internal_scripts
        │           │       ├── prune_quark.py
        │           │       └── run.sh
        │           ├── llm_qat
        │           │   └── internal_scripts
        │           │       └── run.sh
        │           └── llm_ptq
        │               └── internal_scripts
        │                   └── run.sh
        └── quark
            ├── __init__.py
            └── torch
                ├── diffusers
                │   └── internal_scripts
                │        └── run.sh
                └── vision
                    └── internal_scripts
                        └── run.sh

        find_files_and_folders_by_pattern(root_dir, "examples/**/internal_scripts") should return the following:
        ['examples/onnx/internal_scripts',
        'examples/torch/language_modeling/llm_eval/internal_scripts',
        'examples/torch/language_modeling/llm_pruning/internal_scripts',
        'examples/torch/language_modeling/llm_qat/internal_scripts',
        'examples/torch/language_modeling/llm_ptq/internal_scripts',
        ]

    Args:
        root_dir: The root directory to start the search from.
        pattern: A glob pattern to match file or folder names. When None, all folders are returned.
        expand_folders_to_files: A flag to expand folders to files. When True, folders are recursively expanded to list all its files.

    Returns:
        A list of paths to the matching files and/or folders.
    """
    root_path = Path(root_dir)
    if not root_path.is_dir():
        raise ValueError(f"{root_dir} is not a valid directory.")

    # Catches everything, no filter
    if pattern is None:
        logger.debug("Pattern not defined during search. Using **/* by default")
        pattern = "**/*"

    # Expand glob of all patterns before doing pattern matching
    matching_paths = []
    full_pattern = os.path.join(root_dir, pattern)
    for item in glob.glob(full_pattern, recursive=True, include_hidden=True):
        if expand_folders_to_files and os.path.isdir(item):
            # if "examples/onnx/internal_scripts" in item:
            for file in glob.glob(
                os.path.join(item, "**/*"), recursive=True, include_hidden=True
            ):
                if os.path.isfile(file):
                    matching_paths.append(os.path.relpath(file, root_dir))
        else:
            matching_paths.append(os.path.relpath(item, root_dir))
    return matching_paths


def copy_file_os_independent(source: str, destination: str) -> None:
    """Copies a file from source to destination, handling OS differences.

    Args:
        source: The source file path.
        destination: The destination file path.
    Raises:
        FileNotFoundError: If the source file is not found.
        PermissionError: If user has no access to either source or destination.
        Exception: For any other unexpected errors.
    """

    try:
        shutil.copy2(source, destination)
        logger.debug(f"Copying {source} --> {destination}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: Source file {source} not found.")
    except PermissionError:
        raise PermissionError(f"Error: Permission denied to access {source} or {destination}.")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {e}")

def list_files_and_folders_by_patterns(root_dir: str,
                                       include_patterns: List[str],
                                       exclude_patterns: List[str],
                                       ) -> List[str]:
    """Lists all files within root die that are also in include_patterns and not in exclude_patterns.

    Args:
        root_dir: The root directory to start the search from.
        include_patterns: A list of glob patterns to match file or folder names.
        exclude_patterns: A list of glob patterns to exclude file or folder names.
        expand_folders_to_files: A flag to expand folders to files.

    Returns:
        A list of paths to the matching files and/or folders.
    """

    # First we get all files that must be included in the root_dir
    include_matching_paths = []
    for pattern in include_patterns:
        include_matching_paths += find_files_and_folders_by_pattern(
            root_dir, pattern, expand_folders_to_files=True
        )
    logger.info(f"Matching paths for pattern {pattern}:\n{include_matching_paths}")

    # Second we get all files that must be removed from root_dir
    exclude_matching_paths = []
    for pattern in exclude_patterns:
        exclude_matching_paths += find_files_and_folders_by_pattern(
            root_dir, pattern, expand_folders_to_files=True
        )
    logger.info(f"Excluded paths for pattern {pattern}:\n{exclude_matching_paths}")

    # Lastly, returns a consolidated list of included files within root_dir not in the exclusion list
    consolidated_list = [
        path for path in include_matching_paths if path not in exclude_matching_paths
    ]
    logger.debug(f"Consolidated list (matching - excluded):\n{consolidated_list}")
    return consolidated_list


def is_git_repository(path: str) -> bool:
    """Checks if the given path is a Git repository.

    Args:
        path: The path to check.

    Returns:
        True if the path is a Git repository, False otherwise.
    """
    try:
        # Check if .git directory exists
        git_dir = os.path.join(path, ".git")
        if os.path.isdir(git_dir):
            return True

        # Alternative check using git command (more robust)
        subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=path,
            check=True,
            capture_output=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def copy_files_with_same_folder_structure(root_dir: str,
                                          matched_source_files: List[str],
                                          destination_folder: str,
                                          copy_to_git_repo_only: bool = False,
                                          overwrite_destination: bool = False,
                                          ) -> None:
    """Copy matched_source_files from root_dir into destination_folder.

    Args:
        root_dir: The root directory to start the search from.
        matched_source_files: A list of paths to the matching files and/or folders.
        destination_folder: The destination folder to copy the files to. Folder must be empty.
        copy_to_git_repo_only: When true, the files are copied only if destination_folder is a GIT repository.
        overwrite_destination: When true, the files are copied even if the destination folder already exists.
    Raises:
        ValueError: If root_dir or its files do not exist.
        ValueError: If destination_folder is not empty.
        ValueError: If destination_folder is not a Git repository.
    """
    if not os.path.exists(root_dir):
        raise ValueError(f"Root directory {root_dir} does not exist.")

    if not overwrite_destination and os.path.exists(destination_folder) and len(os.listdir(destination_folder)) > 0:
        logger.warning(f"Destination folder {destination_folder} is not empty.")

    if copy_to_git_repo_only and not is_git_repository(destination_folder):
        raise ValueError(f"Destination folder {destination_folder} is not a Git repository.")

    for file in matched_source_files:
        source_path = os.path.join(root_dir, file)
        destination_path = os.path.join(destination_folder, file)
        if not os.path.exists(source_path):
            raise ValueError(f"Source file {source_path} does not exist.")

        os.makedirs(os.path.dirname(destination_path), exist_ok=True)
        copy_file_os_independent(source_path, destination_path)


def main():
    parser = argparse.ArgumentParser(
        description="List excluded files based on patterns and a root directory."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        required=True,
        help="The source repository directory to copy from.",
    )
    parser.add_argument(
        "--destination-dir",
        type=str,
        required=True,
        help="The destination directory to copy the new repo to.",
    )
    parser.add_argument("--overwrite-destination", action="store_true", help="Overwrite the destination directory if it exists.")
    args = parser.parse_args()

    if not os.path.exists(args.source_dir):
        raise ValueError(f"Source directory {args.source_dir} does not exist.")

    source_dir = Path(args.source_dir).absolute()
    if not source_dir.is_dir():
        raise ValueError(f"{source_dir} is not a valid folder")

    json_data = _load_repo_filter_config()
    include_patterns = json_data["include_patterns"]
    exclude_patterns = json_data["exclude_patterns"]

    matched_source_files = list_files_and_folders_by_patterns(
        source_dir, include_patterns, exclude_patterns
    )

    copy_files_with_same_folder_structure(
        root_dir=source_dir,
        matched_source_files=matched_source_files,
        destination_folder=args.destination_dir,
        copy_to_git_repo_only=True,
        overwrite_destination=args.overwrite_destination,
    )

if __name__ == "__main__":
    log_level = os.environ.get('LOG_LEVEL', 'DEBUG').upper()
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=log_level)
    main()
