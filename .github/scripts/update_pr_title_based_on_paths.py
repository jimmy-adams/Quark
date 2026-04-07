# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import re
import sys
import textwrap

import yaml

MAP_CONFIG_PATH = ".github/config/pr_metadata_path_map.yml"


def load_config(path):
    """Loads the path-to-prefix/label mapping from the YAML config file."""
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found at '{path}'", file=sys.stderr)
        return None
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}", file=sys.stderr)
        return None


def get_required_prefixes(modified_files, config):
    """Determines all required PR prefixes based on the files modified."""
    files = modified_files.split()
    found_prefixes = set()

    for rule in config:
        path_prefix = rule["path"]
        if "prefix" in rule:  # Only process rules that have a prefix defined
            pr_prefix = rule["prefix"]
            if any(file.startswith(path_prefix) for file in files):
                found_prefixes.add(pr_prefix)

    return found_prefixes


def get_required_labels(modified_files, config):
    """Determines all required PR labels based on the files modified."""
    files = modified_files.split()
    found_labels = set()

    # Sort rules by path length (descending) to match most specific paths first
    sorted_rules = sorted(config, key=lambda x: len(x["path"]), reverse=True)

    for file in files:
        # Find the most specific (longest) matching path for this file
        for rule in sorted_rules:
            path_prefix = rule["path"]
            if file.startswith(path_prefix) and "label" in rule:
                found_labels.add(rule["label"])
                break  # Use the most specific match only

    return found_labels


def update_pr_title(modified_files, pr_title, config):
    """Updates the PR title with required prefixes."""
    # 1. Get the set of prefixes required by the file changes
    required_prefixes = get_required_prefixes(modified_files, config)

    # 2. Find and extract the set of prefixes already in the title
    prefix_block_pattern = r"^((\[[A-Za-z\-_]+\])+)\s*"
    match = re.match(prefix_block_pattern, pr_title)
    existing_prefixes = set()
    if match:
        existing_prefix_block = match.group(1)
        existing_prefixes = set(re.findall(r"(\[[A-Za-z\-_]+\])", existing_prefix_block))

    # 3. Merge the two sets to get the final list of prefixes
    # The union operation automatically handles duplicates
    final_prefixes = required_prefixes.union(existing_prefixes)

    new_title = pr_title

    if final_prefixes:
        # 4. Create new tags, combine with the existing prefix strings
        # The sort order of prefixes is done in two groups: first the required prefixes
        # and then any existing prefixes. This enforces a consistent order for the prefixes
        # that are required by the file changes, while still preserving any additional context
        # provided by the user.
        final_required_prefixes = final_prefixes.intersection(required_prefixes)
        final_optional_prefixes = final_prefixes.difference(final_required_prefixes)
        final_prefix_str = "".join(sorted(required_prefixes))
        if final_optional_prefixes:
            if final_prefix_str:
                final_prefix_str += " "
            final_prefix_str += "".join(sorted(final_optional_prefixes))

        if match:
            # If a prefix block already exists, replace it with the new merged block
            existing_prefix_block = "".join(sorted(existing_prefixes))
            if final_prefix_str != existing_prefix_block:
                print(f"Updating prefixes to '{final_prefix_str}'.")
                clean_title = pr_title[len(match.group(0)) :]
                new_title = f"{final_prefix_str} {clean_title}"
            else:
                print(f"Prefixes are already correct ({final_prefix_str}). No change needed.")
        else:
            # If no prefix block exists, prepend the new one
            print(f"Adding prefixes '{final_prefix_str}'.")
            new_title = f"{final_prefix_str} {pr_title}"

    # Set the output for the GitHub Action
    github_output_file = os.getenv("GITHUB_OUTPUT")
    if github_output_file:
        with open(github_output_file, "a") as f:
            f.write(f"title={new_title}\n")

    return new_title


def update_pr_labels(modified_files, config):
    """Updates the PR labels based on modified files."""
    # Get the set of labels required by the file changes
    required_labels = get_required_labels(modified_files, config)

    if required_labels:
        labels_str = ",".join(sorted(required_labels))

        print(f"Required labels based on modified files: {labels_str}")

        # Set the output for the GitHub Action
        github_output_file = os.getenv("GITHUB_OUTPUT")
        if github_output_file:
            with open(github_output_file, "a") as f:
                f.write(f"labels={labels_str}\n")

        return labels_str
    else:
        print("No labels required based on modified files.")
        # Set empty output
        github_output_file = os.getenv("GITHUB_OUTPUT")
        if github_output_file:
            with open(github_output_file, "a") as f:
                f.write("labels=\n")

        return ""


def main(mode: str, config: str = MAP_CONFIG_PATH):
    # Load configuration
    config = load_config(config)
    if not config:
        sys.exit(1)

    # Get required environment variables
    modified_files = os.environ.get("MODIFIED_FILES")
    if not modified_files:
        modified_files = ""

    if mode == "title":
        pr_title = os.environ.get("PR_TITLE")
        if not pr_title:
            print("Error: PR_TITLE environment variable is required for title mode", file=sys.stderr)
            sys.exit(1)

        new_title = update_pr_title(modified_files, pr_title, config)
        print(f"New title: {new_title}")

    elif mode == "labels":
        labels = update_pr_labels(modified_files, config)
        if labels:
            print(f"Labels: {labels}")
        else:
            print("No labels to add")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Update PR metadata (titles and labels) based on modified file paths.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Examples:
            # Update PR title based on modified files
            python update_pr_metadata_based_on_paths.py --mode title

            # Update PR labels based on modified files
            python update_pr_metadata_based_on_paths.py --mode labels

            Environment variables required:
            MODIFIED_FILES: Space-separated list of modified file paths
            PR_TITLE: Current PR title (required only for --mode title)
            GITHUB_OUTPUT: Path to GitHub Actions output file (optional)
            """
        ),
    )

    parser.add_argument(
        "--mode",
        choices=["title", "labels"],
        required=True,
        help="Operation mode: 'title' to update PR title prefixes, 'labels' to update PR labels",
    )

    parser.add_argument(
        "--config", default=MAP_CONFIG_PATH, help=f"Path to configuration file (default: {MAP_CONFIG_PATH})"
    )

    args = parser.parse_args()

    main(args.mode, args.config)
