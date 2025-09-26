import os
import re
import sys

import yaml

MAP_CONFIG_PATH = ".github/config/pr_title_path_map.yml"


def load_config(path):
    """Loads the path-to-prefix mapping from the YAML config file."""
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
        pr_prefix = rule["prefix"]
        if any(file.startswith(path_prefix) for file in files):
            found_prefixes.add(pr_prefix)

    return found_prefixes


def update_pr_title():
    """Main function to determine the new PR title."""
    modified_files = os.environ["MODIFIED_FILES"]
    pr_title = os.environ["PR_TITLE"]

    config = load_config(MAP_CONFIG_PATH)
    if not config:
        sys.exit(1)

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
                print("Prefixes are already correct. No change needed.")
        else:
            # If no prefix block exists, prepend the new one
            print(f"Adding prefixes '{final_prefix_str}'.")
            new_title = f"{final_prefix_str} {pr_title}"

    # 5. Set the output for the GitHub Action
    github_output_file = os.getenv("GITHUB_OUTPUT")
    with open(github_output_file, "a") as f:
        f.write(f"title={new_title}\n")


if __name__ == "__main__":
    update_pr_title()
