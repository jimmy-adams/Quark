import os
import unittest
from unittest.mock import mock_open, patch

import update_pr_title_based_on_paths

# This is a sample of what the YAML config would be loaded as.
# We use this to simulate Github Actions PR creation events
MOCK_YAML_CONFIG = [
    {"path": ".github/workflows/", "prefix": "[CI]"},
    {"path": "docs/", "prefix": "[docs]"},
    {"path": "src/backend/", "prefix": "[BE]"},
    {"path": "src/contrib/", "prefix": "[contrib]"},
    {"path": "src/contrib/external/", "prefix": "[external]"},
    {"path": "src/frontend/", "prefix": "[FE]"},
    {"path": "tests/", "prefix": "[tests]"},
]


class TestUpdateTitle(unittest.TestCase):
    def setUp(self):
        """Set up a mock for the GITHUB_OUTPUT file."""
        self.mock_github_output = ""

    def _update_pr_title_with_mocks(self, mock_env, mock_config):
        """Helper function to run the script's update_pr_title_based_on_paths.update_pr_title() with mocked dependencies."""

        # Reset mock output at the beginning of each call to ensure isolation
        self.mock_github_output = ""

        # This function will be the new implementation for open()
        def _mock_open(path, *args, **kwargs):
            """This function will be the new implementation for open()

            When the script tries to open the .github/config/pr_title_path_map.yml map file, returns a mock map config.
            This is how we mock the `path: prefix` mapping to the unit tests.

            When the script tries to open the GITHUB_OUTPUT file to write the output, use a custom mock
            that lets us capture what's written to it. This is how we can check the script returned result.
            """
            if path == update_pr_title_based_on_paths.MAP_CONFIG_PATH:
                return mock_open(read_data=mock_config)()
            elif path == os.getenv("GITHUB_OUTPUT"):

                class MockFile:
                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc_val, exc_tb):
                        pass

                    def write(self, content):
                        self.test_instance.mock_github_output += content

                # We need to link the test instance to the mock file
                mock_file = MockFile()
                mock_file.test_instance = self
                return mock_file
            else:
                # For any other file, fall back to the default mock_open behavior
                return mock_open()()

        # Mock the environment variables, the yaml.safe_load, and the open function
        with (
            patch.dict("os.environ", mock_env),
            patch("yaml.safe_load", return_value=MOCK_YAML_CONFIG),
            patch("builtins.open", side_effect=_mock_open),
        ):
            update_pr_title_based_on_paths.update_pr_title()

        # Return the captured output title
        if "title=" in self.mock_github_output:
            return self.mock_github_output.split("=")[1].strip()
        return None  # Should not happen in a successful test

    def test_add_single_prefix(self):
        """Adds a single prefix to a title with no prefixes."""
        env = {"MODIFIED_FILES": "docs/guide.md", "PR_TITLE": "Add new guide"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[docs] Add new guide")

    def test_add_multiple_prefixes(self):
        """Adds multiple, sorted prefixes to a title with no prefixes."""
        env = {"MODIFIED_FILES": "src/frontend/app.js docs/api.md", "PR_TITLE": "Full stack feature"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[FE][docs] Full stack feature")

    def test_merge_with_unrelated_prefix(self):
        """Adds required prefixes while preserving a manual one like [WIP]."""
        env = {"MODIFIED_FILES": "src/backend/server.py", "PR_TITLE": "[WIP] New API endpoint"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[BE] [WIP] New API endpoint")

    def test_merge_with_unrelated_prefix_without_separator(self):
        """Adds required prefixes while preserving a manual one like [my-tmp] without a separator."""
        env = {"MODIFIED_FILES": "src/backend/server.py", "PR_TITLE": "[my-tmp]New API endpoint"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[BE] [my-tmp] New API endpoint")

    def test_add_missing_prefix_to_existing_block(self):
        """Adds a missing prefix to an existing block of managed prefixes."""
        env = {"MODIFIED_FILES": "src/backend/server.py docs/api.md", "PR_TITLE": "[docs] Update docs and API"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[BE][docs] Update docs and API")

    def test_no_change_if_prefixes_are_correct_with_upper_case_prefix(self):
        """Does not change the title if all required prefixes are already present."""
        env = {"MODIFIED_FILES": "src/frontend/app.js", "PR_TITLE": "[FE] Update component"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[FE] Update component")

    def test_no_change_if_prefixes_are_correct_with_lower_case_prefix(self):
        env = {
            "MODIFIED_FILES": "docs/source/index.rst pyproject.toml quark/experimental/cli/main.py quark/experimental/cli/requirements.txt",
            "PR_TITLE": "[CLI][docs][feat][onnx] Add first pass for quark onnx adapter",
        }
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[docs] [CLI][feat][onnx] Add first pass for quark onnx adapter")

    def test_no_change_if_multiple_prefixes_are_correct(self):
        """Does not change the title if multiple prefixes are present and correct."""
        env = {"MODIFIED_FILES": "src/frontend/app.js docs/api.md", "PR_TITLE": "[docs][FE] Full stack feature"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[docs][FE] Full stack feature")

    def test_multiple_matched_prefixes(self):
        """Adds all required prefixes for a directory with multiple matching prefixes."""
        env = {"MODIFIED_FILES": "src/contrib/external/app.js", "PR_TITLE": "[my_tag] external update"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, "[contrib][external] [my_tag] external update")

    def test_no_relevant_files_changed(self):
        """Does not change the title if no files match the config rules."""
        original_title = "Just a refactor in a non-mapped area"
        env = {"MODIFIED_FILES": "internal/utils/helpers.py", "PR_TITLE": original_title}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, original_title)

    def test_empty_modified_files_string(self):
        """Does not change the title if the modified_files string is empty."""
        original_title = "Some Title"
        env = {"MODIFIED_FILES": "", "PR_TITLE": original_title}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        self.assertEqual(new_title, original_title)

    def test_sort_order_is_consistent(self):
        """Ensures prefixes are always sorted, regardless of input order."""
        env = {"MODIFIED_FILES": "docs/api.md src/frontend/app.js", "PR_TITLE": "Full stack feature"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        # Note the alphabetical sort order of prefixes
        self.assertEqual(new_title, "[FE][docs] Full stack feature")

        env = {"MODIFIED_FILES": "src/frontend/app.js docs/api.md", "PR_TITLE": "Full stack feature"}
        new_title = self._update_pr_title_with_mocks(env, "config_yaml_content")
        # Note the alphabetical sort order of prefixes
        self.assertEqual(new_title, "[FE][docs] Full stack feature")


if __name__ == "__main__":
    unittest.main()
