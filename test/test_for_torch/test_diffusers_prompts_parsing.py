#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Tests for get_dataset_prompts in examples/torch/diffusers/quantize_diffusers.py.

These tests verify safe handling of malformed lines in prompt files.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "examples", "torch", "diffusers"),
)

from quantize_diffusers import get_dataset_prompts  # noqa: E402


class TestGetDatasetPrompts(unittest.TestCase):
    """Tests for get_dataset_prompts function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir)

    def _create_file(self, content):
        """Helper to create a temporary file with given content."""
        path = os.path.join(self.temp_dir, "prompts.txt")
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_valid_file_with_tabs(self):
        """Test parsing a valid file with tab-separated fields."""
        content = "header1\theader2\theader3\nfield1\tfield2\tprompt1\nfield1\tfield2\tprompt2\n"
        path = self._create_file(content)

        result = get_dataset_prompts(path)

        self.assertEqual(result, ["prompt1\n", "prompt2\n"])

    def test_malformed_line_with_insufficient_fields(self):
        """Test handling of lines with fewer than 3 tab-separated fields.

        With the bounds-check fix, malformed lines are skipped instead of
        raising IndexError.
        """
        content = (
            "header1\theader2\theader3\nfield1\tfield2\tprompt1\nmalformed_line_no_tabs\nfield1\tfield2\tprompt2\n"
        )
        path = self._create_file(content)

        result = get_dataset_prompts(path)
        self.assertEqual(result, ["prompt1\n", "prompt2\n"])

    def test_empty_line(self):
        """Test handling of empty lines."""
        content = "header1\theader2\theader3\nfield1\tfield2\tprompt1\n\nfield1\tfield2\tprompt2\n"
        path = self._create_file(content)

        result = get_dataset_prompts(path)
        self.assertEqual(result, ["prompt1\n", "prompt2\n"])

    def test_line_with_only_one_tab(self):
        """Test handling of lines with only one tab (2 fields)."""
        content = "header1\theader2\theader3\nfield1\tfield2\nfield1\tfield2\tprompt1\n"
        path = self._create_file(content)

        result = get_dataset_prompts(path)
        self.assertEqual(result, ["prompt1\n"])

    def test_skips_header_line(self):
        """Test that the first line (header) is skipped."""
        content = "header1\theader2\theader_prompt\nfield1\tfield2\tprompt1\n"
        path = self._create_file(content)

        result = get_dataset_prompts(path)
        # Should only contain prompt1, not header_prompt
        self.assertEqual(result, ["prompt1\n"])

    def test_all_malformed_lines(self):
        """Test file where all data lines are malformed."""
        content = "header1\theader2\theader3\nno_tabs_here\nalso_no_tabs\n"
        path = self._create_file(content)

        result = get_dataset_prompts(path)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
