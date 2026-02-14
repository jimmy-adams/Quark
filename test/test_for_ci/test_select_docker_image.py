# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Unit tests for Docker image selection functionality.

This module contains comprehensive unit tests for the dynamic Docker image
selection system, including:
- Normalization functions
- Specificity calculation
- Mapping matching logic
- Image selection with public/private preference
- Error handling for ambiguous matches and missing images
- CLI interface testing

The tests use mocking to avoid dependencies on actual YAML files and
external Docker operations.
"""

import os
import sys
import unittest
from io import StringIO
from unittest.mock import mock_open, patch

import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.github/scripts/select_docker_image"))
)

import select_docker_image as select_docker_image

# Mock YAML mapping data for testing
MOCK_YAML_MAPPING = {
    "description": "Test mapping",
    "mappings": [
        {
            "accelerator_version": "rocm-7.1.1",
            "os_version": "ubuntu-24.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.1",
            "onnxruntime_version": None,
            "transformers_version": None,
            "registry": "docker.io",
            "image": "rocm/pytorch",
            "tag": "rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.9.1",
            "is_public": True,
            "description": "Public ROCm PyTorch image for ROCm 7.1.1",
        },
        {
            "accelerator_version": "rocm-6.4",
            "os_version": "ubuntu-22.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.0",
            "onnxruntime_version": "1.22.2",
            "transformers_version": "4.57",
            "registry": "xcoartifactory.xilinx.com/uai-docker-local",
            "image": "amd_quark",
            "tag": "latest-rocm6.4-base-py3.12-torch2.9.0-onnxruntime1.22.2-ubuntu22.04",
            "is_public": False,
            "description": "Private Quark image for ROCm 6.4 with latest versions",
        },
        {
            "accelerator_version": "rocm-6.4",
            "os_version": "ubuntu-22.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.0",
            "onnxruntime_version": None,  # matches any
            "transformers_version": None,  # matches any
            "registry": "xcoartifactory.xilinx.com/uai-docker-local",
            "image": "amd_quark",
            "tag": "latest-rocm6.4-base-py3.12-torch2.9.0-ubuntu22.04",
            "is_public": False,
            "description": "Private Quark image for ROCm 6.4 without optional versions",
        },
        {
            "accelerator_version": "cpu",
            "os_version": "ubuntu-22.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.0",
            "onnxruntime_version": "1.22.2",
            "transformers_version": "4.57",
            "registry": "xcoartifactory.xilinx.com/uai-docker-local",
            "image": "amd_quark",
            "tag": "latest-cpu-base-py3.12-torch2.9.0-onnxruntime1.22.2-ubuntu22.04",
            "is_public": False,
            "description": "Private Quark image for CPU",
        },
    ],
}


class TestNormalizeFunctions(unittest.TestCase):
    """Test normalization functions for accelerator versions and versions.

    These tests verify that normalization functions correctly handle
    case-insensitive matching and whitespace trimming.
    """

    def test_normalize_accelerator_version(self):
        """Test accelerator version normalization handles case and whitespace.

        Verifies that accelerator versions are normalized to lowercase and
        have leading/trailing whitespace removed.
        """
        self.assertEqual(select_docker_image.normalize_accelerator_version("rocm-6.4"), "rocm-6.4")
        self.assertEqual(select_docker_image.normalize_accelerator_version("ROCM-6.4"), "rocm-6.4")
        self.assertEqual(select_docker_image.normalize_accelerator_version("  rocm-6.4  "), "rocm-6.4")

    def test_normalize_version(self):
        """Test version normalization handles whitespace and None values.

        Verifies that version strings are trimmed and None/empty values
        are handled correctly.
        """
        self.assertEqual(select_docker_image.normalize_version("3.12"), "3.12")
        self.assertEqual(select_docker_image.normalize_version("  3.12  "), "3.12")
        self.assertIsNone(select_docker_image.normalize_version(None))
        self.assertIsNone(select_docker_image.normalize_version(""))


class TestCalculateSpecificity(unittest.TestCase):
    """Test specificity calculation for mapping entries.

    Specificity determines how well a mapping entry matches the input parameters.
    Higher specificity means more fields match exactly. These tests verify the
    specificity calculation logic, including handling of optional parameters.
    """

    def setUp(self):
        """Set up test fixtures with a base mapping entry.

        Creates a base entry that matches all required fields and has
        optional fields specified. This is used as a template for testing
        various specificity scenarios.
        """
        self.base_entry = {
            "accelerator_version": "rocm-6.4",
            "os_version": "ubuntu-22.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.0",
            "onnxruntime_version": "1.22.2",
            "transformers_version": "4.57",
        }

    def test_specificity_all_required_fields_match(self):
        """Test specificity when all required fields match."""
        specificity = select_docker_image.calculate_specificity(
            self.base_entry,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,  # Optional params not specified
            None,
        )
        self.assertEqual(specificity, 4)  # Only 4 required fields

    def test_specificity_with_optional_params_not_specified(self):
        """Test specificity when optional params are not specified (should be ignored)."""
        specificity = select_docker_image.calculate_specificity(
            self.base_entry,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,  # Optional params not specified - should be ignored
            None,
        )
        # Should only count required fields (4), optional params are ignored
        self.assertEqual(specificity, 4)

    def test_specificity_with_optional_params_specified_and_match(self):
        """Test specificity when optional params are specified and match."""
        specificity = select_docker_image.calculate_specificity(
            self.base_entry,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            "1.22.2",  # Optional params specified and match
            "4.57",
        )
        # Should count all 6 fields (4 required + 2 optional)
        self.assertEqual(specificity, 6)

    def test_specificity_with_optional_params_specified_but_mismatch(self):
        """Test specificity when optional params are specified but don't match."""
        specificity = select_docker_image.calculate_specificity(
            self.base_entry,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            "1.21.1",  # Mismatch - should return -1
            "4.57",
        )
        # Should return -1 (invalid match)
        self.assertEqual(specificity, -1)

    def test_specificity_entry_with_null_optional_params(self):
        """Test specificity when entry has null optional params and input specifies them."""
        entry_with_null = {
            "accelerator_version": "rocm-7.1.1",
            "os_version": "ubuntu-24.04",
            "python_version": "3.12",
            "pytorch_version": "2.9.1",
            "onnxruntime_version": None,  # null in entry
            "transformers_version": None,  # null in entry
        }
        specificity = select_docker_image.calculate_specificity(
            entry_with_null,
            "rocm-7.1.1",
            "ubuntu-24.04",
            "3.12",
            "2.9.1",
            "1.22.2",  # Input specifies optional params
            "4.57",
        )
        # Entry with null matches any, but doesn't increase specificity
        # So specificity = 4 (required fields only)
        self.assertEqual(specificity, 4)

    def test_specificity_required_field_mismatch(self):
        """Test specificity when required field doesn't match."""
        specificity = select_docker_image.calculate_specificity(
            self.base_entry,
            "rocm-5.0",  # Mismatch
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,
            None,
        )
        # Should return -1 (invalid match)
        self.assertEqual(specificity, -1)


class TestMatchMapping(unittest.TestCase):
    """Test mapping matching logic."""

    @patch("select_docker_image.load_mapping")
    def test_match_public_image_preferred(self, mock_load):
        """Test that public images are preferred over private images."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": None,
                    "transformers_version": None,
                    "registry": "docker.io",
                    "image": "rocm/pytorch",
                    "tag": "public-tag",
                    "is_public": True,
                },
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": None,
                    "transformers_version": None,
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "private-tag",
                    "is_public": False,
                },
            ]
        }

        result = select_docker_image.match_mapping(
            mock_load.return_value,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,
            None,
        )

        self.assertIsNotNone(result)
        self.assertTrue(result["is_public"])
        self.assertEqual(result["image"], "rocm/pytorch")

    @patch("select_docker_image.load_mapping")
    def test_match_most_specific_selected(self, mock_load):
        """Test that most specific match is selected."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": None,  # Less specific
                    "transformers_version": None,
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "less-specific",
                    "is_public": False,
                },
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",  # More specific
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "more-specific",
                    "is_public": False,
                },
            ]
        }

        result = select_docker_image.match_mapping(
            mock_load.return_value,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            "1.22.2",  # Optional params specified
            "4.57",
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["tag"], "more-specific")  # More specific match selected

    @patch("select_docker_image.load_mapping")
    def test_match_optional_params_must_match_when_specified(self, mock_load):
        """Test that optional params must match exactly when specified."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "match",
                    "is_public": False,
                },
            ]
        }

        # When optional params are specified but don't match, should return None
        result = select_docker_image.match_mapping(
            mock_load.return_value,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            "1.21.1",  # Mismatch
            "4.57",
        )

        self.assertIsNone(result)  # No match found

    @patch("select_docker_image.load_mapping")
    def test_match_optional_params_ignored_when_not_specified(self, mock_load):
        """Test that optional params are ignored when not specified."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",  # Entry has value
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "match",
                    "is_public": False,
                },
            ]
        }

        # When optional params are NOT specified, should match regardless of entry's values
        result = select_docker_image.match_mapping(
            mock_load.return_value,
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,  # Optional params not specified - should be ignored
            None,
        )

        self.assertIsNotNone(result)  # Should match

    @patch("select_docker_image.load_mapping")
    def test_match_ambiguous_candidates_error(self, mock_load):
        """Test that ambiguous candidates raise ValueError."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "tag1",
                    "is_public": False,
                },
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "tag2",
                    "is_public": False,
                },
            ]
        }

        # Should raise ValueError for ambiguous candidates
        with self.assertRaises(ValueError) as context:
            select_docker_image.match_mapping(
                mock_load.return_value,
                "rocm-6.4",
                "ubuntu-22.04",
                "3.12",
                "2.9.0",
                "1.22.2",
                "4.57",
            )

        self.assertIn("Multiple", str(context.exception))
        self.assertIn("candidates", str(context.exception))

    @patch("select_docker_image.load_mapping")
    def test_match_no_match_found(self, mock_load):
        """Test that None is returned when no match is found."""
        mock_load.return_value = {"mappings": []}

        result = select_docker_image.match_mapping(
            mock_load.return_value,
            "rocm-5.0",
            "ubuntu-20.04",
            "3.9",
            "2.0.0",
            None,
            None,
        )

        self.assertIsNone(result)


class TestSelectDockerImage(unittest.TestCase):
    """Test the main select_docker_image function.

    These tests verify the high-level image selection function including:
    - Selection of public vs private images
    - Error handling when no match is found
    - Error handling for ambiguous candidates
    - Proper return value format (registry, image, tag, is_public)
    """

    @patch("select_docker_image.load_mapping")
    def test_select_public_image(self, mock_load):
        """Test selecting a public image."""
        mock_load.return_value = MOCK_YAML_MAPPING

        registry, image, tag, is_public = select_docker_image.select_docker_image(
            "rocm-7.1.1",
            "ubuntu-24.04",
            "3.12",
            "2.9.1",
            None,
            None,
        )

        self.assertEqual(registry, "docker.io")
        self.assertEqual(image, "rocm/pytorch")
        self.assertEqual(tag, "rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.9.1")
        self.assertTrue(is_public)

    @patch("select_docker_image.load_mapping")
    def test_select_private_image(self, mock_load):
        """Test selecting a private image."""
        mock_load.return_value = MOCK_YAML_MAPPING

        registry, image, tag, is_public = select_docker_image.select_docker_image(
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            "1.22.2",
            "4.57",
        )

        self.assertEqual(registry, "xcoartifactory.xilinx.com/uai-docker-local")
        self.assertEqual(image, "amd_quark")
        self.assertIn("rocm6.4", tag)
        self.assertFalse(is_public)

    @patch("select_docker_image.load_mapping")
    def test_select_with_optional_params_not_specified(self, mock_load):
        """Test selecting when optional params are not specified."""
        mock_load.return_value = MOCK_YAML_MAPPING

        # Should match entry with null optional params (less specific)
        registry, image, tag, is_public = select_docker_image.select_docker_image(
            "rocm-6.4",
            "ubuntu-22.04",
            "3.12",
            "2.9.0",
            None,  # Optional params not specified
            "4.55",
        )

        self.assertIsNotNone(registry)
        self.assertIsNotNone(image)
        self.assertIsNotNone(tag)

    @patch("select_docker_image.load_mapping")
    def test_select_no_match_raises_error(self, mock_load):
        """Test that ValueError is raised when no match is found."""
        mock_load.return_value = {"mappings": []}

        with self.assertRaises(ValueError) as context:
            select_docker_image.select_docker_image(
                "rocm-5.0",
                "ubuntu-20.04",
                "3.9",
                "2.0.0",
                None,
                None,
            )

        self.assertIn("No matching Docker image found", str(context.exception))

    @patch("select_docker_image.load_mapping")
    def test_select_ambiguous_candidates_raises_error(self, mock_load):
        """Test that ValueError is raised for ambiguous candidates."""
        mock_load.return_value = {
            "mappings": [
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "tag1",
                    "is_public": False,
                },
                {
                    "accelerator_version": "rocm-6.4",
                    "os_version": "ubuntu-22.04",
                    "python_version": "3.12",
                    "pytorch_version": "2.9.0",
                    "onnxruntime_version": "1.22.2",
                    "transformers_version": "4.57",
                    "registry": "xcoartifactory.xilinx.com/uai-docker-local",
                    "image": "amd_quark",
                    "tag": "tag2",
                    "is_public": False,
                },
            ]
        }

        with self.assertRaises(ValueError) as context:
            select_docker_image.select_docker_image(
                "rocm-6.4",
                "ubuntu-22.04",
                "3.12",
                "2.9.0",
                "1.22.2",
                "4.57",
            )

        self.assertIn("Multiple", str(context.exception))


class TestFormatImageTag(unittest.TestCase):
    """Test image tag formatting with registry prefixes.

    Verifies that image tags are formatted correctly with or without
    registry prefixes, depending on the registry type (docker.io vs others).
    """

    def test_format_image_tag_docker_io(self):
        """Test formatting for docker.io registry (should omit registry)."""
        result = select_docker_image.format_image_tag("docker.io", "rocm/pytorch", "tag1", include_registry=True)
        self.assertEqual(result, "rocm/pytorch:tag1")

    def test_format_image_tag_non_docker_io(self):
        """Test formatting for non-docker.io registry (should include registry)."""
        result = select_docker_image.format_image_tag(
            "xcoartifactory.xilinx.com/uai-docker-local", "amd_quark", "tag1", include_registry=True
        )
        self.assertEqual(result, "xcoartifactory.xilinx.com/uai-docker-local/amd_quark:tag1")

    def test_format_image_tag_without_registry(self):
        """Test formatting without registry prefix."""
        result = select_docker_image.format_image_tag("docker.io", "rocm/pytorch", "tag1", include_registry=False)
        self.assertEqual(result, "rocm/pytorch:tag1")


class TestLoadMapping(unittest.TestCase):
    """Test loading mapping from YAML file."""

    @patch("builtins.open", new_callable=mock_open)
    @patch("select_docker_image.yaml.safe_load")
    def test_load_mapping_success(self, mock_yaml_load, mock_file):
        """Test successful loading of YAML mapping."""
        mock_yaml_load.return_value = MOCK_YAML_MAPPING

        result = select_docker_image.load_mapping()

        self.assertIn("mappings", result)
        self.assertEqual(len(result["mappings"]), 4)
        mock_file.assert_called_once()

    def test_load_mapping_file_not_found(self):
        """Test handling of missing mapping file."""
        with patch("builtins.open", side_effect=FileNotFoundError()):
            with self.assertRaises(SystemExit) as cm:
                select_docker_image.load_mapping()
            self.assertEqual(cm.exception.code, 1)

    def test_load_mapping_invalid_yaml(self):
        """Test handling of invalid YAML by providing broken YAML content."""
        invalid_yaml_content = ":\n  - invalid: ["

        with patch("builtins.open", return_value=StringIO(invalid_yaml_content)):
            with pytest.raises(SystemExit) as e:
                select_docker_image.load_mapping()
            assert e.value.code == 1


class TestCLI(unittest.TestCase):
    """Test command-line interface and output formats.

    These tests verify the CLI functionality including:
    - Basic usage with required parameters
    - JSON output format
    - Image-only and tag-only output formats
    - Error handling and exit codes
    """

    @patch("select_docker_image.select_docker_image")
    @patch(
        "sys.argv",
        [
            "select_docker_image.py",
            "--accelerator-version",
            "rocm-6.4",
            "--os-version",
            "ubuntu-22.04",
            "--python-version",
            "3.12",
            "--pytorch-version",
            "2.9.0",
        ],
    )
    def test_cli_basic_usage(self, mock_select):
        """Test basic CLI usage."""
        mock_select.return_value = ("docker.io", "rocm/pytorch", "tag1", True)

        with patch("builtins.print") as mock_print:
            select_docker_image.main()
            mock_print.assert_called_once()
            output = mock_print.call_args[0][0]
            self.assertIn("rocm/pytorch", output)

    @patch("select_docker_image.select_docker_image")
    @patch(
        "sys.argv",
        [
            "select_docker_image.py",
            "--accelerator-version",
            "rocm-6.4",
            "--os-version",
            "ubuntu-22.04",
            "--python-version",
            "3.12",
            "--pytorch-version",
            "2.9.0",
            "--output-format",
            "json",
        ],
    )
    def test_cli_json_output(self, mock_select):
        """Test JSON output format."""
        mock_select.return_value = ("docker.io", "rocm/pytorch", "tag1", True)

        with patch("builtins.print") as mock_print:
            select_docker_image.main()
            mock_print.assert_called_once()
            output = mock_print.call_args[0][0]
            # Should be valid JSON
            import json

            result = json.loads(output)
            self.assertIn("registry", result)
            self.assertIn("image", result)
            self.assertIn("tag", result)
            self.assertIn("is_public", result)

    @patch("select_docker_image.select_docker_image")
    @patch(
        "sys.argv",
        [
            "select_docker_image.py",
            "--accelerator-version",
            "rocm-6.4",
            "--os-version",
            "ubuntu-22.04",
            "--python-version",
            "3.12",
            "--pytorch-version",
            "2.9.0",
            "--output-format",
            "image",
        ],
    )
    def test_cli_image_only_output(self, mock_select):
        """Test image-only output format."""
        mock_select.return_value = ("docker.io", "rocm/pytorch", "tag1", True)

        with patch("builtins.print") as mock_print:
            select_docker_image.main()
            mock_print.assert_called_once()
            output = mock_print.call_args[0][0]
            self.assertEqual(output, "rocm/pytorch")

    @patch("select_docker_image.select_docker_image")
    @patch(
        "sys.argv",
        [
            "select_docker_image.py",
            "--accelerator-version",
            "rocm-6.4",
            "--os-version",
            "ubuntu-22.04",
            "--python-version",
            "3.12",
            "--pytorch-version",
            "2.9.0",
            "--output-format",
            "tag",
        ],
    )
    def test_cli_tag_only_output(self, mock_select):
        """Test tag-only output format."""
        mock_select.return_value = ("docker.io", "rocm/pytorch", "tag1", True)

        with patch("builtins.print") as mock_print:
            select_docker_image.main()
            mock_print.assert_called_once()
            output = mock_print.call_args[0][0]
            self.assertEqual(output, "tag1")

    @patch("select_docker_image.select_docker_image")
    @patch(
        "sys.argv",
        [
            "select_docker_image.py",
            "--accelerator-version",
            "rocm-6.4",
            "--os-version",
            "ubuntu-22.04",
            "--python-version",
            "3.12",
            "--pytorch-version",
            "2.9.0",
        ],
    )
    def test_cli_error_handling(self, mock_select):
        """Test CLI error handling."""
        mock_select.side_effect = ValueError("No matching Docker image found")

        with self.assertRaises(SystemExit):
            select_docker_image.main()


if __name__ == "__main__":
    unittest.main()
