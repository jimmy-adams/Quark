#!/usr/bin/env python3
#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import sys
from unittest.mock import MagicMock, patch

from quark.common.utils.detect_pytorch_extension_dir import detect_pytorch_extension_dir, main


class MockVersionInfo:
    """Mock version_info that supports both attribute access and tuple comparison."""

    def __init__(self, major, minor, micro=0, releaselevel="final", serial=0):
        self.major = major
        self.minor = minor
        self.micro = micro
        self.releaselevel = releaselevel
        self.serial = serial

    def __getitem__(self, index):
        """Support tuple-like indexing for compatibility."""
        return (self.major, self.minor, self.micro, self.releaselevel, self.serial)[index]

    def __ge__(self, other):
        """Support >= comparison with tuples."""
        return (self.major, self.minor, self.micro) >= other[:3]

    def __le__(self, other):
        """Support <= comparison with tuples."""
        return (self.major, self.minor, self.micro) <= other[:3]

    def __lt__(self, other):
        """Support < comparison with tuples."""
        return (self.major, self.minor, self.micro) < other[:3]

    def __gt__(self, other):
        """Support > comparison with tuples."""
        return (self.major, self.minor, self.micro) > other[:3]

    def __eq__(self, other):
        """Support == comparison with tuples."""
        return (self.major, self.minor, self.micro) == other[:3]


class TestDetectPytorchExtensionDir:
    """Test suite for detect_pytorch_extension_dir.py script."""

    def test_cuda_with_valid_version(self, monkeypatch):
        """Test CUDA path with valid version format (major.minor.patch)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = "12.1.0"
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py311_cu121"

    def test_cuda_with_two_part_version(self, monkeypatch):
        """Test CUDA path with two-part version format (major.minor)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=10))

        mock_version = MagicMock()
        mock_version.cuda = "11.8"
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py310_cu118"

    def test_cuda_with_single_part_version(self, monkeypatch):
        """Test CUDA path with single-part version (falls back to CPU)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=9))

        mock_version = MagicMock()
        mock_version.cuda = "12"
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py39_cpu"

    def test_cuda_empty_string(self, monkeypatch):
        """Test CUDA path when cuda version is empty string."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=10))

        mock_version = MagicMock()
        mock_version.cuda = ""
        mock_version.hip = ""

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py310_cpu"

    def test_hip_on_windows(self, monkeypatch):
        """Test HIP path on Windows (treated as CPU)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = "5.7.0"

        with (
            patch("platform.system", return_value="Windows"),
            patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version),
        ):
            result = detect_pytorch_extension_dir()
            assert result == "py311_cpu"

    def test_hip_on_linux(self, monkeypatch):
        """Test HIP path on Linux (temporarily treated as CPU)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = "5.7.0"

        with (
            patch("platform.system", return_value="Linux"),
            patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version),
        ):
            result = detect_pytorch_extension_dir()
            assert result == "py311_cpu"

    def test_hip_on_darwin(self, monkeypatch):
        """Test HIP path on macOS (treated as CPU)."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=10))

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = "5.6.0"

        with (
            patch("platform.system", return_value="Darwin"),
            patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version),
        ):
            result = detect_pytorch_extension_dir()
            assert result == "py310_cpu"

    def test_hip_empty_string(self, monkeypatch):
        """Test HIP path when hip version is empty string."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = ""

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py311_cpu"

    def test_no_cuda_no_hip(self, monkeypatch):
        """Test CPU-only path when neither CUDA nor HIP is available."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=12))

        mock_version = MagicMock()
        # Simulate torch without cuda/hip attributes
        delattr(mock_version, "cuda")
        delattr(mock_version, "hip")

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py312_cpu"

    def test_cuda_none_value(self, monkeypatch):
        """Test CUDA path when cuda version is None."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            assert result == "py311_cpu"

    def test_cuda_priority_over_hip(self, monkeypatch):
        """Test that CUDA takes priority over HIP when both are present."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = "12.1"
        mock_version.hip = "5.7.0"  # HIP also present

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            result = detect_pytorch_extension_dir()
            # CUDA should take priority
            assert result == "py311_cu121"

    def test_different_python_versions(self, monkeypatch):
        """Test extension dir format with various Python versions."""
        test_cases = [
            (3, 8, "py38"),
            (3, 9, "py39"),
            (3, 10, "py310"),
            (3, 11, "py311"),
            (3, 12, "py312"),
        ]

        mock_version = MagicMock()
        mock_version.cuda = None
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            for major, minor, expected_prefix in test_cases:
                monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=major, minor=minor))
                result = detect_pytorch_extension_dir()
                assert result == f"{expected_prefix}_cpu"

    def test_cuda_version_formats(self, monkeypatch):
        """Test various CUDA version string formats."""
        test_cases = [
            ("11.7", "py311_cu117"),
            ("11.8.0", "py311_cu118"),
            ("12.0", "py311_cu120"),
            ("12.1.1", "py311_cu121"),
        ]

        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        for cuda_version, expected_subdir in test_cases:
            mock_version = MagicMock()
            mock_version.cuda = cuda_version
            mock_version.hip = None

            with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
                result = detect_pytorch_extension_dir()
                assert result == expected_subdir

    def test_main_function_output(self, monkeypatch, capsys):
        """Test that main() function prints the result correctly."""
        monkeypatch.setattr(sys, "version_info", MockVersionInfo(major=3, minor=11))

        mock_version = MagicMock()
        mock_version.cuda = "12.1"
        mock_version.hip = None

        with patch("quark.common.utils.detect_pytorch_extension_dir.torch.version", mock_version):
            main()
            captured = capsys.readouterr()
            assert captured.out.strip() == "py311_cu121"
