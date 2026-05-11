#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Tests for DumpDatasetFrom.__getitem__ in examples/torch/diffusers/quantize_diffusers.py.

These tests verify safe handling of empty args in dump data.
"""

import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "examples", "torch", "diffusers"),
)

from quantize_diffusers import DumpDatasetFrom  # noqa: E402


class TestDumpDatasetFromGetItem(unittest.TestCase):
    """Tests for DumpDatasetFrom.__getitem__ args bounds checking."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def _make_dataset(self, args, kwargs, is_fp32):
        """Build a DumpDatasetFrom backed by a single torch-saved dump file."""
        path = os.path.join(self.temp_dir, "dump.pt")
        torch.save({"args": args, "kwargs": kwargs}, path)
        # Bypass __init__ (which depends on global g_args) and wire up the
        # attributes __getitem__ reads.
        dataset = DumpDatasetFrom.__new__(DumpDatasetFrom)
        dataset.is_fp32 = is_fp32
        dataset.data_list = [path]
        return dataset

    def test_normal_args_with_fp32_converts_first_arg(self):
        """First arg is cast to float32 when is_fp32=True; kwargs preserved."""
        args = (torch.tensor([1.0, 2.0], dtype=torch.float16), torch.tensor([3], dtype=torch.int64))
        kwargs = {"key": "value"}
        dataset = self._make_dataset(args, kwargs, is_fp32=True)

        ((out_args, out_kwargs),) = dataset[0]

        self.assertEqual(out_args[0].dtype, torch.float32)
        self.assertEqual(out_args[1].dtype, torch.int64)
        self.assertEqual(out_kwargs, {"key": "value"})

    def test_empty_args_with_fp32_does_not_raise(self):
        """Empty args + is_fp32=True must not raise IndexError (the bug fix)."""
        dataset = self._make_dataset(args=(), kwargs={"key": "value"}, is_fp32=True)

        ((out_args, out_kwargs),) = dataset[0]

        self.assertEqual(list(out_args), [])
        self.assertEqual(out_kwargs, {"key": "value"})


if __name__ == "__main__":
    unittest.main()
