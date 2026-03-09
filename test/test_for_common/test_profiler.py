#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, mock_open, patch

from quark.common.profiler import (
    CheckpointMetric,
    GlobalProfiler,
    MetricContext,
    ProfileStep,
    SummaryMetric,
    profile_scope,
)


class TestProfiler(unittest.TestCase):
    def setUp(self):
        # Reset singleton before each test
        GlobalProfiler._instance = None
        # Reset cached process instance from utils
        import quark.common.profiler.utils

        quark.common.profiler.utils._PROCESS_INSTANCE = None
        self.test_dir = tempfile.mkdtemp()
        self.output_file = os.path.join(self.test_dir, "test_profile.yaml")

    def tearDown(self):
        shutil.rmtree(self.test_dir)
        GlobalProfiler._instance = None
        # Reset cached process instance from utils
        import quark.common.profiler.utils

        quark.common.profiler.utils._PROCESS_INSTANCE = None

    def test_singleton(self):
        p1 = GlobalProfiler()
        p2 = GlobalProfiler()
        self.assertIs(p1, p2)

    @patch.dict(os.environ, {"QUARK_PROFILING": "0"}, clear=True)
    def test_disabled_by_env(self):
        profiler = GlobalProfiler()
        self.assertFalse(profiler.enabled)

        profiler._checkpoint("step1")

        self.assertEqual(len(profiler.records), 0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_enabled_usage_flow(self):
        # Mock psutil to ensure it returns predictable values
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertTrue(profiler.enabled)
            self.assertTrue(profiler._has_psutil)

            # Profiler auto-starts
            self.assertNotEqual(profiler.start_time, None)
            self.assertEqual(len(profiler.records), 1)  # Start
            self.assertEqual(profiler.records[0]["step"], "Start")
            self.assertEqual(profiler.records[0]["cpu_memory_mb"], 10.0)

            # Log step 1
            profiler._checkpoint("step_1")
            self.assertEqual(len(profiler.records), 2)
            self.assertEqual(profiler.records[1]["step"], "step_1")
            self.assertEqual(profiler.records[1]["cpu_memory_mb"], 10.0)

            # Change memory to 20MB
            mock_process.memory_info.return_value.rss = 20 * 1024 * 1024
            profiler._checkpoint("step_2")
            self.assertEqual(len(profiler.records), 3)
            self.assertEqual(profiler.records[2]["step"], "step_2")
            self.assertEqual(profiler.records[2]["cpu_memory_mb"], 20.0)

            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("total_quantization_time_seconds", content)
                self.assertTrue("step: step_1" in content or 'step: "step_1"' in content)
                self.assertIn("cpu_memory_mb: 10.0", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_psutil_missing(self):
        # Simulate psutil initialization failure
        with patch("quark.common.profiler.utils.psutil.Process", side_effect=Exception("psutil not available")):
            profiler = GlobalProfiler()
            self.assertFalse(profiler.enabled)

            profiler._checkpoint("test")
            self.assertEqual(len(profiler.records), 0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_peak_memory_linux(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        # Mock file reading in CPUPeakMemoryMetric._get_peak_memory
        mock_file_data = "Name: python\nVmHWM:    10240 kB\nVmRSS: 5000 kB\n"
        m_open = mock_open(read_data=mock_file_data)

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
            patch("quark.common.profiler.metrics.summary.sys.platform", "linux"),
            patch("quark.common.profiler.metrics.summary.open", m_open),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            profiler.stop()

        # Read the actual output file
        with open(self.output_file) as f:
            content = f.read()
            self.assertIn("peak_memory_mb:", content)
            self.assertIn("10.0", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_peak_memory_windows(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.memory_info.return_value.peak_wset = 20 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
            patch("quark.common.profiler.metrics.summary.sys.platform", "win32"),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            profiler.stop()

            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("peak_memory_mb:", content)
                self.assertIn("20.0", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_tracking(self):
        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child1 = MagicMock()
        mock_child1.memory_info.return_value.rss = 5 * 1024 * 1024
        mock_child1.pid = 1001

        mock_child2 = MagicMock()
        mock_child2.memory_info.return_value.rss = 8 * 1024 * 1024
        mock_child2.pid = 1002

        mock_parent.children.return_value = [mock_child1, mock_child2]

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_parent),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertTrue(profiler.enabled)

            self.assertEqual(profiler.records[0]["cpu_memory_mb"], 23.0)

            profiler._checkpoint("with_children")
            self.assertEqual(profiler.records[1]["cpu_memory_mb"], 23.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_with_no_children(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            self.assertEqual(profiler.records[0]["cpu_memory_mb"], 10.0)

            profiler._checkpoint("no_children")
            self.assertEqual(profiler.records[1]["cpu_memory_mb"], 10.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_recursive(self):
        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child = MagicMock()
        mock_child.memory_info.return_value.rss = 5 * 1024 * 1024
        mock_child.pid = 1001

        mock_grandchild = MagicMock()
        mock_grandchild.memory_info.return_value.rss = 3 * 1024 * 1024
        mock_grandchild.pid = 1002

        mock_parent.children.return_value = [mock_child, mock_grandchild]

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_parent),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            self.assertEqual(profiler.records[0]["cpu_memory_mb"], 18.0)

            mock_parent.children.assert_called_with(recursive=True)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_changes_over_time(self):
        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child = MagicMock()
        mock_child.pid = 1001
        mock_child.memory_info.return_value.rss = 5 * 1024 * 1024

        mock_parent.children.return_value = [mock_child]

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_parent),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            self.assertEqual(profiler.records[0]["cpu_memory_mb"], 15.0)

            mock_child.memory_info.return_value.rss = 15 * 1024 * 1024
            profiler._checkpoint("child_allocated")
            self.assertEqual(profiler.records[1]["cpu_memory_mb"], 25.0)

            mock_parent.children.return_value = []
            profiler._checkpoint("child_terminated")
            self.assertEqual(profiler.records[2]["cpu_memory_mb"], 10.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_access_denied_is_skipped(self):
        import psutil

        real_process = psutil.Process()

        mock_good_child = MagicMock()
        mock_good_child.pid = 9001
        mock_good_child_info = MagicMock()
        mock_good_child_info.rss = 5 * 1024 * 1024
        mock_good_child.memory_info.return_value = mock_good_child_info

        mock_bad_child = MagicMock()
        mock_bad_child.pid = 9002
        mock_bad_child.memory_info.side_effect = psutil.AccessDenied(9002, "test_process", "Access denied")

        with (
            patch.object(real_process, "children", return_value=[mock_good_child, mock_bad_child]),
            patch("quark.common.profiler.utils.psutil.Process", return_value=real_process),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            first_memory = profiler.records[0]["cpu_memory_mb"]
            self.assertGreater(first_memory, 5.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_no_such_process_is_skipped(self):
        import psutil

        real_process = psutil.Process()

        mock_good_child = MagicMock()
        mock_good_child.pid = 8001
        mock_good_child_info = MagicMock()
        mock_good_child_info.rss = 8 * 1024 * 1024
        mock_good_child.memory_info.return_value = mock_good_child_info

        mock_terminated_child = MagicMock()
        mock_terminated_child.pid = 8002
        mock_terminated_child.memory_info.side_effect = psutil.NoSuchProcess(8002, "test_process", "Process terminated")

        with (
            patch.object(real_process, "children", return_value=[mock_good_child, mock_terminated_child]),
            patch("quark.common.profiler.utils.psutil.Process", return_value=real_process),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            first_memory = profiler.records[0]["cpu_memory_mb"]
            self.assertGreater(first_memory, 8.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_all_children_inaccessible(self):
        import psutil

        # Use a mock process with predictable memory value
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child1 = MagicMock()
        mock_child1.pid = 7001
        mock_child1.memory_info.side_effect = psutil.AccessDenied(7001, "test_process", "Access denied")

        mock_child2 = MagicMock()
        mock_child2.pid = 7002
        mock_child2.memory_info.side_effect = psutil.NoSuchProcess(7002, "test_process", "Process terminated")

        mock_process.children.return_value = [mock_child1, mock_child2]

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Should count only parent memory since all children are inaccessible
            first_memory = profiler.records[0]["cpu_memory_mb"]
            self.assertEqual(first_memory, 10.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_metric_definitions_in_output(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            profiler._checkpoint("test_step")
            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            with open(self.output_file) as f:
                content = f.read()

                # Verify metric definitions section is present
                self.assertIn("# Metric Definitions:", content)

                # Verify checkpoint metric definitions
                self.assertIn("# - step:", content)
                self.assertIn("# - timestamp:", content)
                self.assertIn("# - relative_time_secs:", content)
                self.assertIn("# - cpu_memory_mb:", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_register_custom_checkpoint_metric(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        # Define a custom checkpoint metric
        class CustomCounterMetric(CheckpointMetric):
            def __init__(self):
                self._counter = 0

            @property
            def name(self) -> str:
                return "custom_counter"

            def get_definition(self) -> str:
                return "A custom counter that increments at each checkpoint."

            def collect(self, context: MetricContext) -> int:
                self._counter += 1
                return self._counter

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Register custom metric
            custom_metric = CustomCounterMetric()
            profiler.checkpoint_metrics.append(custom_metric)

            # Trigger a new checkpoint to collect custom metric
            profiler._checkpoint("step_1")
            self.assertEqual(profiler.records[1]["custom_counter"], 1)

            profiler._checkpoint("step_2")
            self.assertEqual(profiler.records[2]["custom_counter"], 2)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_register_custom_summary_metric(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        # Define a custom summary metric
        class CustomSummaryMetric(SummaryMetric):
            @property
            def name(self) -> str:
                return "custom_summary"

            def get_definition(self) -> str:
                return "A custom summary metric for testing."

            def collect(self, context: MetricContext) -> str:
                return "test_value"

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Register custom metric
            profiler.summary_metrics.append(CustomSummaryMetric())

            profiler._checkpoint("test_step")
            profiler.stop()

            # Verify custom metric is in output
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("custom_summary", content)
                self.assertIn("test_value", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_default_metrics_registered(self):
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Check that default summary metrics are registered
            summary_names = [m.name for m in profiler.summary_metrics]
            self.assertIn("total_quantization_time_seconds", summary_names)
            self.assertIn("peak_memory_mb", summary_names)
            self.assertIn("peak_gpu_memory_mb", summary_names)

            # Check that default checkpoint metrics are registered
            checkpoint_names = [m.name for m in profiler.checkpoint_metrics]
            self.assertIn("step", checkpoint_names)
            self.assertIn("timestamp", checkpoint_names)
            self.assertIn("relative_time_secs", checkpoint_names)
            self.assertIn("cpu_memory_mb", checkpoint_names)
            self.assertIn("gpu_memory_mb", checkpoint_names)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1", "CUDA_VISIBLE_DEVICES": "0"}, clear=True)
    def test_gpu_memory_tracking(self):
        # Test GPU memory tracking when GPU is available
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=True),
            patch("quark.common.profiler.profiler.get_gpu_memory", return_value=100 * 1024 * 1024),  # 100 MB
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertTrue(profiler._gpu_available)

            # Check that GPU memory is tracked in first checkpoint
            self.assertIn("gpu_memory_mb", profiler.records[0])
            self.assertEqual(profiler.records[0]["gpu_memory_mb"], 100.0)

            profiler.stop()

            # Verify GPU peak memory is in output
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("peak_gpu_memory_mb:", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_gpu_memory_not_available(self):
        # Test that GPU metrics are None when GPU is not available
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertFalse(profiler._gpu_available)

            # GPU memory should not be in records when GPU not available
            self.assertNotIn("gpu_memory_mb", profiler.records[0])

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1", "CUDA_VISIBLE_DEVICES": "0"}, clear=True)
    def test_gpu_peak_memory_tracking(self):
        # Test that GPU peak memory is tracked across multiple checkpoints
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        # Need extra values: Start (auto), step_2, step_3, End (auto in stop())
        gpu_memory_values = [100 * 1024 * 1024, 200 * 1024 * 1024, 150 * 1024 * 1024, 140 * 1024 * 1024]
        gpu_memory_iter = iter(gpu_memory_values)

        def mock_gpu_memory():
            return next(gpu_memory_iter)

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=True),
            patch("quark.common.profiler.profiler.get_gpu_memory", side_effect=mock_gpu_memory),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # First checkpoint (auto "Start"): 100 MB
            self.assertEqual(profiler.gpu_peak_memory, 100 * 1024 * 1024)

            # Second checkpoint: 200 MB (new peak)
            profiler._checkpoint("step_2")
            self.assertEqual(profiler.gpu_peak_memory, 200 * 1024 * 1024)

            # Third checkpoint: 150 MB (peak should stay at 200 MB)
            profiler._checkpoint("step_3")
            self.assertEqual(profiler.gpu_peak_memory, 200 * 1024 * 1024)

            profiler.stop()

            # Verify peak is 200 MB in output (peak should still be 200 MB even after End checkpoint with 140 MB)
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("peak_gpu_memory_mb: 200.0", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_get_global_profiler(self):
        # Test that GlobalProfiler returns the singleton instance
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler1 = GlobalProfiler(output_path=self.output_file)
            profiler2 = GlobalProfiler(output_path="different_path.yaml")  # Should ignore this

            # Should be the same instance
            self.assertIs(profiler1, profiler2)

            # Should use the first output path
            self.assertEqual(profiler1.output_path, self.output_file)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_scope_context_manager(self):
        # Test the scope() context manager
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Use scope context manager
            with profiler.scope("Test Operation"):
                pass

            # Should have Start, "Test Operation Start", and "Test Operation End" checkpoints
            self.assertEqual(len(profiler.records), 3)
            self.assertEqual(profiler.records[0]["step"], "Start")
            self.assertEqual(profiler.records[1]["step"], "Test Operation Start")
            self.assertEqual(profiler.records[2]["step"], "Test Operation End")

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_nested_scopes(self):
        # Test nested scope() context managers
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            with profiler.scope("Outer"), profiler.scope("Inner"):
                pass

            # Should have: Start, Outer Start, Inner Start, Inner End, Outer End
            self.assertEqual(len(profiler.records), 5)
            self.assertEqual(profiler.records[0]["step"], "Start")
            self.assertEqual(profiler.records[1]["step"], "Outer Start")
            self.assertEqual(profiler.records[2]["step"], "Inner Start")
            self.assertEqual(profiler.records[3]["step"], "Inner End")
            self.assertEqual(profiler.records[4]["step"], "Outer End")

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_profile_scope_decorator(self):
        # Test the profile_scope decorator
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            # Define a function with the decorator
            @profile_scope("Test Function")
            def my_function(x, y):
                return x + y

            result = my_function(2, 3)

            # Verify function works correctly
            self.assertEqual(result, 5)

            # Get the global profiler
            profiler = GlobalProfiler()

            # Should have: Start, "Test Function Start", "Test Function End"
            self.assertEqual(len(profiler.records), 3)
            self.assertEqual(profiler.records[1]["step"], "Test Function Start")
            self.assertEqual(profiler.records[2]["step"], "Test Function End")

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_profile_step_constants(self):
        # Test using ProfileStep constants
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            with profiler.scope(ProfileStep.MODEL_LOADING):
                pass

            # Verify ProfileStep constant was used correctly
            self.assertEqual(profiler.records[1]["step"], "Model Loading Start")
            self.assertEqual(profiler.records[2]["step"], "Model Loading End")

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_real_time_file_streaming(self):
        # Test that checkpoints are written to file in real-time
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
            patch(
                "quark.common.profiler.profiler.init_psutil_profiling",
                return_value=(True, mock_process, 10 * 1024 * 1024),
            ),
            patch("quark.common.profiler.profiler.get_cpu_memory", return_value=10 * 1024 * 1024),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Add a checkpoint
            profiler._checkpoint("step_1")

            # Flush file handle to ensure data is written
            if profiler._file_handle:
                profiler._file_handle.flush()

            # Read file without calling stop()
            with open(self.output_file) as f:
                content = f.read()

            # Verify checkpoint was written in real-time
            # Note: YAML format uses quotes for strings
            self.assertTrue('step: "Start"' in content or "step: Start" in content)
            self.assertTrue('step: "step_1"' in content or "step: step_1" in content)

            # Note: Summary metrics won't be there yet since stop() hasn't been called
            self.assertNotIn("total_quantization_time_seconds", content)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "0"}, clear=True)
    def test_disabled_profiler_scope_no_op(self):
        # Test that scope() is a no-op when profiler is disabled
        profiler = GlobalProfiler()
        self.assertFalse(profiler.enabled)

        with profiler.scope("Test"):
            pass

        # Should have no records
        self.assertEqual(len(profiler.records), 0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_relative_time_metric(self):
        # Test that relative time is calculated correctly
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # First checkpoint should have relative_time_secs near 0
            self.assertAlmostEqual(profiler.records[0]["relative_time_secs"], 0.0, delta=0.1)

            # Add some delay
            import time

            time.sleep(0.1)

            profiler._checkpoint("step_1")

            # Second checkpoint should have positive relative_time_secs
            self.assertGreater(profiler.records[1]["relative_time_secs"], 0.0)
            self.assertLess(profiler.records[1]["relative_time_secs"], 1.0)  # Should be less than 1 second

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_total_time_metric(self):
        # Test that total_quantization_time_seconds is calculated correctly
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            import time

            time.sleep(0.1)

            profiler.stop()

            # Read output and verify total time
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("total_quantization_time_seconds:", content)

                # Extract the value
                import re

                match = re.search(r"total_quantization_time_seconds:\s+([\d.]+)", content)
                self.assertIsNotNone(match)
                total_time = float(match.group(1))
                self.assertGreater(total_time, 0.0)
                self.assertLess(total_time, 1.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_user_defined_scope_with_user_msg(self):
        """Test ProfileStep.USER_DEFINED with custom user_msg parameter."""
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Test context manager with user_msg
            with profiler.scope(ProfileStep.USER_DEFINED, user_msg="Custom Data Loading"):
                pass

            with profiler.scope(ProfileStep.USER_DEFINED, user_msg="Custom Validation"):
                pass

            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            with open(self.output_file) as f:
                content = f.read()

                # Verify custom messages appear in output
                self.assertIn('step: "Custom Data Loading Start"', content)
                self.assertIn('step: "Custom Data Loading End"', content)
                self.assertIn('step: "Custom Validation Start"', content)
                self.assertIn('step: "Custom Validation End"', content)

                # Verify USER_DEFINED constant itself doesn't appear
                self.assertNotIn('step: "User-Defined Start"', content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_profile_scope_decorator_with_user_msg(self):
        """Test @profile_scope decorator with user_msg parameter."""
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        with (
            patch("quark.common.profiler.utils.psutil.Process", return_value=mock_process),
            patch("quark.common.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
            patch("quark.common.profiler.profiler.init_gpu_profiling", return_value=False),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            @profile_scope(ProfileStep.USER_DEFINED, user_msg="Custom Function")
            def custom_function():
                return "test"

            result = custom_function()
            self.assertEqual(result, "test")

            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            with open(self.output_file) as f:
                content = f.read()

                # Verify custom message appears in output
                self.assertIn('step: "Custom Function Start"', content)
                self.assertIn('step: "Custom Function End"', content)


if __name__ == "__main__":
    unittest.main()
