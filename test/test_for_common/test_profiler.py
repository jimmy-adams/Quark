#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, mock_open, patch

from quark.shares.profiler import (
    CheckpointMetric,
    GlobalProfiler,
    MetricContext,
    SummaryMetric,
)


class TestProfiler(unittest.TestCase):
    def setUp(self):
        # Reset singleton before each test
        GlobalProfiler._instance = None
        self.test_dir = tempfile.mkdtemp()
        self.output_file = os.path.join(self.test_dir, "test_profile.yaml")

    def tearDown(self):
        shutil.rmtree(self.test_dir)
        GlobalProfiler._instance = None

    def test_singleton(self):
        p1 = GlobalProfiler()
        p2 = GlobalProfiler()
        self.assertIs(p1, p2)

    @patch.dict(os.environ, {"QUARK_PROFILING": "0"}, clear=True)
    def test_disabled_by_env(self):
        profiler = GlobalProfiler()
        self.assertFalse(profiler.enabled)

        profiler.start()
        profiler.checkpoint("step1")

        self.assertEqual(len(profiler.records), 0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_enabled_usage_flow(self):
        # Mock psutil to ensure it return predictable values.
        mock_process = MagicMock()
        # return rss=10MB (10 * 1024 * 1024)
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        # Patch _is_package_available to avoid importlib issues with mocked module
        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertTrue(profiler.enabled)
            self.assertTrue(profiler._has_psutil)

            profiler.start()
            self.assertNotEqual(profiler.start_time, None)
            self.assertEqual(len(profiler.records), 1)  # Start
            self.assertEqual(profiler.records[0]["step"], "Start")
            self.assertEqual(profiler.records[0]["memory_mb"], 10.0)
            self.assertEqual(profiler.records[0]["delta_mb"], 0.0)

            # Log step 1
            profiler.checkpoint("step_1")
            self.assertEqual(len(profiler.records), 2)  # Start + step_1
            self.assertEqual(profiler.records[1]["step"], "step_1")
            self.assertEqual(profiler.records[1]["memory_mb"], 10.0)
            self.assertEqual(profiler.records[1]["delta_mb"], 0.0)

            # Change memory to 20MB
            mock_process.memory_info.return_value.rss = 20 * 1024 * 1024
            profiler.checkpoint("step_2")
            self.assertEqual(len(profiler.records), 3)  # Start + step_1 + step_2
            self.assertEqual(profiler.records[2]["step"], "step_2")
            self.assertEqual(profiler.records[2]["memory_mb"], 20.0)
            self.assertEqual(profiler.records[2]["delta_mb"], 10.0)

            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            # Check content
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("total_quantization_time_seconds", content)
                # Relaxed check for yaml formatting
                self.assertTrue("step: step_1" in content or 'step: "step_1"' in content)
                self.assertIn("memory_mb: 10.0", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_psutil_missing(self):
        # Simulate ImportError for psutil
        with patch.dict(sys.modules, {"psutil": None}):
            # We need to make sure import fails.
            # If "psutil" is None in sys.modules, import raises ModuleNotFoundError (Py3) or ImportError

            # Note: MemoryProfiler does `import psutil` inside __init__
            profiler = GlobalProfiler()
            self.assertFalse(profiler.enabled)

            # Ops should be no-op
            profiler.start()
            profiler.checkpoint("test")
            self.assertEqual(len(profiler.records), 0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_peak_memory_linux(self):
        # Test peak memory collection on Linux via /proc/self/status
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        # Patch _is_package_available to avoid importlib issues with mocked module
        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            # Re-init profiler to pick up psutil
            profiler = GlobalProfiler(output_path=self.output_file)

            with (
                patch("quark.shares.profiler.metrics.summary.sys.platform", "linux"),
                patch("builtins.open", mock_open(read_data="Name: python\nVmHWM:    10240 kB\nVmRSS: 5000 kB\n")),
                patch.object(profiler, "_save_to_yaml", side_effect=profiler._save_to_yaml) as mock_save,
            ):
                profiler.start()
                profiler.stop()

                # Verify logic
                # 10240 kB = 10 MB
                args, _ = mock_save.call_args
                data = args[0]
                self.assertIn("peak_memory_mb", data)
                self.assertEqual(data["peak_memory_mb"], 10.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_peak_memory_windows(self):
        # Test peak memory collection on Windows via psutil
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        # 20 MB peak wset
        mock_process.memory_info.return_value.peak_wset = 20 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        # Patch _is_package_available to avoid importlib issues with mocked module
        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            with (
                patch("quark.shares.profiler.metrics.summary.sys.platform", "win32"),
                patch.object(profiler, "_save_to_yaml", side_effect=profiler._save_to_yaml) as mock_save,
            ):
                profiler.start()
                profiler.stop()

                args, _ = mock_save.call_args
                data = args[0]
                self.assertIn("peak_memory_mb", data)
                self.assertEqual(data["peak_memory_mb"], 20.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_tracking(self):
        # Test that child process memory is tracked and summed with parent memory.
        mock_parent_process = MagicMock()
        mock_parent_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child1 = MagicMock()
        mock_child1.memory_info.return_value.rss = 5 * 1024 * 1024
        mock_child1.pid = 1001

        mock_child2 = MagicMock()
        mock_child2.memory_info.return_value.rss = 8 * 1024 * 1024
        mock_child2.pid = 1002

        mock_parent_process.children.return_value = [mock_child1, mock_child2]

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_parent_process

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            self.assertTrue(profiler.enabled)

            profiler.start()
            self.assertEqual(profiler.records[0]["memory_mb"], 23.0)

            profiler.checkpoint("with_children")
            self.assertEqual(profiler.records[1]["memory_mb"], 23.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_with_no_children(self):
        # Test that memory tracking works correctly when there are no child processes.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024
        mock_process.children.return_value = []

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            profiler.start()
            self.assertEqual(profiler.records[0]["memory_mb"], 10.0)

            profiler.checkpoint("no_children")
            self.assertEqual(profiler.records[1]["memory_mb"], 10.0)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_recursive(self):
        # Test that recursive=True is used to track nested child processes.
        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child = MagicMock()
        mock_child.memory_info.return_value.rss = 5 * 1024 * 1024
        mock_child.pid = 1001

        mock_grandchild = MagicMock()
        mock_grandchild.memory_info.return_value.rss = 3 * 1024 * 1024
        mock_grandchild.pid = 1002

        mock_parent.children.return_value = [mock_child, mock_grandchild]

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_parent

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            profiler.start()
            self.assertEqual(profiler.records[0]["memory_mb"], 18.0)

            mock_parent.children.assert_called_with(recursive=True)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_memory_changes_over_time(self):
        # Test that child process memory changes are tracked correctly over time.
        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_child = MagicMock()
        mock_child.pid = 1001
        mock_child.memory_info.return_value.rss = 5 * 1024 * 1024

        mock_parent.children.return_value = [mock_child]

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_parent

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            profiler.start()
            self.assertEqual(profiler.records[0]["memory_mb"], 15.0)

            mock_child.memory_info.return_value.rss = 15 * 1024 * 1024
            profiler.checkpoint("child_allocated")
            self.assertEqual(profiler.records[1]["memory_mb"], 25.0)
            self.assertAlmostEqual(profiler.records[1]["delta_mb"], 10.0, places=1)

            mock_parent.children.return_value = []
            profiler.checkpoint("child_terminated")
            self.assertEqual(profiler.records[2]["memory_mb"], 10.0)
            self.assertAlmostEqual(profiler.records[2]["delta_mb"], -5.0, places=1)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_access_denied_is_skipped(self):
        # Test that AccessDenied exceptions when accessing child memory are handled gracefully.
        import psutil

        # Create real process object
        real_process = psutil.Process()

        # Create mock children - one accessible, one raises AccessDenied
        mock_good_child = MagicMock()
        mock_good_child.pid = 9001
        mock_good_child_info = MagicMock()
        mock_good_child_info.rss = 5 * 1024 * 1024  # 5 MB
        mock_good_child.memory_info.return_value = mock_good_child_info

        mock_bad_child = MagicMock()
        mock_bad_child.pid = 9002
        mock_bad_child.memory_info.side_effect = psutil.AccessDenied(9002, "test_process", "Access denied")

        with (
            patch.object(real_process, "children", return_value=[mock_good_child, mock_bad_child]),
            patch("psutil.Process", return_value=real_process),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            profiler.start()

            # Should count parent + good_child, skip bad_child
            # The exact parent memory varies, but should be > 0
            first_memory = profiler.records[0]["memory_mb"]
            self.assertGreater(first_memory, 5.0)  # At least the 5MB from good child + parent

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_child_process_no_such_process_is_skipped(self):
        # Test that NoSuchProcess exceptions when accessing child memory are handled gracefully.
        import psutil

        # Create real process object
        real_process = psutil.Process()

        # Create mock children - one accessible, one raises NoSuchProcess
        mock_good_child = MagicMock()
        mock_good_child.pid = 8001
        mock_good_child_info = MagicMock()
        mock_good_child_info.rss = 8 * 1024 * 1024  # 8 MB
        mock_good_child.memory_info.return_value = mock_good_child_info

        mock_terminated_child = MagicMock()
        mock_terminated_child.pid = 8002
        mock_terminated_child.memory_info.side_effect = psutil.NoSuchProcess(8002, "test_process", "Process terminated")

        with (
            patch.object(real_process, "children", return_value=[mock_good_child, mock_terminated_child]),
            patch("psutil.Process", return_value=real_process),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            profiler.start()

            # Should count parent + good_child, skip terminated_child
            # The exact parent memory varies, but should be > 8 MB
            first_memory = profiler.records[0]["memory_mb"]
            self.assertGreater(first_memory, 8.0)  # At least the 8MB from good child + parent

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_all_children_inaccessible(self):
        # Test behavior when all child processes raise exceptions.
        import psutil

        # Create real process object
        real_process = psutil.Process()
        parent_memory = real_process.memory_info().rss / (1024 * 1024)

        # Create mock children - all raise exceptions
        mock_child1 = MagicMock()
        mock_child1.pid = 7001
        mock_child1.memory_info.side_effect = psutil.AccessDenied(7001, "test_process", "Access denied")

        mock_child2 = MagicMock()
        mock_child2.pid = 7002
        mock_child2.memory_info.side_effect = psutil.NoSuchProcess(7002, "test_process", "Process terminated")

        with (
            patch.object(real_process, "children", return_value=[mock_child1, mock_child2]),
            patch("psutil.Process", return_value=real_process),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)
            profiler.start()

            # Should count only parent memory since all children are inaccessible
            first_memory = profiler.records[0]["memory_mb"]
            # Should be approximately the parent memory (allow some variance)
            self.assertAlmostEqual(first_memory, parent_memory, delta=1.0)

            profiler.stop()

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_metric_definitions_in_output(self):
        # Test that metric definitions are included as comments in the output YAML file.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            profiler.start()
            profiler.checkpoint("test_step")
            profiler.stop()

            self.assertTrue(os.path.exists(self.output_file))

            with open(self.output_file) as f:
                content = f.read()

                # Verify metric definitions section is present
                self.assertIn("# METRIC DEFINITIONS", content)

                # Verify summary metric definitions
                self.assertIn("# total_quantization_time_seconds:", content)
                self.assertIn("# peak_memory_mb:", content)

                # Verify checkpoint metric definitions
                self.assertIn("# step:", content)
                self.assertIn("# timestamp:", content)
                self.assertIn("# relative_time_secs:", content)
                self.assertIn("# memory_mb:", content)
                self.assertIn("# delta_mb:", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_register_custom_checkpoint_metric(self):
        # Test that custom checkpoint metrics can be registered and collected.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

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
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Register custom metric before start
            custom_metric = CustomCounterMetric()
            profiler.register_metric(custom_metric)

            profiler.start()
            self.assertEqual(profiler.records[0]["custom_counter"], 1)

            profiler.checkpoint("step_1")
            self.assertEqual(profiler.records[1]["custom_counter"], 2)

            profiler.checkpoint("step_2")
            self.assertEqual(profiler.records[2]["custom_counter"], 3)

            profiler.stop()

            # Verify custom metric definition is in output
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("# custom_counter:", content)
                self.assertIn("increments at each checkpoint", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_register_custom_summary_metric(self):
        # Test that custom summary metrics can be registered and collected.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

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
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Register custom metric before start
            profiler.register_metric(CustomSummaryMetric())

            profiler.start()
            profiler.checkpoint("test_step")
            profiler.stop()

            # Verify custom metric is in output
            with open(self.output_file) as f:
                content = f.read()
                self.assertIn("custom_summary", content)
                self.assertIn("test_value", content)
                self.assertIn("# custom_summary:", content)

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_register_metric_invalid_type(self):
        # Test that registering an invalid metric type raises TypeError.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            with self.assertRaises(TypeError):
                profiler.register_metric("not_a_metric")

    @patch.dict(os.environ, {"QUARK_PROFILING": "1"}, clear=True)
    def test_default_metrics_registered(self):
        # Test that default metrics are automatically registered.
        mock_process = MagicMock()
        mock_process.memory_info.return_value.rss = 10 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process

        with (
            patch.dict(sys.modules, {"psutil": mock_psutil}),
            patch("quark.shares.profiler.profiler._is_package_available", return_value=(True, "5.9.0")),
        ):
            profiler = GlobalProfiler(output_path=self.output_file)

            # Check that default summary metrics are registered
            summary_names = [m.name for m in profiler.summary_metrics]
            self.assertIn("total_quantization_time_seconds", summary_names)
            self.assertIn("peak_memory_mb", summary_names)

            # Check that default checkpoint metrics are registered
            checkpoint_names = [m.name for m in profiler.checkpoint_metrics]
            self.assertIn("step", checkpoint_names)
            self.assertIn("timestamp", checkpoint_names)
            self.assertIn("relative_time_secs", checkpoint_names)
            self.assertIn("memory_mb", checkpoint_names)
            self.assertIn("delta_mb", checkpoint_names)


if __name__ == "__main__":
    unittest.main()
