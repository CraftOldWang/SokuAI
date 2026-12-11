import ctypes
import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from train_bc_gru import parse_args
from train_ppo_macro import args_for_run
from training_throttle import apply_limits, idle, subprocess_priority_flags


class ThrottleTest(unittest.TestCase):
    def test_cli_defaults_and_limits(self):
        for parse, flag in [
            (parse_args, "--batch-sleep-ms"),
            (args_for_run, "--minibatch-sleep-ms"),
        ]:
            with patch("sys.argv", ["train"]):
                args = parse()
            self.assertIsNone(args.gpu_mem_fraction)
            self.assertIsNone(args.torch_threads)
            self.assertEqual(args.process_priority, "normal")
            self.assertEqual(getattr(args, flag[2:].replace("-", "_")), 0)
            for key, value in [
                (flag, "-1"),
                ("--torch-threads", "0"),
                ("--gpu-mem-fraction", "1.01"),
                ("--process-priority", "high"),
            ]:
                with (
                    patch("sys.argv", ["train", key, value]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse()
            with patch(
                "sys.argv",
                ["train", flag, "15", "--gpu-mem-fraction", ".45", "--torch-threads", "4"],
            ):
                args = parse()
            with (
                patch("torch.cuda.set_per_process_memory_fraction") as mem,
                patch("torch.set_num_threads") as threads,
                patch("torch.set_num_interop_threads", side_effect=RuntimeError) as interop,
            ):
                apply_limits(args, torch.device("cpu"))
                mem.assert_not_called()
                apply_limits(args, torch.device("cuda"))
                mem.assert_called_once_with(0.45)
                threads.assert_called_with(4)
                self.assertEqual(interop.call_count, 2)
                interop.assert_called_with(1)

    def test_rollout_sleep_cli(self):
        with patch("sys.argv", ["train"]):
            self.assertEqual(args_for_run().rollout_sleep_ms, 0)
        for text in ("-1", "nan", "inf"):
            with (
                self.subTest(text=text),
                patch("sys.argv", ["train", "--rollout-sleep-ms", text]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                args_for_run()

    def test_process_priority_and_creation_flags(self):
        for priority, flag, adjustment in [
            ("normal", 0, 0),
            ("below_normal", 0x4000, 5),
            ("idle", 0x40, 10),
        ]:
            with (
                self.subTest(priority=priority),
                patch("sys.argv", ["train", "--process-priority", priority]),
            ):
                args = args_for_run()
                kernel = Mock()
                with (
                    patch("training_throttle.os", SimpleNamespace(name="nt")),
                    patch.object(ctypes, "windll", SimpleNamespace(kernel32=kernel), create=True),
                ):
                    self.assertEqual(subprocess_priority_flags(args), flag)
                    apply_limits(args, torch.device("cpu"))
                    if flag:
                        kernel.SetPriorityClass.assert_called_once_with(
                            kernel.GetCurrentProcess.return_value, flag
                        )
                    else:
                        kernel.SetPriorityClass.assert_not_called()
                nice = Mock()
                with patch("training_throttle.os", SimpleNamespace(name="posix", nice=nice)):
                    self.assertEqual(subprocess_priority_flags(args), 0)
                    apply_limits(args, torch.device("cpu"))
                    if adjustment:
                        nice.assert_called_once_with(adjustment)
                    else:
                        nice.assert_not_called()

    def test_gpu_is_idle_during_sleep(self):
        with patch("torch.cuda.synchronize") as sync, patch("time.sleep") as sleep:
            idle(0.0, torch.device("cuda"))
            sync.assert_not_called()
            sleep.assert_not_called()
            idle(0.015, torch.device("cuda"))
            sync.assert_called_once()
            sleep.assert_called_once_with(0.015)
