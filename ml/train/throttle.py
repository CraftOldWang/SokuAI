# 链路 4 · 训练资源控制。根据参数设置进程优先级、PyTorch 线程数和 CUDA 显存比例，并为训练循环提供可配置的休眠。
"""Optional process limits and synchronized idle time for shared GPUs."""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable

import torch

WINDOWS_PRIORITY_FLAGS = {"below_normal": 0x00004000, "idle": 0x00000040}


def nonnegative(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def fraction(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a fraction in (0, 1]")
    return number


def add_limits(parser: argparse.ArgumentParser, positive_int: Callable[[str], int]) -> None:
    parser.add_argument(
        "--gpu-mem-fraction",
        type=fraction,
        help="CUDA allocator limit as a fraction of device VRAM",
    )
    parser.add_argument(
        "--torch-threads", type=positive_int, help="Number of PyTorch CPU computation threads"
    )
    parser.add_argument(
        "--process-priority",
        choices=("normal", "below_normal", "idle"),
        default="normal",
        help="Lower the training process priority",
    )


def subprocess_priority_flags(args: argparse.Namespace) -> int:
    return WINDOWS_PRIORITY_FLAGS.get(args.process_priority, 0) if os.name == "nt" else 0


def apply_limits(args: argparse.Namespace, device: torch.device) -> None:
    if args.process_priority != "normal":
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            if not kernel.SetPriorityClass(
                kernel.GetCurrentProcess(), subprocess_priority_flags(args)
            ):
                raise ctypes.WinError()
        else:
            getattr(os, "nice")(5 if args.process_priority == "below_normal" else 10)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if device.type == "cuda" and args.gpu_mem_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)


def idle(seconds: float, device: torch.device) -> None:
    if seconds:
        # CUDA 先同步再休眠，使这段时间在先前排队的 GPU 工作完成后才开始计算。
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        time.sleep(seconds)
