"""【ml/train/ 训练资源控制层】
为命令行训练提供进程优先级、线程数、显存占比和休眠选项。
入口解析参数后应用限制，训练循环可在批次间等待设备空闲。
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable

import torch

WINDOWS_PRIORITY_FLAGS = {"below_normal": 0x00004000, "idle": 0x00000040}


def nonnegative(value: str) -> float:
    """将命令行参数解析为有限的非负数，允许用零关闭休眠。"""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def fraction(value: str) -> float:
    """校验显存占比在 (0, 1] 内，按小数填写，例如 0.5 表示一半。"""
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a fraction in (0, 1]")
    return number


def add_thread_limits(parser: argparse.ArgumentParser, positive_int: Callable[[str], int]) -> None:
    parser.add_argument(
        "--torch-threads",
        type=positive_int,
        help="PyTorch intra-op threads (default cap of 2 for CUDA with at least 4 workers)",
    )
    parser.add_argument(
        "--torch-interop-threads", type=positive_int, help="PyTorch inter-op threads"
    )


def add_limits(parser: argparse.ArgumentParser, positive_int: Callable[[str], int]) -> None:
    """为训练命令注册三项资源限制，线程数沿用调用方的正整数校验器。"""
    parser.add_argument(
        "--gpu-mem-fraction",
        type=fraction,
        help="CUDA allocator limit as a fraction of device VRAM",
    )
    add_thread_limits(parser, positive_int)
    parser.add_argument(
        "--process-priority",
        choices=("normal", "below_normal", "idle"),
        default="normal",
        help="Lower the training process priority",
    )


def subprocess_priority_flags(args: argparse.Namespace) -> int:
    """将优先级选项转换为 Windows 子进程创建标志，默认优先级或其他系统使用 0。"""
    return WINDOWS_PRIORITY_FLAGS.get(args.process_priority, 0) if os.name == "nt" else 0


def apply_threads(
    device: torch.device,
    workers: int,
    torch_threads: int | None = None,
    torch_interop_threads: int | None = None,
) -> None:
    """为 CUDA 在线训练的 Node 进程留出 CPU，保留用户指定的线程数。"""
    if torch_threads is None and device.type == "cuda" and workers >= 4:
        torch_threads = min(2, torch.get_num_threads())
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)
    if (
        torch_interop_threads is not None
        and torch_interop_threads != torch.get_num_interop_threads()
    ):
        torch.set_num_interop_threads(torch_interop_threads)


def apply_limits(args: argparse.Namespace, device: torch.device) -> None:
    """按需降低当前进程优先级、限制 PyTorch 线程数，使用 CUDA 时还可限制分配器显存占比。"""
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
        elif hasattr(os, "nice"):
            os.nice(5 if args.process_priority == "below_normal" else 10)
    apply_threads(
        device,
        getattr(args, "workers", 0),
        args.torch_threads,
        getattr(args, "torch_interop_threads", None),
    )
    if device.type == "cuda" and args.gpu_mem_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)


def idle(seconds: float, device: torch.device) -> None:
    """在 CUDA 上先等已排队的工作完成再休眠 seconds 秒，传零时跳过同步和休眠。"""
    if seconds:
        # CUDA 先同步再休眠，使这段时间在先前排队的 GPU 工作完成后才开始计算。
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        time.sleep(seconds)


def quiet_limits(
    device: torch.device,
    torch_threads: int | None = None,
    torch_interop_threads: int | None = None,
) -> int:
    """安静模式保留已有的更低线程上限，返回子进程优先级标志。"""
    limits = argparse.Namespace(
        process_priority="below_normal",
        torch_threads=torch_threads or min(2, torch.get_num_threads()),
        torch_interop_threads=torch_interop_threads,
        gpu_mem_fraction=0.65,
    )
    apply_limits(limits, device)
    if torch_interop_threads is None:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # PyTorch 启动并行工作后无法再调整 inter-op。
    return subprocess_priority_flags(limits)
