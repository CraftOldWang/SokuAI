# 链路 4 · 训练流水线性能遥测。每次更新汇总 Python 阶段耗时、worker 耗时分位数与 GC，并附上可获取的内存及 CUDA 指标。
"""Update-level timing and resource summaries for macro PPO."""

import ctypes
import os
import struct
from ctypes import wintypes

import numpy as np
import torch


WORKER_PHASES = (
    "simStepMs",
    "p1MaskMs",
    "p1NnMs",
    "p2MaskMs",
    "p2NnMs",
    "p2OtherMs",
    "obsRewardMs",
    "workerOtherMs",
)
# Phase durations, GC count and GC pause, all little-endian doubles.
WORKER_TELEMETRY = struct.Struct("<10d")
MIB = 1024**2


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("pageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t)
        for name in (
            "peakWorkingSet",
            "workingSet",
            "quotaPeakPagedPool",
            "quotaPagedPool",
            "quotaPeakNonPagedPool",
            "quotaNonPagedPool",
            "pagefile",
            "peakPagefile",
        )
    ]


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("memoryLoad", wintypes.DWORD)] + [
        (name, ctypes.c_uint64)
        for name in (
            "totalPhys",
            "availPhys",
            "totalPagefile",
            "availPagefile",
            "totalVirtual",
            "availVirtual",
            "availExtendedVirtual",
        )
    ]


def windows_memory(node_pids):
    if os.name != "nt":
        return None, None, None
    try:
        kernel = ctypes.WinDLL("kernel32")
        memory_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        )
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(MemoryStatus),)
    except (AttributeError, OSError):
        return None, None, None

    def rss(handle):
        counters = ProcessMemoryCounters(size=ctypes.sizeof(ProcessMemoryCounters))
        return (
            counters.workingSet / MIB
            if memory_info(handle, ctypes.byref(counters), counters.size)
            else None
        )

    node_rss = []
    for pid in node_pids:
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if handle:
            try:
                node_rss.append(rss(handle))
            finally:
                kernel.CloseHandle(handle)
        else:
            node_rss.append(None)
    memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    available = (
        memory.availPhys / MIB if kernel.GlobalMemoryStatusEx(ctypes.byref(memory)) else None
    )
    return (None if None in node_rss else sum(node_rss), rss(kernel.GetCurrentProcess()), available)


def resources(workers, device):
    node, python, available = windows_memory({worker.pid for worker in workers})
    return {
        "nodeRssMb": node,
        "pythonRssMb": python,
        "sysAvailRamMb": available,
        "cudaAllocMb": torch.cuda.memory_allocated(device) / MIB if device.type == "cuda" else None,
        "cudaReservedMb": torch.cuda.memory_reserved(device) / MIB
        if device.type == "cuda"
        else None,
        "diskWrittenKb": 0.0,
    }


def summarize(
    elapsed_ms,
    timing,
    batch_sizes,
    worker_samples,
    mean_js_ms,
    resource_metrics,
    gc_tail,
    step_times=None,
):
    python = {
        key: timing.get(phase, 0.0) * 1000
        for key, phase in (
            ("ipcMs", "ipc"),
            ("weightSyncMs", "weightSync"),
            ("packMs", "pack"),
            ("onlineInferMs", "online"),
            ("postRolloutMs", "post"),
            ("waitWorkerMs", "receive"),
            ("resetMs", "reset"),
            ("ppoUpdateMs", "ppo"),
            ("rolloutSleepMs", "throttle"),
        )
    }
    python["otherMs"] = elapsed_ms - sum(python.values())
    samples = np.concatenate(worker_samples)
    durations = samples[:, 0] if step_times is None else np.concatenate(step_times)
    # 各阶段先跨 worker 求和再除以 worker 数；最慢 worker 与均值的差距另用每个 worker 的累计耗时计算。
    phases = dict(zip(WORKER_PHASES[:-1], samples[:, 1 : len(WORKER_PHASES)].sum(axis=0).tolist()))
    phases = {key: value / len(worker_samples) for key, value in phases.items()}
    phases["workerOtherMs"] = mean_js_ms - sum(phases.values())
    p50, p95, p99 = np.percentile(durations, (50, 95, 99)).tolist()
    batch_p50, batch_p95 = (
        np.percentile(batch_sizes, (50, 95)).tolist() if batch_sizes else (0.0, 0.0)
    )
    worker_totals = np.asarray([sum(row[0] for row in group) for group in worker_samples])
    minimum, mean, maximum = (
        float(worker_totals.min()),
        float(worker_totals.mean()),
        float(worker_totals.max()),
    )
    return {
        "pythonBreakdownMs": python,
        "inferBatch": {
            "calls": len(batch_sizes),
            "mean": sum(batch_sizes) / len(batch_sizes) if batch_sizes else 0.0,
            "p50": batch_p50,
            "p95": batch_p95,
            "max": max(batch_sizes, default=0),
        },
        "workerBreakdownMs": phases,
        "workerStepTailMs": {
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "max": float(durations.max()),
            "count": durations.size,
        },
        "stragglerMs": {
            "gapMs": maximum - mean,
            "spreadMs": maximum - minimum,
            "minWorkerMs": minimum,
            "meanWorkerMs": mean,
            "maxWorkerMs": maximum,
        },
        "nodeGc": {
            "count": int(samples[:, -2].sum()) + gc_tail[0],
            "pauseMs": float(samples[:, -1].sum()) + gc_tail[1],
        },
        "resources": resource_metrics,
    }
