"""可靠地发布同目录的训练报告和模型文件。"""

from pathlib import Path
from time import sleep


def publish(pending: Path, target: Path) -> None:
    """Windows 读者可能在短暂读取期间禁止原子替换。只重试共享冲突。"""
    for delay in (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            pending.replace(target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
    pending.replace(target)
