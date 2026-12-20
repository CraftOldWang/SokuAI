"""可靠地发布同目录的训练报告和模型文件。"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


def publish(pending: Path, target: Path) -> None:
    """Windows 读者可能在短暂读取期间禁止原子替换。只重试共享冲突。"""
    try:
        for delay in (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
            try:
                pending.replace(target)
                return
            except OSError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33, 1224):
                    raise
                sleep(delay)
        pending.replace(target)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_output(target: Path) -> Iterator[Path]:
    """写入独占的同目录临时文件，关闭后再替换目标。"""
    with NamedTemporaryFile(
        dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False
    ) as stream:
        pending = Path(stream.name)
    try:
        yield pending
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    publish(pending, target)
