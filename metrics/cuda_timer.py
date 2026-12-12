"""Deferred readout of sampled CUDA spans in milliseconds."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.cuda import Event, Stream


class CudaEventTimer:
    """Time work enqueued on the CUDA stream current at start().

    Call start() and end() for each span. The first span and every sample_every
    spans after it enqueue events. Poll or flush at batch boundaries to reclaim
    completed events. When CUDA is unavailable the timer returns no readings.
    """

    def __init__(self, *, enabled: bool = True, sample_every: int = 1) -> None:
        if sample_every < 1:
            raise ValueError("sample_every must be positive")
        self._backend: tuple[Callable[[], Event], Callable[[], Stream]] | None = None
        self._sample_every = sample_every
        self._remaining = 0
        self._active: tuple[Event, Stream] | None = None
        self._pending: deque[tuple[Event, Event]] = deque()

        if enabled:
            try:
                from torch import cuda as torch_cuda
            except ImportError:
                return
            if torch_cuda.is_available():
                self._backend = (
                    partial(torch_cuda.Event, enable_timing=True),
                    torch_cuda.current_stream,
                )

    @property
    def enabled(self) -> bool:
        return self._backend is not None

    @contextmanager
    def record(self) -> Iterator[None]:
        """Enqueue a sampled span. Read completed timings at a later boundary."""
        self.start()
        try:
            yield
        finally:
            self.end()

    def start(self) -> bool:
        """Enqueue the start event when this span is sampled."""
        if self._backend is None:
            return False
        if self._active is not None:
            raise RuntimeError("Call end() before starting another CUDA span")
        if self._remaining:
            self._remaining -= 1
            return False
        create_event, current_stream = self._backend
        stream = current_stream()
        start = create_event()
        start.record(stream)
        self._active = (start, stream)
        self._remaining = self._sample_every - 1
        return True

    def end(self) -> None:
        """Enqueue the end event on the start stream without waiting."""
        if self._backend is None or self._active is None:
            return
        start, stream = self._active
        end = self._backend[0]()
        end.record(stream)
        self._pending.append((start, end))
        self._active = None

    def poll_ready(self) -> list[float]:
        """Return completed measurements without waiting for pending events."""
        return self.flush()

    def flush(self, *, synchronize: bool = False) -> list[float]:
        """Collect completed spans. Wait for queued end events only when requested."""
        readings: list[float] = []
        for _ in range(len(self._pending)):
            start, end = self._pending[0]
            if synchronize:
                end.synchronize()
            elif not end.query():  # type: ignore[no-untyped-call]  # PyTorch omits the bool annotation.
                self._pending.rotate(-1)
                continue
            readings.append(start.elapsed_time(end))
            self._pending.popleft()
        return readings
