from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from metrics import (
    CompositeMetricSink,
    CudaEventTimer,
    JsonlMetricSink,
    NoopMetricSink,
    TensorBoardMetricSink,
)


def test_jsonl_writes_only_on_flush_and_appends(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    sink = JsonlMetricSink(path)
    sink.increment("steps")
    sink.observe("latency", 2.5)
    assert not path.exists()

    sink.flush()
    sink.increment("steps", 3)
    sink.flush()
    sink.flush()
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"kind": "increment", "name": "steps", "value": 1},
        {"kind": "observe", "name": "latency", "value": 2.5},
        {"kind": "increment", "name": "steps", "value": 3},
    ]


def test_composite_forwards_to_each_sink(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.jsonl" for i in range(2)]
    sink = CompositeMetricSink([NoopMetricSink(), *(JsonlMetricSink(path) for path in paths)])
    sink.increment("frames", 6)
    sink.observe("score", -2)
    sink.flush()

    for path in paths:
        assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
            {"kind": "increment", "name": "frames", "value": 6},
            {"kind": "observe", "name": "score", "value": -2},
        ]


def test_tensorboard_sink_without_tensorboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    sink = TensorBoardMetricSink(tmp_path / "events")
    assert not sink.enabled
    sink.increment("frames")
    sink.observe("score", 2)
    sink.flush()
    sink.close()
    assert not (tmp_path / "events").exists()


def test_cuda_timer_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    timer = CudaEventTimer()
    assert not timer.enabled
    assert not timer.start()
    timer.end()
    assert timer.poll_ready() == []
    assert timer.flush(synchronize=True) == []


def test_cuda_timer_disabled_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    for enabled in (True, False):
        timer = CudaEventTimer(enabled=enabled)
        assert not timer.enabled
        assert not timer.start()
        timer.end()
        assert timer.poll_ready() == []
    with pytest.raises(ValueError, match="sample_every"):
        CudaEventTimer(sample_every=0)


def test_cuda_timer_defers_readout_until_event_is_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    calls: list[str] = []
    stream = object()
    ready = False

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self, event_stream: object) -> None:
            assert event_stream is stream
            calls.append("record")

        def query(self) -> bool:
            calls.append("query")
            return ready

        def synchronize(self) -> None:
            nonlocal ready
            calls.append("synchronize")
            ready = True

        def elapsed_time(self, end: Event) -> float:
            assert ready
            calls.append("elapsed")
            return 2.75

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)

    timer = CudaEventTimer(sample_every=2)
    assert timer.start()
    timer.end()
    assert not timer.start()
    timer.end()
    assert calls == ["record", "record"]
    assert timer.poll_ready() == []
    assert calls == ["record", "record", "query"]

    ready = True
    assert timer.poll_ready() == [2.75]
    assert timer.poll_ready() == []
    assert calls == ["record", "record", "query", "query", "elapsed"]

    ready = False
    assert timer.start()
    timer.end()
    assert timer.flush(synchronize=True) == [2.75]
    assert calls[-2:] == ["synchronize", "elapsed"]


def test_cuda_timer_with_real_cuda_events() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    data = torch.ones(4096, device="cuda")
    timer = CudaEventTimer()
    assert timer.start()
    data.add_(1)
    timer.end()
    timings = timer.poll_ready() + timer.flush(synchronize=True)
    assert len(timings) == 1
    assert math.isfinite(timings[0]) and timings[0] >= 0
    assert timer.poll_ready() == []
