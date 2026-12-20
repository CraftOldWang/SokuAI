from pathlib import Path

import pytest

from ml.atomic import atomic_output, publish


def test_publish_retries_only_windows_sharing_conflicts(tmp_path, monkeypatch):
    pending = tmp_path / "model.tmp"
    dest = tmp_path / "model.json"
    pending.write_text("new")
    dest.write_text("old")
    attempts = 0
    original = Path.replace

    def busy(path, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert dest.read_text() == "old"
            error = PermissionError("sharing")
            error.winerror = 32
            raise error
        return original(path, target)

    monkeypatch.setattr(Path, "replace", busy)
    publish(pending, dest)
    assert attempts == 2 and dest.read_text() == "new" and not pending.exists()

    def denied(path, target):
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "replace", denied)
    pending.write_text("failed")
    with pytest.raises(PermissionError, match="access denied"):
        publish(pending, dest)
    assert not pending.exists() and dest.read_text() == "new"


def test_overlapping_writes_and_interrupted_writer(tmp_path: Path) -> None:
    target = tmp_path / "model.json"
    with atomic_output(target) as first:
        first.write_text("first")
        with atomic_output(target) as second:
            assert first.parent == second.parent == tmp_path and first != second
            second.write_text("second")
        assert target.read_text() == "second"
    assert target.read_text() == "first"
    with pytest.raises(InterruptedError), atomic_output(target) as pending:
        pending.write_text("partial")
        raise InterruptedError
    assert target.read_text() == "first" and list(tmp_path.iterdir()) == [target]


def test_mapped_file_retry_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "model.pt"
    target.write_text("old")
    attempts = 0

    def mapped(path: Path, dest: Path) -> None:
        nonlocal attempts
        attempts += 1
        error = OSError("mapped")
        setattr(error, "winerror", 1224)
        raise error

    monkeypatch.setattr(Path, "replace", mapped)
    monkeypatch.setattr("ml.atomic.sleep", lambda _: None)
    with pytest.raises(OSError, match="mapped"), atomic_output(target) as pending:
        pending.write_text("new")
    assert attempts == 8 and not pending.exists() and target.read_text() == "old"
