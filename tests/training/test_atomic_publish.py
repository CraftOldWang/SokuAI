from pathlib import Path

import pytest

from ml.atomic import publish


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
    with pytest.raises(PermissionError, match="access denied"):
        publish(pending, dest)
