"""Check the offline conversion independently of runtime model loaders."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from contracts import action_fingerprint

FRAMES = (0, 1, 2, 4, 8, 14)
NEW = sorted(set(range(16)) - set(FRAMES))
CLI = [sys.executable, "tools/migrate-actor-delay16.py"]


def softmax(logits: list[float]) -> list[float]:
    peak = max(logits)
    masses = [math.exp(x - peak) for x in logits]
    return [x / sum(masses) for x in masses]


@pytest.mark.parametrize(
    "source",
    [
        Path("models/youmu_ppo_macro_v4_3_final.json"),
        Path("models/youmu_ppo_macro_v5_3_final.json"),
        Path("output/route3/runs/ppo_r3_p1/actor.json"),
    ],
)
def test_migrate_inference_actor(tmp_path: Path, source: Path) -> None:
    if not source.is_file():
        pytest.skip("Local actor artifact unavailable")
    original = source.read_bytes()
    target = tmp_path / "actor.json"
    subprocess.run([*CLI, source, "--out", target], check=True)
    assert source.read_bytes() == original
    actor = json.loads(target.read_bytes())
    if "recipe" in actor:
        assert actor["fingerprints"]["actionsFingerprint"] == action_fingerprint()
    else:
        assert actor["delayBuckets"] == list(range(16))
    old, new = json.loads(original)["weights"], actor["weights"]
    weight, bias = "delay_head.2.weight", "delay_head.2.bias"
    assert len(new[weight]) == len(new[bias]) == 16
    for key in (weight, bias):
        assert [new[key][i] for i in FRAMES] == old[key]
    width = len(old[weight][0])
    for i in NEW:
        assert new[weight][i] == [0.0] * width and new[bias][i] == -10000.0
    for sample in range(8):
        x = [math.sin(sample * j) for j in range(width)]
        before = [math.sumprod(x, w) + b for w, b in zip(old[weight], old[bias], strict=True)]
        after = [math.sumprod(x, w) + b for w, b in zip(new[weight], new[bias], strict=True)]
        assert [after[i] for i in FRAMES] == before
        probs = softmax(after)
        assert [probs[i] for i in FRAMES] == softmax(before)
        assert all(probs[i] == 0.0 for i in NEW)


def test_never_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "actor.json"
    original = json.dumps(
        {
            "arch": "gru_macro",
            "delayBuckets": FRAMES,
            "weights": {
                "delay_head.0.bias": [0],
                "delay_head.2.weight": [[1]] * 6,
                "delay_head.2.bias": [0] * 6,
            },
        }
    )
    path.write_text(original)
    result = subprocess.run([*CLI, path, "--out", path], capture_output=True)
    assert result.returncode and b"FileExistsError" in result.stderr
    assert path.read_text() == original
