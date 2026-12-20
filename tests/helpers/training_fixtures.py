import json
from collections.abc import Sequence
from pathlib import Path
from struct import pack

from contracts import action_fingerprint
from ml.networks import create_layout
from ml.networks.policy import DELAYS, MACROS
from ml.rollout import Observation, Shard, Transition
from ml.rollout.transport import Action
from ml.sampling import EpisodeSpec
from ml.train.recipes import starter

LAYOUT = create_layout(starter("ppo").blockIds)
WIDTH = LAYOUT.dense_dim + LAYOUT.capacity
TOKENS = LAYOUT.token_dim
OBS = Observation((0.2,) * LAYOUT.dense_dim, (1, 2) + (0,) * (TOKENS - 2), (0,) * LAYOUT.capacity)


class Stub:
    def __init__(self, branch: int):
        self.branch = branch
        self.tick = 0

    def submit(self, actions: Sequence[Action]) -> None:
        self.ids = [a[0] for a in actions]
        self.tick += 1

    def receive(self) -> list[Transition]:
        end = self.tick % 2 == 0
        return [
            Transition(
                i,
                OBS,
                float(self.branch + 1),
                2,
                0.997**2,
                False,
                end,
                Observation((0.1,) * LAYOUT.dense_dim, (2,) * TOKENS, OBS.validity)
                if end
                else None,
            )
            for i in self.ids
        ]


def shard(spec: EpisodeSpec, branch: int = 0) -> Shard:
    return Shard(Stub(branch), {spec.seed: OBS})


def write_demo_dataset(
    path: Path,
    *,
    block_ids: tuple[str, ...] = LAYOUT.block_ids,
    windows: Sequence[tuple[int, int, tuple[str, ...]]] | None = None,
    supervise: Sequence[int] = (0, 1, 1, 1),
) -> Path:
    """Write a small contract-compatible dataset with two legal macros and delays."""
    path.mkdir(parents=True, exist_ok=True)
    layout = create_layout(block_ids)
    rows = len(supervise)
    meta = {
        "format": "human-combo-v1",
        "macroMode": "youmu",
        "layoutFingerprint": layout.fingerprint,
        "actionFingerprint": action_fingerprint(),
        "blockIds": list(block_ids),
        "denseDim": layout.dense_dim,
        "tokenDim": layout.token_dim,
        "validityDim": layout.capacity,
        "macroCount": MACROS,
        "delayCount": DELAYS,
        "rows": rows,
    }
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf8")
    if windows is None:
        windows = [(0, rows, ("high_damage",))]
    (path / "windows.json").write_text(
        json.dumps(
            [{"start": start, "length": length, "pools": pools} for start, length, pools in windows]
        ),
        encoding="utf8",
    )
    width = layout.dense_dim + layout.capacity
    (path / "dense.f32").write_bytes(
        b"".join(pack("<f", row + 1) + bytes(4 * (width - 1)) for row in range(rows))
        if width
        else b""
    )
    (path / "tokens.i32").write_bytes(pack("<i", 1) * (rows * layout.token_dim))
    (path / "macro.u8").write_bytes(bytes([1]) * rows)
    (path / "delay.u8").write_bytes(bytes([1]) * rows)
    (path / "macro_masks.u8").write_bytes((bytes([1, 1]) + bytes(MACROS - 2)) * rows)
    (path / "delay_masks.u16").write_bytes((bytes([3, 0, 3, 0]) + bytes(2 * (MACROS - 2))) * rows)
    (path / "is_cancel.u8").write_bytes(bytes([1]) * rows)
    (path / "supervise_mask.u8").write_bytes(bytes(supervise))
    return path
