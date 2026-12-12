from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

from ml.networks import create_layout
from ml.networks.policy import DELAYS, MACROS


@dataclass
class BCDataset:
    dense: Tensor
    tokens: Tensor
    macro: Tensor
    delay: Tensor
    weights: Tensor
    round_index: Tensor | None = None
    frame_index: Tensor | None = None
    macro_mask: Tensor | None = None
    delay_mask: Tensor | None = None
    block_ids: tuple[str, ...] | None = None
    episode_start: Tensor | None = None

    def __len__(self) -> int:
        return len(self.macro)

    def __post_init__(self) -> None:
        if not len(self) or any(
            isinstance(x, Tensor) and len(x) != len(self) for x in vars(self).values()
        ):
            raise ValueError("Inconsistent batch lengths")
        if (
            self.weights.shape != self.macro.shape
            or not torch.isfinite(self.weights).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("Invalid sample weights")
        for col in (self.round_index, self.frame_index):
            if col is not None and (
                col.dtype not in (torch.int64, torch.int32) or col.shape != self.macro.shape
            ):
                raise ValueError("Expected integer positions")

    def select(self, indices: Tensor, device: torch.device | str = "cpu") -> BCDataset:
        def take(t: Tensor) -> Tensor:
            return t[indices].to(device)

        def optional(t: Tensor | None) -> Tensor | None:
            return take(t) if t is not None else None

        return BCDataset(
            take(self.dense),
            take(self.tokens),
            take(self.macro),
            take(self.delay),
            take(self.weights),
            optional(self.round_index),
            optional(self.frame_index),
            optional(self.macro_mask),
            optional(self.delay_mask),
            self.block_ids,
            optional(self.episode_start),
        )

    @classmethod
    def load(cls, path: Path, *, repeat_weight: float = 1.0, demo_weight: float = 1.0) -> BCDataset:
        meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
        layout = create_layout(tuple(meta["blockIds"]))
        if meta["layoutFingerprint"] != layout.fingerprint or meta["macroCount"] != MACROS:
            raise ValueError("Incompatible BC layout")
        n = int(meta["totalMacroSteps"])

        def column(name: str, dtype: torch.dtype, width: int = 1) -> Tensor:
            file = path / name
            if file.stat().st_size != n * width * dtype.itemsize:
                raise ValueError("Invalid column " + name)
            data = torch.from_file(str(file), size=n * width, dtype=dtype)
            return data if width == 1 else data.view(n, width)

        def position(key: str) -> Tensor | None:
            name = key + ".u32"
            return column(name, torch.int32).long() & 0xFFFFFFFF if (path / name).exists() else None

        targets = column("targets.u16", torch.int16).long()
        flags = column("flags.u8", torch.uint8)
        macro = targets & 255
        delay = (targets >> 8) & 255
        valid = (flags & 1).bool()
        if ((macro >= MACROS) | (delay >= DELAYS)).any():
            raise ValueError("Invalid BC target")
        weight = valid.float() * demo_weight
        starts = torch.zeros(n, dtype=torch.bool)
        starts[0] = True
        repeat = (macro[1:] == macro[:-1]) & valid[:-1]
        for episode in meta["episodes"]:
            starts[episode["start"]] = True
            if episode["start"] > 0:
                repeat[episode["start"] - 1] = False
        weight[1:][repeat] *= repeat_weight
        return cls(
            column("dense.f32", torch.float32, layout.dense_dim + layout.capacity),
            column("tokens.i32", torch.int32, layout.token_dim).long(),
            macro,
            delay,
            weight,
            position("round_index"),
            position("frame_index"),
            column("macro_masks.u8", torch.uint8, MACROS),
            column("delay_masks.u8", torch.uint8, MACROS),
            layout.block_ids,
            starts,
        )


def mixed_batch(sources: Sequence[BCDataset], weights: Sequence[float] | None = None) -> BCDataset:
    if not sources or len({s.block_ids for s in sources}) != 1:
        raise ValueError("Expected compatible BC sources")
    scales = [1.0] * len(sources) if weights is None else weights
    if len(scales) != len(sources):
        raise ValueError("One weight per source")
    merged: dict[str, Tensor | None] = {}
    for field in fields(BCDataset):
        key = field.name
        if key == "block_ids":
            continue
        values = [getattr(s, key) for s in sources]
        if key == "episode_start":
            starts = []
            for s in sources:
                flags = (
                    s.episode_start.clone()
                    if s.episode_start is not None
                    else torch.zeros_like(s.macro, dtype=torch.bool)
                )
                flags[0] = True
                starts.append(flags)
            merged[key] = torch.cat(starts)
        elif all(v is None for v in values):
            merged[key] = None
        elif key == "weights":
            merged[key] = torch.cat([s.weights * w for s, w in zip(sources, scales)])
        elif key in ("round_index", "frame_index"):
            merged[key] = torch.cat(
                [torch.full_like(s.macro, -1) if v is None else v for s, v in zip(sources, values)]
            )
        elif any(v is None for v in values):
            raise ValueError("Inconsistent action masks")
        else:
            merged[key] = torch.cat(values)
    dense, tokens, macro, delay, weight = (
        merged[k] for k in ("dense", "tokens", "macro", "delay", "weights")
    )
    assert (
        dense is not None
        and tokens is not None
        and macro is not None
        and delay is not None
        and weight is not None
    )
    return BCDataset(
        dense,
        tokens,
        macro,
        delay,
        weight,
        merged["round_index"],
        merged["frame_index"],
        merged["macro_mask"],
        merged["delay_mask"],
        sources[0].block_ids,
        merged["episode_start"],
    )
