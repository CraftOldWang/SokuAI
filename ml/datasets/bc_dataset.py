"""读取示范时间线，分别保留决策监督、强制跨度和对局边界。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from random import Random
from typing import Literal

import torch
from torch import Tensor

from contracts import load_action_contract
from ml.networks import create_layout, fingerprints
from ml.networks.policy import DELAYS, MACROS

from .replay_split import grouped_split

EXPORTER_SEMANTICS_VERSION = 3
SUSTAINED_HOLDS = {
    "WAIT",
    "WALK_FORWARD",
    "DASH_FORWARD",
    "BACK_HIGH_GUARD",
    "CROUCH",
    "LOW_GUARD",
    "HOLD_CHARGE",
    *(f"FLY_{direction}" for direction in "12346789"),
}


@dataclass
class BCDataset:
    """原始列按录像顺序存放，窗口可用 [批量, 时间] 索引。"""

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
    macro_mode: Literal["youmu", "generic"] = "youmu"

    supervision_mask: Tensor | None = None
    forced: Tensor | None = None
    basic_hold_cadence: int = 1
    char_id: int = 5
    hold_cadence: int = 4
    obs_delay_frames: int = 0

    @property
    def supervised(self) -> Tensor:
        """只有带监督且权重为正的决策参与损失。"""
        valid = self.weights > 0
        if self.supervision_mask is not None:
            valid &= self.supervision_mask
        if self.forced is not None:
            valid &= ~self.forced
        return valid

    @property
    def validation_rows(self) -> Tensor:
        """验证只按标签与强制位筛选，旧数据用正权重标记标签。"""
        labels = self.supervision_mask if self.supervision_mask is not None else self.weights > 0
        return labels & ~self.forced_rows

    @property
    def forced_rows(self) -> Tensor:
        """旧版示范未单列强制位时，沿用无监督行作为等待跨度。"""
        if self.forced is not None:
            return self.forced
        return ~self.supervision_mask if self.supervision_mask is not None else self.weights == 0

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
        for flag in (self.episode_start, self.supervision_mask, self.forced):
            if flag is not None and (flag.dtype != torch.bool or flag.shape != self.macro.shape):
                raise ValueError("Expected boolean sequence flags")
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
            self.macro_mode,
            optional(self.supervision_mask),
            optional(self.forced),
            self.basic_hold_cadence,
            self.char_id,
            self.hold_cadence,
            self.obs_delay_frames,
        )

    def sequence_bounds(self, reset_round: bool) -> tuple[BCDataset, Tensor, Tensor]:
        """按对局及可选的回合边界切分连续观测。"""
        starts = (
            self.episode_start.clone()
            if self.episode_start is not None
            else torch.zeros_like(self.macro, dtype=torch.bool)
        )
        if reset_round and self.round_index is not None:
            starts[1:] |= self.round_index[1:] != self.round_index[:-1]
        starts[0] = True
        begin = starts.nonzero().flatten()
        end = torch.cat((begin[1:], begin.new_tensor([len(self)])))
        return replace(self, episode_start=starts), begin, end

    def pack_window(
        self, begin: Tensor, end: Tensor, steps: int, device: torch.device
    ) -> BCDataset:
        """并行读取连续序列，右侧填充与空通道均排除在监督外。"""
        indices = begin[:, None] + torch.arange(steps, device=begin.device)
        padding = indices >= end[:, None]
        batch = self.select(indices.masked_fill(padding, 0), device)
        padding = padding.to(device)
        batch.weights.masked_fill_(padding, 0)
        assert batch.episode_start is not None
        batch.episode_start.masked_fill_(padding, False)
        batch.forced = batch.forced_rows | padding
        return batch

    def balanced_windows(
        self,
        *,
        lanes: int,
        steps: int,
        seed: int,
        reset_round: bool,
        stateful: bool = False,
        device: torch.device,
        resume_at: int = 0,
    ) -> Iterator[BCDataset]:
        """打乱连续窗口，将监督量相近的窗口分散到不同批次。"""
        if stateful or not reset_round:
            yield from self.match_windows(
                lanes, steps, seed, device, resume_at, reset_round=reset_round
            )
            return
        data, first, last = self.sequence_bounds(reset_round)
        pieces = (last - first + steps - 1) // steps
        sequence = torch.arange(len(first), device=first.device).repeat_interleave(pieces)
        offsets = (pieces.cumsum(0) - pieces).repeat_interleave(pieces)
        begin = (
            first[sequence] + (torch.arange(len(sequence), device=first.device) - offsets) * steps
        )
        end = torch.minimum(begin + steps, last[sequence])
        cumulative = torch.cat((begin.new_zeros(1), data.supervised.long().cumsum(0)))
        count = cumulative[end] - cumulative[begin]
        active = count.nonzero().flatten()
        if not len(active):
            raise ValueError("No valid labels")
        generator = torch.Generator().manual_seed(seed)
        shuffled = active[torch.randperm(len(active), generator=generator).to(active.device)]
        ordered = shuffled[count[shuffled].argsort(descending=True, stable=True)]
        batches = (len(ordered) + lanes - 1) // lanes
        # 每轮给各批分配一个窗口，交替方向以平衡监督行数。
        groups: list[list[int]] = [[] for _ in range(batches)]
        for i, index in enumerate(ordered.tolist()):
            row, column = divmod(i, batches)
            groups[column if row % 2 == 0 else batches - 1 - column].append(index)
        for group in torch.randperm(batches, generator=generator).tolist()[resume_at:]:
            starts = begin[groups[group]]
            ends = end[groups[group]]
            width = min(steps, int((ends - starts).max())) if batches == 1 else steps
            if batches > 1 and len(starts) < lanes:
                missing = starts.new_zeros(lanes - len(starts))
                starts = torch.cat((starts, missing))
                ends = torch.cat((ends, missing))
            yield data.pack_window(starts, ends, width, device)

    def match_windows(
        self,
        lanes: int,
        steps: int,
        seed: int,
        device: torch.device,
        resume_at: int = 0,
        *,
        reset_round: bool = False,
    ) -> Iterator[BCDataset]:
        """按整场或整回合分配通道，保留通道内的时间顺序。"""
        data, begin, end = self.sequence_bounds(reset_round)
        lanes = min(lanes, len(begin))
        groups: list[list[Tensor]] = [[] for _ in range(lanes)]
        sizes = [0] * lanes
        rng = Random(seed)
        for i in (end - begin).argsort(descending=True, stable=True).tolist():
            lane = sizes.index(min(sizes))
            groups[lane].append(torch.arange(int(begin[i]), int(end[i])))
            sizes[lane] += int(end[i] - begin[i])
        indices = torch.full((lanes, max(sizes)), -1, dtype=torch.long)
        for lane, group in enumerate(groups):
            rng.shuffle(group)
            indices[lane, : sizes[lane]] = torch.cat(group)
        # Split the last two windows evenly so a short tail never
        # becomes a near-empty optimizer step. Cursor offsets count windows.
        boundaries = [*range(0, indices.shape[1], steps), indices.shape[1]]
        if len(boundaries) >= 3:
            boundaries[-2] = (boundaries[-3] + boundaries[-1] + 1) // 2
        for index in range(resume_at, len(boundaries) - 1):
            selected = indices[:, boundaries[index] : boundaries[index + 1]]
            batch = data.select(selected.clamp_min(0).to(begin.device), device)
            padding = (selected < 0).to(device)
            batch.weights.masked_fill_(padding, 0)
            assert batch.episode_start is not None
            batch.episode_start.masked_fill_(padding, False)
            batch.forced = batch.forced_rows | padding
            yield batch

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        macro_mode: Literal["youmu", "generic"] = "youmu",
        char_id: int | None = None,
        basic_hold_cadence: int = 1,
        hold_cadence: int = 4,
        obs_delay_frames: int = 0,
        join_rounds: bool = False,
        repeat_weight: float = 1.0,
        demo_weight: float = 1.0,
        block_ids: Sequence[str] | None = None,
        split: Literal["all", "train", "val"] = "all",
        seed: int = 7,
    ) -> BCDataset:
        """按导出布局映射列，支持按块重排和按录像组划分训练集、验证集。"""
        meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
        delay_frames = meta.get("obsDelayFrames", 0)
        if (
            type(delay_frames) is not int
            or not 0 <= delay_frames <= 30
            or delay_frames != obs_delay_frames
        ):
            raise ValueError("Incompatible BC obsDelayFrames")
        if macro_mode not in ("generic", "youmu") or meta.get("macroMode") != macro_mode:
            raise ValueError(f"Expected {macro_mode} BC macroMode")
        if meta.get("actionsFingerprint") != fingerprints()["actionsFingerprint"]:
            raise ValueError("Incompatible BC actionsFingerprint")
        actions = load_action_contract()
        identity = meta.get("charId", 5 if macro_mode == "youmu" else None)
        if (
            type(identity) is not int
            or not 0 <= identity < 20
            or (char_id is not None and identity != char_id)
            or (macro_mode == "youmu" and identity != 5)
        ):
            raise ValueError("Incompatible BC charId")
        cadence = meta.get("basicHoldCadence", actions.basicHoldCadence)
        if type(cadence) is not int or cadence < 1 or cadence != basic_hold_cadence:
            raise ValueError("Incompatible BC basicHoldCadence")
        if meta.get("delayBuckets") != list(actions.delayBuckets):
            raise ValueError("Incompatible BC delayBuckets")
        for key, expected in (
            ("macroNames", list(actions.macroNames)),
            ("holdCadence", hold_cadence),
            ("cardOnlyCadence", actions.cardOnlyCadence),
        ):
            if key in meta and meta[key] != expected:
                raise ValueError("Incompatible BC " + key)
        layout = create_layout(tuple(meta["blockIds"]))
        if meta["layoutFingerprint"] != layout.fingerprint or meta["macroCount"] != MACROS:
            raise ValueError("Incompatible BC layout")
        requested = layout if block_ids is None else create_layout(tuple(block_ids))
        missing = [key for key in requested.block_ids if key not in layout.block_ids]
        if missing:
            raise ValueError(
                "Missing dataset blocks, re-export with --blocks: " + ", ".join(missing)
            )
        n = int(meta["totalMacroSteps"])

        if n < 1 or split not in ("all", "train", "val"):
            raise ValueError("Empty dataset or invalid split")

        hashes = meta.get("columnSha256")
        version = meta.get("exporterSemanticsVersion")
        if (hashes is not None and not isinstance(hashes, dict)) or (
            (hashes is not None or "exporterSemanticsVersion" in meta)
            and version != EXPORTER_SEMANTICS_VERSION
        ):
            raise ValueError("Incompatible BC exporter semantics")

        def column(name: str, dtype: torch.dtype, width: int = 1) -> Tensor:
            file = path / name
            if file.stat().st_size != n * width * dtype.itemsize:
                raise ValueError("Invalid column " + name)
            if hashes is not None:
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != hashes.get(name):
                        raise ValueError("BC column hash mismatch: " + name)
            if not width:
                return torch.empty((n, 0), dtype=dtype)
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
        forced = (flags & 8).bool() if meta.get("forcedFlag") == 8 else ~valid
        sustained = torch.tensor([name in SUSTAINED_HOLDS for name in actions.macroNames])
        hold = valid & ~forced & sustained[macro]
        repeat = (macro[1:] == macro[:-1]) & hold[1:] & hold[:-1]
        prev = None
        round_positions = position("round_index")
        for episode in meta["episodes"]:
            same_match = bool(
                join_rounds
                and round_positions is not None
                and prev is not None
                and all(
                    k in episode and episode[k] == prev.get(k)
                    for k in ("replayId", "side", "group")
                )
                and episode.get("round") == prev.get("round", -2) + 1
                and episode["start"] == prev["start"] + prev["length"]
                and int(round_positions[episode["start"]]) != int(round_positions[prev["start"]])
            )
            starts[episode["start"]] = not same_match
            prev = episode
            if episode["start"] > 0:
                repeat[episode["start"] - 1] = False
        weight[1:][repeat] *= repeat_weight
        dtype = meta.get("denseDtype", "f32")
        name = meta.get("denseFile", "dense.f32")
        if dtype not in ("f32", "f16") or name != f"dense.{dtype}":
            raise ValueError("Invalid BC dense format")
        if dtype == "f16" and hashes is None:
            raise ValueError("Missing BC dense checksum")
        dense = column(
            name,
            torch.float16 if dtype == "f16" else torch.float32,
            layout.dense_dim + layout.capacity,
        )
        tokens = column("tokens.i32", torch.int32, layout.token_dim)
        if requested != layout:
            offsets: dict[str, tuple[list[int], list[int], list[int]]] = {}
            d, t, m = 0, 0, layout.dense_dim
            for key, (dw, tw, slots) in zip(layout.block_ids, layout.entries):
                end_d, end_t = d + dw * (slots or 1), t + tw * (slots or 1)
                offsets[key] = (
                    list(range(d, end_d)),
                    list(range(t, end_t)),
                    list(range(m, m + slots)),
                )
                d, t, m = end_d, end_t, m + slots

            def indices(i: int) -> list[int]:
                return [j for key in requested.block_ids for j in offsets[key][i]]

            dense = dense[:, indices(0) + indices(2)]
            tokens = tokens[:, indices(1)]
        macro_mask = column("macro_masks.u8", torch.uint8, MACROS)
        delay_mask = column("delay_masks.u16", torch.uint16, MACROS).int()
        chosen = macro[:, None]
        legal = macro_mask.gather(1, chosen).flatten().bool()
        buckets = delay_mask.gather(1, chosen).flatten()
        if (valid & (~legal | ((buckets & (1 << delay)) == 0))).any():
            raise ValueError("Illegal BC label")
        dataset = cls(
            dense,
            tokens.long(),
            macro,
            delay,
            weight,
            round_positions,
            position("frame_index"),
            macro_mask,
            delay_mask,
            requested.block_ids,
            starts,
            macro_mode,
            valid,
            forced,
            cadence,
            identity,
            hold_cadence,
            delay_frames,
        )
        return dataset.partition(meta["episodes"], split, seed)

    def partition(self, episodes: list[dict[str, int | str]], split: str, seed: int) -> BCDataset:
        """以完整录像组为单位切分，确保同一录像的不同视角只属于一侧。"""
        if split == "all":
            return self
        groups = {str(ep["group"]) for ep in episodes}
        if len(groups) == 1 and split == "train":
            return self
        partition = grouped_split(groups, seed)
        selected = set(partition["trainSets"] if split == "train" else partition["valSets"])
        keep = torch.zeros(len(self), dtype=torch.bool)
        for ep in episodes:
            if str(ep["group"]) in selected:
                start = int(ep["start"])
                keep[start : start + int(ep["length"])] = True
        return self.select(torch.where(keep)[0])


def mixed_batch(sources: Sequence[BCDataset], weights: Sequence[float] | None = None) -> BCDataset:
    metadata = (
        "block_ids", "macro_mode", "char_id", "basic_hold_cadence", "hold_cadence", "obs_delay_frames"
    )
    if len({tuple(getattr(s, key) for key in metadata) for s in sources}) != 1:
        raise ValueError("Expected compatible BC sources")
    scales = [1.0] * len(sources) if weights is None else weights
    if len(scales) != len(sources):
        raise ValueError("One weight per source")
    merged: dict[str, Tensor | None] = {}
    for field in fields(BCDataset):
        key = field.name
        if key in metadata:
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
        elif key == "forced":
            merged[key] = torch.cat([s.forced_rows for s in sources])
        elif key == "supervision_mask":
            merged[key] = torch.cat([s.supervised for s in sources])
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
        sources[0].macro_mode,
        merged["supervision_mask"],
        merged["forced"],
        sources[0].basic_hold_cadence,
        sources[0].char_id,
        sources[0].hold_cadence,
        sources[0].obs_delay_frames,
    )
