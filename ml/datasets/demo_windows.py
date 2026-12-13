"""Memory-mapped human demonstrations sampled in recurrent chunks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
from typing import Any, NamedTuple, NotRequired, TypedDict

import torch
from torch import Tensor

from contracts import action_fingerprint, load_action_contract
from ml.networks import create_layout
from ml.networks.policy import DELAYS, MACROS

POOLS = ("limit100", "forced_kd", "high_damage", "ch_conversion", "crossup_recovery")
_FINISHER_POOLS = frozenset(("limit100", "forced_kd", "high_damage"))
_MACRO_NAMES = load_action_contract().macroNames
_FIRST_ATTACK = _MACRO_NAMES.index("A")
_LAST_ATTACK = _MACRO_NAMES.index("ACTIVATE_TOP_CARD")


def attack_targets(macro: Tensor) -> Tensor:
    """Identify normal attacks, special moves and card activations."""
    return (macro >= _FIRST_ATTACK) & (macro <= _LAST_ATTACK)


@dataclass
class DemoBatch:
    """Batch-first observations, targets and masks, with validity appended to dense."""

    dense: Tensor
    tokens: Tensor
    macro: Tensor
    delay: Tensor
    macro_mask: Tensor
    delay_mask: Tensor
    is_cancel_context: Tensor
    supervise_mask: Tensor
    finisher_mask: Tensor | None = None


class DemoSamplerState(TypedDict):
    dataset_sha: str
    batch_size: int
    chunk_length: int
    burn_in_steps: NotRequired[int]
    pool_weights: dict[str, float]
    rng_state: tuple[Any, ...]


class _Chunk(NamedTuple):
    context: int
    start: int
    stop: int
    finisher: int


def _load_chunks(
    windows: object, data: DemoBatch, steps: int, burn_in_steps: int
) -> dict[str, list[_Chunk]]:
    if not isinstance(windows, list) or not windows:
        raise ValueError("Expected nonempty demo windows")
    chunks: dict[str, list[_Chunk]] = {pool: [] for pool in POOLS}
    supervise = data.supervise_mask
    attacks = attack_targets(data.macro) & supervise.bool()
    for window in windows:
        if not isinstance(window, dict):
            raise ValueError("Invalid demo window")
        start, length, pools = (window.get(key) for key in ("start", "length", "pools"))
        if (
            type(start) is not int
            or type(length) is not int
            or start < 0
            or length < 1
            or start + length > len(supervise)
            or not isinstance(pools, list)
            or not pools
            or any(pool not in POOLS for pool in pools)
            or len(set(pools)) != len(pools)
        ):
            raise ValueError("Invalid demo window range or pools")
        end = start + length
        active = supervise[start:end].nonzero().flatten()
        if not len(active):
            raise ValueError("Demo window has no supervised rows")
        # Resolve the final attack once per verified window, before splitting it.
        finisher = -1
        if not _FINISHER_POOLS.isdisjoint(pools):
            candidates = attacks[start:end].nonzero().flatten()
            if len(candidates):
                finisher = start + int(candidates[-1])
        first = start + max(0, int(active[0]) - steps + 1)
        for begin in range(first, end, steps):
            stop = min(begin + steps, end)
            if supervise[begin:stop].any():
                chunk = _Chunk(max(start, begin - burn_in_steps), begin, stop, finisher)
                for pool in pools:
                    chunks[pool].append(chunk)
    return chunks


class DemoSampler:
    """Choose a pool, then a chunk within it, independently for each batch lane."""

    def __init__(
        self,
        path: Path,
        *,
        block_ids: Sequence[str],
        batch_size: int,
        chunk_length: int,
        device: torch.device,
        seed: int = 221,
        pool_weights: Mapping[str, float] | None = None,
        burn_in_steps: int = 10,
    ) -> None:
        if batch_size < 1 or chunk_length < 1:
            raise ValueError("Expected positive demo batch size and chunk length")
        if type(burn_in_steps) is not int or burn_in_steps < 0:
            raise ValueError("Invalid demoBurnInSteps")
        self.burn_in_steps = burn_in_steps
        self.batch_size = batch_size
        self.chunk_length = chunk_length
        self.device = device
        self._rng = Random(seed)

        raw_meta = (path / "meta.json").read_bytes()
        meta = json.loads(raw_meta)
        if (
            not isinstance(meta, dict)
            or meta.get("format") != "human-combo-v1"
            or meta.get("macroMode") != "youmu"
        ):
            raise ValueError("Unsupported demo dataset format or macro mode")
        layout = create_layout(tuple(block_ids))
        if meta.get("layoutFingerprint") != layout.fingerprint or meta.get("blockIds") != list(
            layout.block_ids
        ):
            raise ValueError("Incompatible demo layoutFingerprint or blockIds")
        if meta.get("actionFingerprint") != action_fingerprint():
            raise ValueError("Incompatible demo actionFingerprint")
        for key, expected in (
            ("denseDim", layout.dense_dim),
            ("tokenDim", layout.token_dim),
            ("validityDim", layout.capacity),
            ("macroCount", MACROS),
            ("delayCount", DELAYS),
        ):
            value = meta.get(key)
            if type(value) is not int or value != expected:
                raise ValueError("Incompatible demo " + key)
        rows = meta.get("rows")
        if type(rows) is not int or rows < 1:
            raise ValueError("Invalid demo row count")

        def column(name: str, dtype: torch.dtype, width: int | None = None) -> Tensor:
            file = path / name
            size = rows if width is None else rows * width
            if file.stat().st_size != size * dtype.itemsize:
                raise ValueError("Invalid demo column " + name)
            if size == 0:
                return torch.empty((rows, 0), dtype=dtype)
            data = torch.from_file(str(file), size=size, dtype=dtype)
            return data if width is None else data.view(rows, width)

        self._columns = DemoBatch(
            column("dense.f32", torch.float32, layout.dense_dim + layout.capacity),
            column("tokens.i32", torch.int32, layout.token_dim),
            column("macro.u8", torch.uint8),
            column("delay.u8", torch.uint8),
            column("macro_masks.u8", torch.uint8, MACROS),
            column("delay_masks.u8", torch.uint8, MACROS),
            column("is_cancel.u8", torch.uint8),
            column("supervise_mask.u8", torch.uint8),
        )
        raw_windows = (path / "windows.json").read_bytes()
        self._dataset_sha = sha256(raw_meta + raw_windows).hexdigest()
        self._validate_targets()
        self._chunks = _load_chunks(
            json.loads(raw_windows), self._columns, chunk_length, burn_in_steps
        )
        weights = {} if pool_weights is None else dict(pool_weights)
        if any(
            pool not in POOLS
            or type(weight) not in (int, float)
            or not isfinite(weight)
            or weight < 0
            for pool, weight in weights.items()
        ):
            raise ValueError("Invalid demoPoolWeights")
        enabled = {
            pool: float(weights.get(pool, 1.0))
            for pool in POOLS
            if self._chunks[pool] and weights.get(pool, 1.0) > 0
        }
        if not enabled:
            raise ValueError("Demo weights disable all nonempty pools")
        scale = max(enabled.values())
        self._weights = {pool: weight / scale for pool, weight in enabled.items()}
        self._pools = tuple(self._weights)
        self._pool_weights = tuple(self._weights.values())

    def _validate_targets(self) -> None:
        """Scan compact label columns with bounded temporary memory."""
        data = self._columns
        for begin in range(0, len(data.macro), 65536):
            part = slice(begin, begin + 65536)
            supervise = data.supervise_mask[part]
            cancel = data.is_cancel_context[part]
            if ((supervise > 1) | (cancel > 1)).any():
                raise ValueError("Invalid demo supervision or cancel mask")
            rows = supervise.nonzero().flatten() + begin
            macro, delay = data.macro[rows].long(), data.delay[rows].long()
            if ((macro >= MACROS) | (delay >= DELAYS)).any():
                raise ValueError("Demo target outside action contract")
            legal_macro = data.macro_mask[rows, macro] > 0
            legal_delay = (data.delay_mask[rows, macro] & (1 << delay)) > 0
            if (~(legal_macro & legal_delay)).any():
                raise ValueError("Illegal supervised demo target")

    def sample(self) -> DemoBatch:
        """Draw with replacement and zero-pad the tail of every short chunk."""
        pools = self._rng.choices(self._pools, self._pool_weights, k=self.batch_size)
        chunks = [self._rng.choice(self._chunks[pool]) for pool in pools]
        length = self.chunk_length + max(chunk.start - chunk.context for chunk in chunks)
        context, starts, ends, finishers = torch.tensor(chunks).T
        indices = context[:, None] + torch.arange(length)
        padding = indices >= ends[:, None]
        indices.masked_fill_(padding, 0)
        supervised = (indices >= starts[:, None]) & ~padding
        supervised &= self._columns.supervise_mask[indices].bool()
        finisher = supervised & (indices == finishers[:, None])

        def pack(column: Tensor, dtype: torch.dtype | None = None) -> Tensor:
            mask = padding if column.ndim == 1 else padding[..., None]
            return column[indices].masked_fill_(mask, 0).to(self.device, dtype or column.dtype)

        data = self._columns
        return DemoBatch(
            pack(data.dense),
            pack(data.tokens, torch.long),
            pack(data.macro, torch.long),
            pack(data.delay, torch.long),
            pack(data.macro_mask),
            pack(data.delay_mask),
            pack(data.is_cancel_context, torch.bool),
            supervised.to(self.device),
            finisher.to(self.device),
        )

    def state_dict(self) -> DemoSamplerState:
        """Save the private RNG and the sampling configuration it belongs to."""
        return {
            "dataset_sha": self._dataset_sha,
            "batch_size": self.batch_size,
            "chunk_length": self.chunk_length,
            "burn_in_steps": self.burn_in_steps,
            "pool_weights": self._weights.copy(),
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: DemoSamplerState) -> None:
        """Resume draws from the exact saved point in the random stream."""
        if (
            state["dataset_sha"] != self._dataset_sha
            or state["batch_size"] != self.batch_size
            or state["chunk_length"] != self.chunk_length
            or state.get("burn_in_steps", self.burn_in_steps) != self.burn_in_steps
            or state["pool_weights"] != self._weights
        ):
            raise ValueError("Demo sampler checkpoint does not match dataset or configuration")
        self._rng.setstate(state["rng_state"])
