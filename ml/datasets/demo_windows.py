"""Memory-mapped human demonstrations sampled in recurrent chunks."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
from typing import Any, NamedTuple, NotRequired, TypedDict

import torch
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence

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


@dataclass(kw_only=True)
class SampledDemoBatch(DemoBatch):
    """Packed input order and the inverse map back to batch-first supervision."""

    packed_rows: Tensor
    batch_sizes: Tensor  # PackedSequence requires CPU int64.
    supervised_positions: Tensor
    supervised_rows: Tensor
    macro_rows: Tensor  # Both CE indices are relative to supervised_rows.
    delay_rows: Tensor


def _cache_columns(data: DemoBatch, device: torch.device) -> DemoBatch:
    """Keep compact dtypes and leave at least 75% of available memory for training."""
    if device.type != "cuda":
        return data
    # Set TH123_DEMO_CACHE_MIB=0 to opt out, e.g. on a shared GPU.
    limit = int(os.environ.get("TH123_DEMO_CACHE_MIB", "512")) * 1024**2
    columns = (
        data.dense,
        data.tokens,
        data.macro,
        data.delay,
        data.macro_mask,
        data.delay_mask,
        data.is_cancel_context,
        data.supervise_mask,
    )
    size = sum(column.nbytes for column in columns)
    if size > limit:
        return data
    free, total = torch.cuda.mem_get_info(device)
    budget = total * torch.cuda.get_per_process_memory_fraction(device.index)
    if size * 4 > min(free, budget - torch.cuda.memory_reserved(device)):
        return data
    try:
        return DemoBatch(*(column.to(device) for column in columns))
    except torch.cuda.OutOfMemoryError:
        return data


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
        if not isinstance(window, dict) or not window:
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
        basic_hold_cadence: int = 1,
        cycle_head: bool = False,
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
        if not isinstance(meta, dict):
            raise ValueError("Invalid demo metadata")
        if meta.get("cycleHead", False) is not cycle_head:
            raise ValueError("Incompatible demo cycleHead")
        cadence = meta.get("basicHoldCadence", 1)
        if type(cadence) is not int or cadence < 1 or cadence != basic_hold_cadence:
            raise ValueError("Incompatible demo basicHoldCadence")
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
        self._macro_choices = torch.zeros(rows, dtype=torch.bool)
        if cycle_head and (self._columns.macro == _MACRO_NAMES.index("CYCLE_HAND")).any():
            raise ValueError("Unexpected standalone cycle in conditional demo")
        self._delay_choices = torch.zeros(rows, dtype=torch.bool)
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
        self._supervise = self._columns.supervise_mask
        self._columns = _cache_columns(self._columns, device)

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
            bits = data.delay_mask[rows, macro].long() & ((1 << DELAYS) - 1)
            legal_delay = (bits & (1 << delay)) > 0
            if (~(legal_macro & legal_delay)).any():
                raise ValueError("Illegal supervised demo target")
            self._macro_choices[rows] = data.macro_mask[rows].bool().sum(1) > 1
            multiple_delays = (bits & (bits - 1)) != 0
            self._delay_choices[rows] = data.is_cancel_context[rows].bool() & multiple_delays

    def sample(self) -> SampledDemoBatch:
        """Draw with replacement and zero-pad the tail of every short chunk."""
        pools = self._rng.choices(self._pools, self._pool_weights, k=self.batch_size)
        chunks = [self._rng.choice(self._chunks[pool]) for pool in pools]
        length = self.chunk_length + max(chunk.start - chunk.context for chunk in chunks)
        context, starts, ends, finishers = torch.tensor(chunks).T
        indices = context[:, None] + torch.arange(length)
        padding = indices >= ends[:, None]
        indices.masked_fill_(padding, -1)
        supervised = (indices >= starts[:, None]) & ~padding
        supervised &= self._supervise[indices].bool()
        finisher = supervised & (indices == finishers[:, None])

        # Pack integer row numbers on CPU. This avoids sorting/scattering wide
        # projections on the GPU or unpacking the GRU output into padded lanes.
        flat = torch.arange(indices.numel()).view_as(indices)
        packed = pack_padded_sequence(flat, ends - context, batch_first=True, enforce_sorted=False)
        inverse = torch.empty(indices.numel(), dtype=torch.long)
        inverse[packed.data] = torch.arange(len(packed.data))
        rows = supervised.flatten().nonzero().flatten()
        targets = indices.flatten()[rows]
        macro_rows = self._macro_choices[targets].nonzero().flatten()
        delay_rows = self._delay_choices[targets].nonzero().flatten()

        data = self._columns
        # A single asynchronous upload for all row indices and both masks.
        metadata = (
            packed.data,
            inverse[rows],
            rows,
            macro_rows,
            delay_rows,
            supervised.flatten(),
            finisher.flatten(),
            indices.flatten() if data.dense.is_cuda else indices.new_empty(0),
        )
        uploaded = torch.cat(metadata).to(self.device, non_blocking=True)
        packed_rows, positions, rows, macro_rows, delay_rows, supervised, finisher, gather = (
            torch.split_with_sizes(uploaded, [len(t) for t in metadata])
        )
        if data.dense.is_cuda:
            indices = gather.view_as(indices)
            padding = indices < 0

        def pack(column: Tensor, dtype: torch.dtype | None = None) -> Tensor:
            mask = padding if column.ndim == 1 else padding[..., None]
            return (
                column[indices]
                .masked_fill_(mask, 0)
                .to(self.device, dtype or column.dtype, non_blocking=True)
            )

        return SampledDemoBatch(
            pack(data.dense),
            pack(data.tokens, torch.long),
            pack(data.macro, torch.long),
            pack(data.delay, torch.long),
            pack(data.macro_mask),
            pack(data.delay_mask),
            pack(data.is_cancel_context, torch.bool),
            supervised.view_as(indices).bool(),
            finisher.view_as(indices).bool(),
            packed_rows=packed_rows,
            batch_sizes=packed.batch_sizes,
            supervised_positions=positions,
            supervised_rows=rows,
            macro_rows=macro_rows,
            delay_rows=delay_rows,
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
