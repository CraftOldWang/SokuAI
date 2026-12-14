"""Compare ready-shard storage with the original synchronous per-step writes."""

from dataclasses import fields
from itertools import count, cycle

import pytest
import torch

from ml.networks import Policy, StateEncoder, create_layout
from ml.networks.policy import MACROS
from ml.rollout import Observation, RolloutCollector, Shard, Transition
from ml.rollout.actor import ReadyActor
from ml.rollout.transport import Telemetry
from ml.rollout.workers import WorkerClient
from ml.sampling import EpisodeSpec

LAYOUT = create_layout(("self", "actions", "projectiles"))
IDENTITY = tuple(range(6))
# Keep the relative order of live and truncated critic inputs for bitwise FP32 checks.
PERMUTED = (4, 0, 5, 2, 1, 3)


def _obs(seed, tick):
    code = 17 * seed + tick
    return Observation(
        (code / 256,) * LAYOUT.dense_dim,
        (code % 3,) * LAYOUT.token_dim,
        tuple((code + j) % 2 for j in range(LAYOUT.capacity)),
        tuple(int((j + code) % 3 != 0) for j in range(MACROS)),
        tuple(3 << ((j + code) % 3) for j in range(MACROS)),
        round_start=code % 5 == 0,
        forced=code % 4 == 1,
    )


class _Worker(WorkerClient):
    def __init__(self, encoder, lanes):
        self.layout = encoder.layout
        self.semantics = encoder.semantics
        self.seeds = dict(enumerate(lanes))
        self.tick = 0
        self.telemetry = Telemetry(*(0 for _ in fields(Telemetry)))

    def submit(self, actions):
        self.actions = actions
        self.tick += 1

    def receive(self):
        rows = []
        for env_id, macro, delay in self.actions:
            seed = self.seeds[env_id]
            obs = _obs(seed, self.tick)
            # Four lanes end together. Two truncations per boundary and two live
            # lanes keep the reference bootstrap GEMMs at the same width.
            ended = self.tick % 2 == 0 and seed % 6 < 4
            terminated = ended and seed % 2 == 0
            duration = 1 + (self.tick + seed + delay) % 7
            rows.append(
                Transition(
                    env_id,
                    obs,
                    (macro - delay + seed) / 13,
                    duration,
                    0 if terminated else 0.997**duration,
                    terminated,
                    ended and not terminated,
                    _obs(seed, self.tick + 100) if ended else None,
                )
            )
        return rows

    def reset(self, episodes):
        for env_id, spec in episodes.items():
            self.seeds[env_id] = spec.seed
        return {i: _obs(spec.seed, self.tick) for i, spec in episodes.items()}


class _Replies:
    """Force a fast shard one step ahead, then return mixed times in reverse order."""

    def __init__(self, size):
        self.pending = {}
        self.split = True

    def submit(self, i, receive):
        assert i not in self.pending
        self.pending[i] = receive

    def receive(self):
        indices = sorted(self.pending, reverse=True)
        if self.split:
            indices = indices[:1]
        self.split = not self.split
        return [(i, self.pending.pop(i)()) for i in indices]

    def close(self, wait=True):
        if wait:
            assert not self.pending


class _StepReference(RolloutCollector):
    def _bootstrap(self, observations, state, encoder=None):
        # Match the ready collector's micro-batch width for the shared value head.
        estimate = super()._bootstrap
        if encoder is not None or len(observations) <= self.micro_batch:
            return estimate(observations, state, encoder)
        return torch.cat(
            [
                estimate(observations[i : i + self.micro_batch], state[i : i + self.micro_batch])
                for i in range(0, len(observations), self.micro_batch)
            ]
        )


def _run(model, order, *, asynchronous, swap=False):
    torch.manual_seed(173)
    shards = []
    for lanes in (order[:1], order[1:4], order[4:]):
        worker = _Worker(model.encoder, lanes)
        shards.append(Shard(worker, {i: _obs(lane, 0) for i, lane in enumerate(lanes)}))
    seeds = (6 * episode + lane for episode in count(1) for lane in range(4))

    def rebalance(free):
        lanes = list(free)
        return {lane: lanes[i ^ 1] for i, lane in enumerate(lanes)}

    def refill_slots(slots):
        assert slots == sorted(order.index(i) for i in range(4))
        return {
            slot: EpisodeSpec(next(seeds), "lua", "normal")
            for slot in sorted(slots, key=order.__getitem__)
        }

    collector_type = RolloutCollector if asynchronous else _StepReference
    by_slot = asynchronous and not swap
    # CPU matrix kernels can round differently at different row offsets.
    width = 2 if model.encoder.denseMean.is_cuda else 1
    with collector_type(
        model,
        shards,
        0.997,
        asynchronous=asynchronous,
        lane_order=order,
        micro_batch=width,
        refill=None if by_slot else lambda: EpisodeSpec(next(seeds), "lua", "normal"),
        refill_slots=refill_slots if by_slot else None,
        rebalance=rebalance if swap else None,
    ) as collector:
        batches = []
        for steps in (2, 2, 4):
            batch = collector.collect(steps)
            restore = [collector._logical_lanes.index(i) for i in IDENTITY]
            carry = [collector.hidden, collector.pending_reset]
            if collector.critic_hidden is not None:
                carry.append(collector.critic_hidden)
            batches.append((batch, [tensor[restore] for tensor in carry]))
        return batches, torch.rand(8, device=collector.hidden.device)


def _exact(actual, expected, name):
    assert actual.dtype == expected.dtype and actual.device == expected.device, name
    assert torch.equal(actual, expected), name
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ), name


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("critic", ["shared", "separate"])
@pytest.mark.parametrize("order,swap", [(IDENTITY, False), (PERMUTED, False), (PERMUTED, True)])
def test_batched_storage_matches_stock_per_step_writes(monkeypatch, device, critic, order, swap):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr("ml.rollout.collector.ReadyWorkers", _Replies)
    torch.manual_seed(7)
    semantics = {"resetOnRound": not swap, "observeForcedSpan": True}
    model = Policy(StateEncoder(LAYOUT.block_ids, 8, semantics), critic_mode=critic).to(device)
    reference, rng = _run(model, IDENTITY, asynchronous=False)
    actual, next_rng = _run(model, order, asynchronous=True, swap=swap)
    _exact(next_rng, rng, "rng")
    _compare_batches(reference, actual)


def _compare_batches(reference, actual, *, wide=False):
    def compare(new, old, name):
        # A wider GEMM can change FP32 rounding. Staged inputs and actions stay bitwise exact.
        if wide and name in ("log_prob", "value", "next_value", "hidden", "critic_hidden", "carry"):
            assert new.dtype == old.dtype == torch.float32
            assert new.shape == old.shape and (new - old).abs().max() < 1e-5, name
        else:
            _exact(new, old, name)

    # Compare only after storage reuse so a later update cannot silently alias an earlier one.
    for (expected, carry), (batch, current) in zip(reference, actual, strict=True):
        for field in fields(expected):
            if field.name == "metrics":
                continue
            old, new = getattr(expected, field.name), getattr(batch, field.name)
            if isinstance(old, torch.Tensor):
                compare(new, old, field.name)
            else:
                assert new == old, field.name
        for new, old in zip(current, carry, strict=True):
            compare(new, old, "carry" if old.is_floating_point() else "pending_reset")


class _WideReplies(_Replies):
    """Return each shard on its own, then drain all second steps and resets together."""

    def __init__(self, size):
        super().__init__(size)
        self.schedule = cycle([*range(size), None, None])

    def receive(self):
        index = next(self.schedule)
        indices = sorted(self.pending) if index is None else [index]
        return [(i, self.pending.pop(i)()) for i in indices]


def _wide_run(model, *, asynchronous):
    torch.manual_seed(173)
    # 195 rows need two graph launches. The 48 and 49 row shards reuse the same
    # graph while the first shard's recurrent state is still needed.
    order = tuple(reversed(range(195))) if asynchronous else tuple(range(195))
    shards = []
    for start, end in ((0, 48), (48, 97), (97, 178), (178, 195)):
        lanes = order[start:end]
        worker = _Worker(model.encoder, lanes)
        shards.append(Shard(worker, {i: _obs(lane, 0) for i, lane in enumerate(lanes)}))
    seeds = count(196)
    with RolloutCollector(
        model,
        shards,
        0.997,
        asynchronous=asynchronous,
        lane_order=order,
        micro_batch=32,
        refill=lambda: EpisodeSpec(next(seeds), "lua", "normal"),
    ) as collector:
        batches = []
        for _ in range(2):
            batch = collector.collect(4)
            carry = [collector.hidden, collector.pending_reset]
            if collector.critic_hidden is not None:
                carry.append(collector.critic_hidden)
            batches.append((batch, [tensor[list(order)] for tensor in carry]))
        if asynchronous and collector.hidden.is_cuda:
            actor = collector._ready_actor
            assert {key[0] for key in actor._buckets} == {32, 64, 96, 128}
            assert actor._readback.is_pinned()
        return batches, torch.rand(8, device=collector.hidden.device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("critic", ["shared", "separate"])
def test_whole_ready_groups_preserve_trajectory_and_carry(monkeypatch, device, critic):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr("ml.rollout.collector.ReadyWorkers", _WideReplies)
    torch.manual_seed(7)
    semantics = {"resetOnRound": True, "observeForcedSpan": True}
    model = Policy(StateEncoder(LAYOUT.block_ids, 8, semantics), critic_mode=critic).to(device)
    reference, rng = _wide_run(model, asynchronous=False)
    replay = ReadyActor.replay
    widths, buffers = [], []

    def record(actor, inputs):
        widths.append(len(inputs.dense))
        buffers.append(inputs.dense.untyped_storage().data_ptr())
        return replay(actor, inputs)

    monkeypatch.setattr(ReadyActor, "replay", record)
    actual, next_rng = _wide_run(model, asynchronous=True)
    assert widths == [195, 48, 49, 81, 17] * 4
    if device == "cuda":
        # Synchronous action readback completes the previous staging transfer.
        assert len(set(buffers)) == 1
    _exact(next_rng, rng, "rng")
    _compare_batches(reference, actual, wide=True)
