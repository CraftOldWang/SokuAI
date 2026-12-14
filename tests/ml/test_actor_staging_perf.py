"""FP32 采样、分桶和跨批次存储所有权的回归测试。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.networks import Policy, StateEncoder
from ml.networks.policy import DELAYS, MACROS
from ml.rollout.actor import ActorInput, ActorOutput, ReadyActor
from ml.rollout.staging import Staging, stage
from ml.rollout.transitions import BufferField, Observation

SIZES = (1, 4, 8, 12, 16, 24, 32, 33, 48, 64, 96, 128)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


def _fixture(device, critic="shared", *, production=False):
    torch.manual_seed(221)
    recipe = json.loads(Path("ml/train/recipes/youmu_ppo_route2_v2_p2.json").read_text())
    blocks = tuple(recipe["blockIds"]) if production else ("self", "actions")
    encoder = StateEncoder(
        blocks, recipe["hiddenDim"] if production else 64, recipe["recurrentSemantics"]
    )
    model = Policy(encoder, critic_mode=critic).eval().to(device)
    layout = encoder.layout
    n = 192
    inputs = ActorInput(
        torch.randn(n, layout.dense_dim + layout.capacity, device=device),
        torch.randint(0, 16, (n, layout.token_dim), device=device),
        torch.randn(n, encoder.hidden_dim, device=device),
        torch.arange(n, device=device) % 7 == 3,
        torch.empty(n, MACROS, device=device).exponential_(),
        torch.empty(n, DELAYS, device=device).exponential_(),
        torch.rand(n, MACROS, device=device) > 0.3,
        torch.randint(1, 1 << DELAYS, (n, MACROS), device=device),
    )
    return model, inputs


def _rows(inputs, start, end):
    return ActorInput(*(x[start:end] if x is not None else None for x in vars(inputs).values()))


def _eager(model, x):
    out = model.infer(
        x.dense,
        x.tokens,
        x.hidden,
        forced=x.forced,
        macro_mask=x.macro_mask,
        delay_mask=x.delay_mask,
        critic=model.critic_encoder is None,
        macro_noise=x.macro_noise,
    )
    delay = (out.delay_logits.softmax(-1) / x.delay_noise).argmax(-1)
    return ActorOutput(
        torch.stack((out.macro, delay), -1), out.log_prob(delay), out.value, out.hidden
    )


def _compare(actual, reference):
    assert actual.actions.dtype == torch.long
    assert torch.equal(actual.actions, reference.actions)
    for key in ("log_prob", "value", "state"):
        got, expected = getattr(actual, key), getattr(reference, key)
        assert got.dtype == expected.dtype == torch.float32
        assert got.shape == expected.shape
        if got.numel():
            assert (got - expected).abs().max().item() < 1e-6, key


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("critic", ["shared", "separate"])
def test_actor_parity_and_noise(device, critic):
    model, inputs = _fixture(device, critic, production=True)
    actor, narrow = ReadyActor(model, 128), ReadyActor(model, 32)
    rng = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    before = rng()
    noise = inputs.macro_noise.clone(), inputs.delay_noise.clone()
    expected_widths = set()
    for n in SIZES:
        rows = _rows(inputs, 0, n)
        expected = _eager(model, rows)
        parts = [narrow(_rows(rows, i, i + 32)) for i in range(0, n, 32)]
        old = ActorOutput(*(torch.cat([getattr(p, k) for p in parts]) for k in vars(expected)))
        actual = actor(rows)
        _compare(actual, expected)
        _compare(actual, old)
        _compare(old, expected)
        assert actor.read_actions(actual.actions) == expected.actions.tolist()
        if device == "cuda":
            expected_widths.add((n + 31) // 32 * 32)
            assert {k[0] for k in actor._buckets} == expected_widths
            assert set(narrow._buckets) == {(32, True, True)}
        else:
            assert not actor._buckets
    assert torch.equal(before, rng())
    assert torch.equal(noise[0], inputs.macro_noise)
    assert torch.equal(noise[1], inputs.delay_noise)


@pytest.mark.parametrize("device", DEVICES)
def test_packed_observations_are_byte_exact_and_owned(device):
    rows = [
        Observation(
            BufferField(np.array([i * 0.25, -0.0, -i / 3], dtype=np.float32)),
            BufferField(np.array([-i, 2**30 - i], dtype=np.int32)),
            (i % 2, 1),
            BufferField(np.array([1, i % 2, 0], dtype=np.uint8)),
            (1, 3, 0),
        )
        for i in range(128)
    ]
    pool = Staging(torch.device(device), 64)
    saved = []
    for count in (*SIZES, 1, 33):
        for masked in (True, False):
            batch = pool.stage(rows[:count], include_masks=masked)
            tensors = [x for x in vars(batch).values() if x is not None]
            assert len({x.untyped_storage().data_ptr() for x in tensors}) == 1
            assert all(t.is_contiguous() for t in tensors)
            assert batch.dense.untyped_storage().nbytes() == sum(t.nbytes for t in tensors)
            assert (batch.macro_mask is None) == (batch.delay_mask is None) == (not masked)
            saved.append((tensors, count))
    pool.close()
    expected = [
        torch.tensor([tuple(o.dense) + o.validity for o in rows], dtype=torch.float32),
        torch.tensor([tuple(o.tokens) for o in rows]),
        torch.tensor([tuple(o.macro_mask) for o in rows], dtype=torch.bool),
        torch.tensor([o.delay_mask for o in rows]),
    ]
    for tensors, count in saved:
        for got, ref in zip(tensors, expected):
            assert got.dtype == ref.dtype and got.shape == ref[:count].shape
            assert got.cpu().numpy().tobytes() == ref[:count].numpy().tobytes()


def test_empty_columns_and_validation():
    cpu = torch.device("cpu")
    row = Observation((1.0,))
    batch = stage([row], cpu)
    assert batch.tokens.shape == (1, 0)
    assert batch.macro_mask is batch.delay_mask is None
    with pytest.raises(ValueError, match="Missing"):
        stage([], cpu)
    with pytest.raises(ValueError, match="widths"):
        stage([row, replace(row, validity=(1,))], cpu)
    with pytest.raises(ValueError, match="masks"):
        stage([row, replace(row, delay_mask=(1,))], cpu)


@pytest.mark.parametrize("device", DEVICES)
def test_outputs_survive_replays_and_mask_changes(device):
    model, x = _fixture(device)
    actor = ReadyActor(model, 32)
    output = actor(_rows(x, 0, 12))
    views = [t[1:].detach() for t in vars(output).values()]
    snapshots = [t.clone() for t in views]
    del output
    for i, (macro, delay) in enumerate(
        ((True, True), (True, False), (False, False), (False, True), (True, True))
    ):
        rows = _rows(x, i + 12, i + 28)
        if not macro:
            rows.macro_mask = None
        if not delay:
            rows.delay_mask = None
        with torch.no_grad():
            model.value_head.bias.add_(0.25)
        _compare(actor(rows), _eager(model, rows))
    for view, saved in zip(views, snapshots, strict=True):
        assert torch.equal(view, saved)


@CUDA
def test_replay_reuses_graph_and_pinned_memory(monkeypatch):
    model, inputs = _fixture("cuda")
    rows = _rows(inputs, 0, 33)
    actor = ReadyActor(model, 32)
    expected = _eager(model, rows)
    with torch.autocast("cuda"):
        first = actor.replay(rows)
    _compare(first, expected)
    assert actor.read_actions(first.actions) == expected.actions.tolist()
    host = actor._readback
    assert host.is_pinned()
    pool = Staging(torch.device("cuda"), 32)
    obs = [Observation((1.0,), (3,), (), (1,), (7,))]
    staged = pool.borrow(obs)
    torch.cuda.current_stream().synchronize()
    slot = next(iter(pool._slots.values()))[0]
    assert slot.buffer.is_pinned()

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected allocation or capture during replay")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", unexpected)
        patch.setattr(torch.Tensor, "clone", unexpected)
        patch.setattr(torch, "empty", unexpected)
        patch.setattr(torch, "empty_like", unexpected)
        patch.setattr(actor, "_capture", unexpected)
        second = actor.replay(rows)
        assert actor.read_actions(second.actions) == expected.actions.tolist()
        assert pool.borrow(obs) is staged
        _compare(actor(rows), expected)
    assert actor._readback is host
    for key, first_tensor in vars(first).items():
        assert first_tensor.data_ptr() == getattr(second, key).data_ptr()
    pool.close()


@pytest.mark.parametrize("device", DEVICES)
def test_borrowed_observations_only_reuse_scratch(device):
    pool = Staging(torch.device(device), 32)
    row = Observation((3.5, 4.25), (1,), (1,), (1,), (3,))
    saved = pool.stage([row])
    for n in (1, 12, 32, 1):
        batch = pool.borrow([replace(row, dense=(float(n), -0.0))] * n)
        assert batch.dense.tolist() == [[float(n), -0.0, 1.0]] * n
        assert batch.tokens.tolist() == [[1]] * n
    pool.close()
    assert saved.dense.tolist() == [[3.5, 4.25, 1.0]]


@CUDA
def test_borrowed_stage_orders_reads_across_streams():
    pool = Staging(torch.device("cuda"), 16)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    snapshots = []
    for i in range(16):
        with torch.cuda.stream(streams[i % 2]):
            batch = pool.borrow([Observation((float(i),))] * 16)
            snapshots.append(batch.dense + 1)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    pool.close()
    for i, snapshot in enumerate(snapshots):
        assert snapshot.tolist() == [[float(i + 1)]] * 16


@CUDA
def test_alternating_cuda_streams():
    model, inputs = _fixture("cuda")
    actor = ReadyActor(model, 32)
    actor(_rows(inputs, 0, 32))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    saved = []
    for i in range(12):
        with torch.cuda.stream(streams[i % 2]):
            rows = _rows(inputs, i * 8, i * 8 + 32)
            saved.append((rows, actor(rows)))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for rows, output in saved:
        _compare(output, _eager(model, rows))


@CUDA
@pytest.mark.parametrize("critic", ["shared", "separate"])
def test_large_group_writes_directly_to_owned_rows(critic):
    model, inputs = _fixture("cuda", critic)
    actor = ReadyActor(model, 192)
    result = actor(inputs)
    assert set(actor._buckets) == {(128, True, True), (64, True, True)}
    for start, end in ((0, 128), (128, 192)):
        expected = _eager(model, _rows(inputs, start, end))
        for name, tensor in vars(result).items():
            assert torch.equal(tensor[start:end], getattr(expected, name))
    assert len({t.untyped_storage().data_ptr() for t in vars(result).values()}) == 1


@CUDA
def test_noncontiguous_inputs_and_dtype_conversion():
    model, inputs = _fixture("cuda")
    actor = ReadyActor(model, 32)
    rows = _rows(inputs, 0, 32)
    actor(rows)
    rows.dense = inputs.dense[:64:2]
    rows.hidden = rows.hidden.T.contiguous().T
    _compare(actor(rows), _eager(model, rows))
    expected = _eager(model, rows)
    rows.tokens = rows.tokens.int()
    rows.macro_mask = rows.macro_mask.byte()
    _compare(actor(rows), expected)
    with pytest.raises(TypeError, match="FP32"):
        actor(replace(rows, hidden=rows.hidden.double()))
