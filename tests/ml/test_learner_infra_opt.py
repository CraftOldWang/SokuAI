"""Compare learner fast paths to padded FP32 and batch-first CPU sampling."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import PackedSequence

from contracts import load_action_contract
from ml.datasets.demo_windows import DemoBatch, DemoSampler, attack_targets
from ml.networks import Policy, StateEncoder
from ml.networks.encoder import _gru_precision, sequence_segments
from ml.networks.policy import DELAYS, MACROS
from ml.train import cli, throttle
from ml.train.objective import _segments, demo_objective
from ml.train.recipes.schema import DemoMacroClassWeights
from tests.helpers.training_fixtures import write_demo_dataset

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
BLOCKS = ("self", "actions")
NAMES = load_action_contract().macroNames
WAIT, CYCLE, ATTACK = (NAMES.index(name) for name in ("WAIT", "CYCLE_HAND", "A"))


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    # Repeated lengths, incomplete tails, interior holes, and a final attack.
    write_demo_dataset(
        tmp_path,
        block_ids=BLOCKS,
        supervise=[0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        windows=[(0, 10, ("high_damage",)), (10, 3, ("forced_kd",))],
    )
    macro = torch.tensor(
        [WAIT, WAIT, ATTACK, 1, WAIT, WAIT, 1, ATTACK, WAIT, ATTACK, 1, WAIT, ATTACK]
    )
    mask = torch.ones(len(macro), MACROS, dtype=torch.uint8)
    mask[1] = 0
    mask[1, [WAIT, CYCLE]] = 1
    mask[2] = 0
    mask[2, ATTACK] = 1
    bits = 3 * mask
    bits[3, 1] = 2
    (tmp_path / "macro.u8").write_bytes(bytes(macro.tolist()))
    (tmp_path / "macro_masks.u8").write_bytes(bytes(mask.flatten().tolist()))
    (tmp_path / "delay_masks.u16").write_bytes(bits.numpy().astype("<u2").tobytes())
    (tmp_path / "is_cancel.u8").write_bytes(bytes([1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]))
    return tmp_path


def _sampler(path: Path, device: str) -> DemoSampler:
    return DemoSampler(
        path,
        block_ids=BLOCKS,
        batch_size=32,
        chunk_length=4,
        burn_in_steps=3,
        device=torch.device(device),
    )


def _stock_sample(sampler: DemoSampler) -> DemoBatch:
    rng = sampler._rng
    pools = rng.choices(sampler._pools, sampler._pool_weights, k=sampler.batch_size)
    chunks = [rng.choice(sampler._chunks[p]) for p in pools]
    length = sampler.chunk_length + max(c.start - c.context for c in chunks)
    context, starts, ends, finishers = torch.tensor(chunks).T
    index = context[:, None] + torch.arange(length)
    pad = index >= ends[:, None]
    index[pad] = 0
    data = sampler._columns
    supervise = (index >= starts[:, None]) & ~pad & data.supervise_mask[index].bool()

    def gather(column: Tensor) -> Tensor:
        result = column[index]
        result[pad] = 0
        return result

    return DemoBatch(
        gather(data.dense),
        gather(data.tokens).long(),
        gather(data.macro).long(),
        gather(data.delay).long(),
        gather(data.macro_mask),
        gather(data.delay_mask),
        gather(data.is_cancel_context).bool(),
        supervise,
        supervise & (index == finishers[:, None]),
    )


def _stock_masks(batch: DemoBatch) -> tuple[Tensor, Tensor]:
    macro = batch.macro.flatten()
    supervised = batch.supervise_mask.flatten()
    choices = batch.macro_mask.flatten(0, 1).bool().sum(1)
    bits = batch.delay_mask.flatten(0, 1).gather(1, macro[:, None])
    legal = (bits & (1 << torch.arange(DELAYS, device=macro.device))) != 0
    return supervised & (choices > 1), supervised & batch.is_cancel_context.flatten() & (
        legal.sum(1) > 1
    )


@pytest.mark.parametrize(
    "device,cache",
    [
        ("cpu", False),
        pytest.param("cuda", True, marks=CUDA),
        pytest.param("cuda", False, marks=CUDA),
    ],
)
def test_sample_bytes_and_ce_order(
    dataset: Path, device: str, cache: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TH123_DEMO_CACHE_MIB", "512" if cache else "0")
    cpu, sampler = _sampler(dataset, "cpu"), _sampler(dataset, device)
    assert sampler._columns.dense.is_cuda == cache
    for _ in range(5):
        expected, actual = _stock_sample(cpu), sampler.sample()
        for field in fields(DemoBatch):
            a, b = getattr(expected, field.name), getattr(actual, field.name)
            assert a.shape == b.shape and a.dtype == b.dtype and b.device.type == device
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.cpu().contiguous().view(torch.uint8)
            )
        for mask, rows in zip(
            _stock_masks(expected), (actual.macro_rows, actual.delay_rows), strict=True
        ):
            assert torch.equal(mask.nonzero().flatten(), actual.supervised_rows[rows].cpu())
        assert torch.equal(actual.packed_rows[actual.supervised_positions], actual.supervised_rows)
    assert sampler.state_dict() == cpu.state_dict()


@CUDA
def test_low_vram_falls_back(dataset: Path) -> None:
    with patch("torch.cuda.mem_get_info", return_value=(1, 1024)):
        sampler = _sampler(dataset, "cuda")
    assert not sampler._columns.dense.is_cuda
    assert sampler.sample().dense.is_cuda


@CUDA
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature")
def test_no_blocking_demo_or_reset_operations(dataset: Path) -> None:
    sampler = _sampler(dataset, "cuda")
    model = Policy(StateEncoder(BLOCKS, 256)).cuda()
    reset_cpu = torch.zeros(128, 8, dtype=torch.bool)
    reset_cpu[32, 3] = True
    reset = reset_cpu.cuda()
    forced = torch.zeros_like(reset)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        _segments(reset, forced, reset_cpu)
        losses = demo_objective(model, sampler.sample(), 0.5, DemoMacroClassWeights())
        torch.autograd.backward(losses["demo_loss"])
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _dense_loss(model: Policy, batch: DemoBatch, weighted: bool) -> Tensor:
    reset = torch.zeros_like(batch.supervise_mask.T)
    features, state = model.encoder.sequence(
        batch.dense.transpose(0, 1),
        batch.tokens.transpose(0, 1),
        model.encoder.initial(len(batch.dense)),
        reset,
    )
    macro = batch.macro.flatten()
    mask = batch.macro_mask.flatten(0, 1).bool()
    out = model.heads(
        features.transpose(0, 1).flatten(0, 1), state, macro, mask, batch.delay_mask.flatten(0, 1)
    )
    m, d = _stock_masks(batch)
    logits, labels = out.macro_logits[m], macro[m]
    if weighted:
        attack = attack_targets(labels)
        assert batch.finisher_mask is not None
        weights = torch.ones_like(labels, dtype=torch.float32)
        weights[labels == WAIT] = 0.25
        weights[(labels == WAIT) & mask[m, CYCLE] & (mask[m].sum(1) == 2)] = 0.05
        weights[attack] = 2.0
        weights[attack & batch.finisher_mask.flatten()[m]] = 3.0
        macro_ce = (weights * cross_entropy(logits, labels, reduction="none")).sum() / weights.sum()
    else:
        macro_ce = cross_entropy(logits, labels, reduction="sum") / m.sum()
    return (
        macro_ce
        + 0.5
        * cross_entropy(out.delay_logits[d], batch.delay.flatten()[d], reduction="sum")
        / d.sum()
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("width,ieee_backward", [(32, True), (256, True), (256, False)])
def test_packed_demo_loss_and_gradients(
    dataset: Path, device: str, weighted: bool, width: int, ieee_backward: bool
) -> None:
    torch.manual_seed(411)
    batch = _sampler(dataset, device).sample()
    batch.dense.requires_grad_()
    baseline = Policy(StateEncoder(BLOCKS, width)).to(device)
    model = deepcopy(baseline)
    model.encoder.gru.flatten_parameters()
    expected = _dense_loss(baseline, batch, weighted)
    # Compare both GRU widths in strict IEEE FP32 (cuDNN defaults to TF32 during
    # backward), and exercise the production width with the stock backend settings.
    with _gru_precision(ieee_backward and expected.is_cuda):
        torch.autograd.backward(expected)
    assert batch.dense.grad is not None
    dense_grad = batch.dense.grad
    batch.dense.grad = None
    counts: list[int] = []

    def record(module: torch.nn.Module, inputs: tuple[Tensor | PackedSequence, ...]) -> None:
        x = inputs[0]
        counts.append(len(x.data) if isinstance(x, PackedSequence) else len(x))

    for module in (model.encoder.enc, model.encoder.gru, model.macro_head, model.delay_head):
        module.register_forward_pre_hook(record)
    actual = demo_objective(model, batch, 0.5, DemoMacroClassWeights() if weighted else None)[
        "demo_loss"
    ]
    with _gru_precision(ieee_backward and actual.is_cuda):
        torch.autograd.backward(actual)
    valid = batch.dense[..., 0] != 0
    supervised = batch.supervise_mask
    assert counts == [int(valid.sum())] * 2 + [int(supervised.sum())] * 2
    assert 0 < supervised.sum() < valid.sum() < valid.numel()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    assert batch.dense.grad is not None
    for subset in (valid & ~supervised, supervised):
        assert dense_grad[subset].abs().sum() > 0
        torch.testing.assert_close(batch.dense.grad[subset], dense_grad[subset], rtol=0, atol=1e-5)
    assert batch.dense.grad[~valid].count_nonzero() == 0
    for p, q in zip(model.actor_parameters(), baseline.actor_parameters(), strict=True):
        assert p.grad is not None and q.grad is not None
        # Only the production CUDA backward path uses TF32 accumulation.
        rtol = 1e-4 if device == "cuda" and not ieee_backward else 0
        torch.testing.assert_close(p.grad, q.grad, rtol=rtol, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("skip_forced", [True, False])
def test_cpu_cuts_match_device_segments(device: str, skip_forced: bool) -> None:
    resets = torch.zeros(12, 7, dtype=torch.bool)
    resets[[0, 3, 4, 6, 11], [0, 4, 5, 1, 0]] = True
    order = torch.tensor([4, 0, 5, 2, 6, 3, 1])
    shuffled = resets.index_select(1, order)
    for start in range(0, 7, 3):
        index = order[start : start + 3]
        reset = resets.to(device).index_select(1, index.to(device))
        forced = torch.rand(reset.shape, device=device) < 0.4 if skip_forced else None
        expected = sequence_segments(reset, forced)
        actual = _segments(reset, forced, shuffled[:, start : start + 3])
        for left, right in zip(expected, actual, strict=True):
            assert (left.start, left.end) == (right.start, right.end)
            for key in ("reset", "dest", "position"):
                torch.testing.assert_close(getattr(left, key), getattr(right, key), rtol=0, atol=0)


@pytest.mark.parametrize(
    "device,workers,current,expected",
    [
        ("cpu", 16, 16, None),
        ("cuda", 3, 16, None),
        ("cuda", 4, 16, 2),
        ("cuda", 12, 1, 1),
    ],
)
def test_thread_defaults(device: str, workers: int, current: int, expected: int | None) -> None:
    with (
        patch("torch.get_num_threads", return_value=current),
        patch("torch.set_num_threads") as intra,
        patch("torch.set_num_interop_threads") as inter,
    ):
        throttle.apply_threads(torch.device(device), workers)
        if expected is None:
            intra.assert_not_called()
        else:
            intra.assert_called_once_with(expected)
        inter.assert_not_called()


@pytest.mark.parametrize("interop", [False, True])
def test_cli_thread_override(tmp_path: Path, interop: bool) -> None:
    args = [
        "--recipe",
        "ml/train/recipes/youmu_ppo_route2_v2_p2.json",
        "--out",
        str(tmp_path),
        "--torch-threads",
        "7",
    ]
    if interop:
        args.extend(["--torch-interop-threads", "3"])
    with (
        patch.object(cli, "TrainingRun"),
        patch.object(cli, "train_online") as train,
        patch.object(cli, "resolve_device", return_value=torch.device("cuda")),
        patch("torch.get_num_interop_threads", return_value=16),
        patch("torch.set_num_threads") as intra,
        patch("torch.set_num_interop_threads") as inter,
    ):
        cli.main(args)
        intra.assert_called_once_with(7)
        assert train.call_args.kwargs["threads_configured"]
        if interop:
            inter.assert_called_once_with(3)
        else:
            inter.assert_not_called()


def test_quiet_limits_keep_lower_thread_cap() -> None:
    with (
        patch.object(throttle, "os") as system,
        patch("torch.get_num_threads", return_value=1),
        patch("torch.set_num_threads") as intra,
        patch("torch.set_num_interop_threads") as inter,
        patch("torch.cuda.set_per_process_memory_fraction") as fraction,
    ):
        system.name = "posix"
        throttle.quiet_limits(torch.device("cuda"))
        intra.assert_called_once_with(1)
        inter.assert_called_once_with(1)
        fraction.assert_called_once_with(0.65)
