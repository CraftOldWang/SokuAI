import json
from collections import Counter
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from training_fixtures import LAYOUT, write_demo_dataset

from ml.datasets.demo_windows import POOLS, DemoBatch, DemoSampler


def test_demo_chunks_keep_leading_context_and_pad_tail(tmp_path: Path) -> None:
    write_demo_dataset(tmp_path, supervise=[0, 0, *([1] * 7)])
    sampler = DemoSampler(
        tmp_path,
        block_ids=LAYOUT.block_ids,
        batch_size=64,
        chunk_length=4,
        device=torch.device("cpu"),
    )
    batch = sampler.sample()
    assert batch.dense.shape == (64, 4, LAYOUT.dense_dim + LAYOUT.capacity)
    assert batch.tokens.shape == (64, 4, LAYOUT.token_dim)
    assert {
        (tuple(dense), tuple(supervised))
        for dense, supervised in zip(batch.dense[..., 0].tolist(), batch.supervise_mask.tolist())
    } == {
        ((1, 2, 3, 4), (False, False, True, True)),
        ((5, 6, 7, 8), (True, True, True, True)),
        ((9, 0, 0, 0), (True, False, False, False)),
    }
    padded = batch.dense[..., 0] == 0
    assert not batch.macro_mask[padded].any()
    assert not batch.delay_mask[padded].any()
    assert not batch.is_cancel_context[padded].any()
    assert not batch.tokens[padded].any()


def test_demo_short_chunks_retain_as_much_context_as_fits(tmp_path: Path) -> None:
    write_demo_dataset(tmp_path, supervise=[0, 0, 0, 1])
    sampler = DemoSampler(
        tmp_path,
        block_ids=LAYOUT.block_ids,
        batch_size=1,
        chunk_length=2,
        device=torch.device("cpu"),
    )
    batch = sampler.sample()
    assert batch.dense[..., 0].tolist() == [[3, 4]]
    assert batch.supervise_mask.tolist() == [[False, True]]


def test_demo_pool_weights_and_resume(tmp_path: Path) -> None:
    windows = [(row, 1, (pool,)) for row, pool in enumerate(POOLS)]
    windows.extend((row, 1, ("high_damage",)) for row in range(5, 55))
    write_demo_dataset(tmp_path, windows=windows, supervise=[1] * len(windows))
    options = {
        "block_ids": LAYOUT.block_ids,
        "batch_size": 1000,
        "chunk_length": 1,
        "device": torch.device("cpu"),
    }
    sampler = DemoSampler(tmp_path, **options)
    rng_before = torch.random.get_rng_state()
    pool_by_row = {row + 1: pools[0] for row, _, pools in windows}
    counts = Counter(pool_by_row[int(row)] for row in sampler.sample().dense[:, 0, 0])
    assert set(counts) == set(POOLS)
    assert all(150 <= count <= 250 for count in counts.values())
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    path = tmp_path / "rng.pt"
    torch.save(sampler.state_dict(), path)
    expected = sampler.sample()
    resumed = DemoSampler(tmp_path, **options, seed=100)
    resumed.load_state_dict(torch.load(path, weights_only=True))
    actual = resumed.sample()
    for field in fields(DemoBatch):
        assert torch.equal(getattr(expected, field.name), getattr(actual, field.name))

    weights = {pool: float(pool == "ch_conversion") for pool in POOLS}
    restricted = DemoSampler(tmp_path, **options, pool_weights=weights)
    assert (restricted.sample().dense[:, 0, 0] == 4).all()
    with pytest.raises(ValueError, match="does not match"):
        restricted.load_state_dict(sampler.state_dict())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("layoutFingerprint", ""),
        ("actionFingerprint", ""),
        ("denseDim", -1),
        ("tokenDim", -1),
        ("validityDim", -1),
        ("macroCount", -1),
        ("delayCount", -1),
    ],
)
def test_demo_rejects_contract_mismatch(tmp_path: Path, key: str, value: object) -> None:
    write_demo_dataset(tmp_path)
    path = tmp_path / "meta.json"
    meta = json.loads(path.read_text(encoding="utf8"))
    meta[key] = value
    path.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError, match=key):
        DemoSampler(
            tmp_path,
            block_ids=LAYOUT.block_ids,
            batch_size=1,
            chunk_length=4,
            device=torch.device("cpu"),
        )


def test_demo_handles_empty_token_or_dense_columns(tmp_path: Path) -> None:
    for block in (("actions",), ("self",)):
        path = write_demo_dataset(tmp_path / block[0], block_ids=block)
        sampler = DemoSampler(
            path, block_ids=block, batch_size=1, chunk_length=8, device=torch.device("cpu")
        )
        batch = sampler.sample()
        empty = batch.dense if block == ("actions",) else batch.tokens
        assert empty.shape == (1, 8, 0)


def test_demo_rejects_truncated_column_and_illegal_label(tmp_path: Path) -> None:
    options = {
        "block_ids": LAYOUT.block_ids,
        "batch_size": 1,
        "chunk_length": 4,
        "device": torch.device("cpu"),
    }
    write_demo_dataset(tmp_path)
    (tmp_path / "tokens.i32").write_bytes(b"")
    with pytest.raises(ValueError, match="tokens.i32"):
        DemoSampler(tmp_path, **options)

    write_demo_dataset(tmp_path)
    (tmp_path / "delay.u8").write_bytes(bytes([1, 2, 1, 1]))
    with pytest.raises(ValueError, match="Illegal supervised demo target"):
        DemoSampler(tmp_path, **options)
