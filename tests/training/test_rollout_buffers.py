from dataclasses import fields, replace
from pathlib import Path
from struct import pack, pack_into
from threading import Event, current_thread

import pytest
import torch
from training_fixtures import LAYOUT as FIXTURE_LAYOUT
from training_fixtures import OBS, Stub

from ml.networks import Policy, StateEncoder, create_layout
from ml.rollout import RolloutCollector, Shard
from ml.rollout.staging import Staging
from ml.rollout.transitions import BufferField, Observation
from ml.rollout.transport import MACROS, SUMMARY, Decoder, decode_result
from ml.train.recipes import load_recipe

LAYOUT = create_layout(load_recipe(Path("ml/train/recipes/youmu_ppo_track2_u200.json")).blockIds)


def _packet():
    """构造包含实体交错、截断末帧和非平凡掩码的完整回包。"""
    raw = bytearray()
    dense = []
    tokens = []
    validity = []
    for d, t, n in LAYOUT.entries:
        for _ in range(n or 1):
            for i in range(d):
                value = (i % 11) / -16
                raw.extend(pack("<f", value))
                dense.append(value)
            for i in range(t):
                value = 2345 - i * 8111
                raw.extend(pack("<i", value))
                tokens.append(value)
            if n:
                value = len(validity) % 2
                raw.append(value)
                validity.append(value)
    assert [len(dense), len(tokens), len(validity)] == [453, 32, 16]
    masks = tuple(i % 2 for i in range(MACROS))
    delays = tuple(1 + (i * 7) % 63 for i in range(MACROS))
    expected = Observation(tuple(dense), tuple(tokens), tuple(validity), masks, delays, True, True)
    payload = (
        pack("<I", 1)
        + SUMMARY.pack(2.5, 1, 0, 0, 1, 2, 3, 4, 5, 6, 4, 7, 8)
        + pack("<I", 17)
        + raw
        + bytes((*masks, *delays, 1, 1))
        + pack("<fIfBBB", -0.375, 4, 0.75, 0, 1, 1)
        + raw
        + b"\x01\x05"
    )
    return payload, expected, raw


def _bytes(tensor):
    return tensor.detach().cpu().numpy().tobytes()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_staging_packet_is_byte_exact_and_owns_results(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    packet, expected, _ = _packet()
    rows, telemetry = decode_result(packet, LAYOUT, [17])
    (row,) = rows
    assert isinstance(row.observation.dense, BufferField)
    assert not row.observation.dense.values.flags.writeable
    assert row.observation == expected
    assert row.final_obs == replace(expected, forced=False, macro_mask=(), delay_mask=())
    assert (row.reward, row.discount, row.duration_frames) == (-0.375, 0.75, 4)
    assert row.truncated and row.outcome == "timeout" and telemetry.fighting_frames == 4
    staging = Staging(torch.device(device), 8)
    actual = staging.stage([row.observation, row.observation])
    # Queue another copy before reading actual so a reused slot does not clobber it.
    staging.stage([replace(expected, dense=(1.0,) * len(expected.dense))])
    reference = {
        "dense": torch.tensor([expected.dense + expected.validity] * 2),
        "tokens": torch.tensor([expected.tokens] * 2),
        "macro_mask": torch.tensor([expected.macro_mask] * 2, dtype=torch.bool),
        "delay_mask": torch.tensor([expected.delay_mask] * 2),
    }
    for name, expected_tensor in reference.items():
        assert _bytes(getattr(actual, name)) == _bytes(expected_tensor)
    assert row.final_obs is not None
    final = staging.stage([row.final_obs], include_masks=False)
    assert final.macro_mask is final.delay_mask is None
    assert _bytes(final.dense) == _bytes(reference["dense"][:1])
    assert _bytes(final.tokens) == _bytes(reference["tokens"][:1])
    staging.close()


def test_typed_decoder_still_rejects_invalid_packets():
    packet, _, raw = _packet()
    start = 4 + SUMMARY.size + 4
    masks = start + len(raw)
    invalid = []
    for offset, replacement, reason in (
        (0, b"\x00", "Unexpected worker record count"),
        (start - 4, b"\x00", "Unexpected worker route"),
        (start, pack("<f", float("nan")), "Nonfinite observation"),
        (masks, b"\x02", "Invalid action mask"),
        (masks, bytes(MACROS), "Invalid action mask"),
        (masks + MACROS, b"\x40", "Invalid action mask"),
        (masks + MACROS + 1, b"\x00", "Invalid action mask"),
        (masks + 2 * MACROS + 1, b"\x02", "Invalid boolean"),
        (len(packet) - 2, b"\x02", "Invalid boolean"),
        (len(packet) - 1, b"\x02", "Invalid terminal outcome"),
    ):
        invalid.append(
            (packet[:offset] + replacement + packet[offset + len(replacement) :], reason)
        )
    broken = bytearray(packet)
    # First entity's validity is directly after its numeric features and tokens.
    offset = start
    for d, t, n in LAYOUT.entries:
        offset += 4 * (d + t)
        if n:
            break
    pack_into("<B", broken, offset, 2)
    invalid += [
        (bytes(broken), "Invalid boolean"),
        (packet + b"\x00", "Trailing bytes"),
        (packet[:-1], "Short worker packet"),
    ]
    for data, reason in invalid:
        with pytest.raises(ValueError, match=reason):
            decode_result(data, LAYOUT, [17])
    # Resets have the same decision layout and must leave no bytes unconsumed.
    reset = Decoder(pack("<I", 1) + packet[start - 4 : masks + 2 * MACROS + 2], LAYOUT, [17])
    assert reset.decision(17).round_start
    reset.finish()


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_reader_pool_reused_and_closed_without_overwriting_earlier_rollouts(order):
    workers = set()

    class Tracked(Stub):
        def receive(self):
            workers.add(current_thread())
            return super().receive()

    model = Policy(StateEncoder(FIXTURE_LAYOUT.block_ids, 8))
    with RolloutCollector(
        model,
        [Shard(Tracked(i), {0: OBS}) for i in range(2)],
        0.997,
        asynchronous=True,
        lane_order=order,
    ) as collector:
        first = collector.collect(3)
        readers = collector._readers
        noise = collector._noise
        reusable = collector._physical.data.copy()
        assert ("dense" in reusable) == (order == (1, 0))
        saved = {
            f.name: _bytes(value)
            for f in fields(first)
            if isinstance(value := getattr(first, f.name), torch.Tensor)
        }
        collector.collect(3)
        assert readers is collector._readers
        assert noise is collector._noise
        assert all(collector._physical.data[k] is v for k, v in reusable.items())
        for key, value in saved.items():
            assert _bytes(getattr(first, key)) == value
    assert workers and not any(t.is_alive() for t in workers)
    with pytest.raises(RuntimeError, match="closed"):
        collector.collect(1)


def test_reader_error_cancels_pool_even_when_another_read_is_waiting():
    blocked = Event()
    unblock = Event()
    finished = Event()

    class Failing(Stub):
        def receive(self):
            if self.branch == 0:
                assert blocked.wait(3)
                raise ValueError("broken reply")
            blocked.set()
            try:
                assert unblock.wait(3)
                return super().receive()
            finally:
                finished.set()

    model = Policy(StateEncoder(FIXTURE_LAYOUT.block_ids, 8))
    with RolloutCollector(
        model, [Shard(Failing(i), {0: OBS}) for i in range(2)], 0.997, asynchronous=True
    ) as collector:
        try:
            with pytest.raises(ValueError, match="broken reply"):
                collector.collect(1)
            assert collector._readers is None
        finally:
            unblock.set()
        assert finished.wait(3)
