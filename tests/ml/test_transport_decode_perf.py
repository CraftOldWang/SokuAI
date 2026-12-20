"""Compare binary step decoding with the original lane-by-lane reader."""

import math
from functools import partial
from io import BytesIO
from statistics import median
from struct import pack
from timeit import timeit

import numpy as np
import pytest
import torch

from ml.networks import Layout, create_layout
from ml.networks.policy import DELAYS, MACROS
from ml.rollout.staging import Staging
from ml.rollout.transitions import BufferField, Transition
from ml.rollout.transport import (
    HEADER,
    PROTOCOL,
    RESULT,
    SUMMARY,
    BinaryTransport,
    Decoder,
    PacketRow,
    Telemetry,
    decode_ready,
    decode_result,
)

ROUTE2 = create_layout(
    (
        "self",
        "environment",
        "actions",
        "cards",
        "projectiles",
        "myon",
        "macro-context",
        "combat-state",
        "move-timing",
        "projectile-threats",
        "hit-and-facing",
    )
)
IDS = tuple(0xFFFFFFFF - 37 * i for i in range(16))


def _stock(payload, layout, ids):
    reader = Decoder(payload, layout, ids)
    stats = Telemetry(*SUMMARY.unpack(reader.take(SUMMARY.size)))
    if (
        stats.wins + stats.losses > stats.episodes_completed
        or stats.episodes_completed > len(ids)
        or not all(
            math.isfinite(x) and x >= 0
            for x in (
                stats.sim_ms,
                stats.mean_damage_dealt,
                stats.mean_damage_taken,
                stats.damage_dealt,
                stats.damage_taken,
                stats.advance_ms,
                stats.p1_plan_ms,
                stats.opp_plan_ms,
                stats.opp_infer_ms,
            )
        )
    ):
        raise ValueError("Invalid worker telemetry")
    rows = []
    for env_id in ids:
        obs = reader.decision(env_id)
        reward, dt, discount = RESULT.unpack(reader.take(RESULT.size))
        terminated, truncated = reader.boolean(), reader.boolean()
        final = reader.observation(final=True) if reader.boolean() else None
        row = Transition(
            env_id,
            obs,
            reward,
            dt,
            discount,
            terminated,
            truncated,
            final,
            reader.outcome() if (terminated or truncated) and final is not None else None,
        )
        row.validate()
        rows.append(row)
    reader.finish()
    if stats.fighting_frames > sum(row.duration_frames for row in rows):
        raise ValueError("Invalid fighting frame count")
    return rows, stats


def _observation(layout, seed):
    rng = np.random.default_rng(seed)
    data = bytearray()
    for d, t, n in layout.entries:
        for slot in range(n or 1):
            data.extend(rng.standard_normal(d, dtype=np.float32).astype("<f4").tobytes())
            data.extend(rng.integers(0, 1000, t, dtype="<i4").tobytes())
            if n:
                data.append((slot + seed) % 2)
    return data


def _decision(layout, i, env_id):
    masks = bytes(int((j + i) % 3 != 0) for j in range(MACROS))
    delays = pack(
        f"<{MACROS}H", *(1 << ((j + i) % DELAYS) if masks[j] else 0 for j in range(MACROS))
    )
    flags = bytes((i % 2, i // 2 % 2))
    return pack("<I", env_id) + _observation(layout, i) + masks + delays + flags


def _packet(layout, ids, *, mixed=False, code=1):
    completed = 2 if mixed else 0
    data = bytearray(pack("<I", len(ids)))
    data.extend(
        SUMMARY.pack(
            4.75,
            completed,
            int(mixed and code == 1),
            int(mixed and code == 2),
            12,
            13,
            3,
            1,
            2,
            0.5,
            len(ids),
            24,
            26,
        )
    )
    for i, env_id in enumerate(ids):
        terminated, truncated = mixed and i == 0, mixed and i == 2
        data.extend(_decision(layout, i, env_id))
        data.extend(RESULT.pack(-0.125 * i, i + 1, 0 if terminated else 0.997))
        data.extend((terminated, truncated, terminated or truncated))
        if terminated or truncated:
            data.extend(_observation(layout, i + 100))
            data.append(truncated)
            data.append(code if terminated else 5)
    return bytes(data)


def _check_obs(actual, expected):
    assert actual == expected
    assert type(actual.forced) is type(actual.round_start) is bool
    for name in ("dense", "tokens", "validity", "macro_mask", "delay_mask"):
        got, ref = getattr(actual, name), getattr(expected, name)
        assert type(got) is type(ref)
        if isinstance(got, BufferField):
            assert got.values.shape == ref.values.shape
            assert got.values.dtype == ref.values.dtype
            assert got.values.flags.c_contiguous and not got.values.flags.writeable
            assert got.values.tobytes() == ref.values.tobytes()


@pytest.mark.parametrize("count", [0, 1, 4, 8, 12, 16])
@pytest.mark.parametrize("layout", [ROUTE2, create_layout(("self",)), create_layout(("actions",))])
def test_nonterminal(count, layout):
    ids = IDS[:count]
    packet = _packet(layout, ids)
    rows, stats = decode_result(packet, layout, ids)
    expected, telemetry = _stock(packet, layout, ids)
    assert type(rows) is list and rows == expected and stats == telemetry
    for row, ref in zip(rows, expected, strict=True):
        assert tuple(map(type, vars(row).values())) == tuple(map(type, vars(ref).values()))
        assert RESULT.pack(row.reward, row.duration_frames, row.discount) == RESULT.pack(
            ref.reward, ref.duration_frames, ref.discount
        )
        _check_obs(row.observation, ref.observation)


@pytest.mark.parametrize(("code", "result"), enumerate(("win", "loss", "draw", "double-ko"), 1))
def test_mixed_terminal_and_truncated(code: int, result: str) -> None:
    ids = IDS[:4]
    payload = _packet(ROUTE2, ids, mixed=True, code=code)
    rows, stats = decode_result(payload, ROUTE2, ids)
    expected, telemetry = _stock(payload, ROUTE2, ids)
    assert (rows, stats) == (expected, telemetry)
    assert [r.outcome for r in rows] == [result, None, "timeout", None]
    assert rows[2].truncated
    broken = bytearray(payload)
    broken[12:16] = pack("<I", int(code != 1))
    with pytest.raises(ValueError, match="Inconsistent worker outcomes"):
        decode_result(bytes(broken), ROUTE2, ids)
    for row, ref in zip(rows, expected, strict=True):
        _check_obs(row.observation, ref.observation)
        if ref.final_obs is not None:
            _check_obs(row.final_obs, ref.final_obs)


def test_optional_final_without_terminal_flags():
    ids = IDS[:1]
    packet = _packet(ROUTE2, ids)[:-1] + b"\x01" + _observation(ROUTE2, 9) + b"\x01"
    assert decode_result(packet, ROUTE2, ids) == _stock(packet, ROUTE2, ids)


def test_reset_and_buffer_lifetime():
    ids = (100, 5, 99, 0)
    reset = pack("<I", len(ids)) + b"".join(
        _decision(ROUTE2, i, env_id) for i, env_id in enumerate(ids)
    )
    reader = Decoder(reset, ROUTE2, ids)
    payload = _packet(ROUTE2, ids)
    packet_bytes = np.frombuffer(payload, dtype=np.uint8)
    rows, _ = decode_result(payload, ROUTE2, ids)
    other, _ = decode_result(_packet(ROUTE2, ids), ROUTE2, ids)
    for i, row in enumerate(rows):
        _check_obs(row.observation, reader.decision(row.env_id))
        for name in ("dense", "tokens", "validity", "macro_mask", "delay_mask"):
            array = getattr(row.observation, name).values
            assert np.shares_memory(array, packet_bytes) == (name in ("macro_mask", "delay_mask"))
            if isinstance(array.base, np.ndarray):
                assert not array.base.flags.writeable
            for neighbor in (rows[i - 1], other[i]):
                assert not np.shares_memory(array, getattr(neighbor.observation, name).values)
    reader.finish()


# Two unaligned entity slots keep all corruption offsets independent of decoder internals.
SMALL = Layout(("entity",), ((1, 1, 2),), "test")
FIRST = 4 + SUMMARY.size
MASK = 4 + 2 * (4 + 4 + 1)
FLAGS = MASK + 3 * MACROS
TRAILER = FLAGS + 2
SECOND = FIRST + TRAILER + RESULT.size + 3


def test_unaligned_float_bits_and_signed_tokens():
    ids = IDS[:4]
    packet = bytearray(_packet(SMALL, ids))
    # Negative zero and the smallest subnormal must survive the gather bit for bit.
    packet[SECOND + 4 : SECOND + MASK] = pack("<IiBIiB", 0x80000000, -(2**31), 1, 1, -1, 0)
    rows, _ = decode_result(bytes(packet), SMALL, ids)
    expected, _ = _stock(bytes(packet), SMALL, ids)
    _check_obs(rows[1].observation, expected[1].observation)


def test_first_error_precedes_later_batch_failure():
    ids = IDS[:4]
    packet = bytearray(_packet(SMALL, ids))
    packet[FIRST + FLAGS] = 2
    packet[SECOND + 4 : SECOND + 8] = pack("<f", math.nan)
    for decode in (_stock, decode_result):
        with pytest.raises(ValueError, match="^Invalid boolean$"):
            decode(bytes(packet), SMALL, ids)


@pytest.mark.parametrize(
    ("offset", "replacement", "error"),
    [
        (0, pack("<I", 2), "Unexpected worker record count"),
        (4, pack("<f", math.inf), "Invalid worker telemetry"),
        (4 + 40, pack("<I", 9999), "Invalid fighting frame count"),
        (SECOND, pack("<I", IDS[0]), "Unexpected worker route"),
        (SECOND + 4, pack("<f", math.nan), "Nonfinite observation"),
        (SECOND + 13, pack("<f", -math.inf), "Nonfinite observation"),
        (SECOND + MASK - 1, b"\xff", "Invalid boolean"),
        (SECOND + MASK, bytes(MACROS), "Invalid action mask"),
        (SECOND + MASK, b"\x02", "Invalid action mask"),
        (SECOND + MASK + MACROS, b"\x00", "Invalid action mask"),
        (SECOND + FLAGS, b"\x02", "Invalid boolean"),
        (SECOND + FLAGS + 1, b"\x02", "Invalid boolean"),
        (SECOND + TRAILER, pack("<f", math.inf), "Invalid semi-MDP transition"),
        (SECOND + TRAILER + 4, bytes(4), "Invalid semi-MDP transition"),
        (SECOND + TRAILER + 8, pack("<f", math.nan), "Invalid semi-MDP transition"),
        (SECOND + TRAILER + 12, b"\x02", "Invalid boolean"),
        (SECOND + TRAILER + 13, b"\x02", "Invalid boolean"),
        (SECOND + TRAILER + 14, b"\x02", "Invalid boolean"),
        (SECOND + TRAILER + 12, b"\x01", "Invalid terminal discount or flags"),
        (SECOND + TRAILER + 13, b"\x01", "Missing final observation"),
        (FIRST + 4 * (SECOND - FIRST) - 1, b"\x01", "Short worker packet"),
        (SECOND + TRAILER + 11, b"\xff\x02", "Invalid boolean"),
        (SECOND - 7, bytes(4) + b"\x00\x01\x00" + bytes(4), "Missing final observation"),
    ],
)
def test_malformed(offset, replacement, error):
    ids = IDS[:4]
    payload = bytearray(_packet(SMALL, ids))
    payload[offset : offset + len(replacement)] = replacement
    for decode in (_stock, decode_result):
        with pytest.raises(ValueError) as exc:
            decode(bytes(payload), SMALL, ids)
        assert type(exc.value) is ValueError
        assert exc.value.args == (error,)


@pytest.mark.parametrize("mixed", [False, True])
def test_length(mixed):
    ids = IDS[:4]
    packet = _packet(SMALL, ids, mixed=mixed)
    for decode in (_stock, decode_result):
        for cut in (0, 3, FIRST - 1, SECOND, len(packet) - 1):
            with pytest.raises(ValueError, match="^Short worker packet$"):
                decode(packet[:cut], SMALL, ids)
        with pytest.raises(ValueError, match="^Trailing bytes$"):
            decode(packet + b"\x00", SMALL, ids)


@pytest.mark.parametrize("field", ["version", "tag", "worker", "request", "size"])
def test_header_mismatch(field):
    values = {
        "version": PROTOCOL.schemaVersion,
        "tag": PROTOCOL.packets["stepResult"]["id"],
        "worker": 7,
        "request": 0,
        "size": 1,
    }
    values[field] += 1
    transport = BinaryTransport(BytesIO(HEADER.pack(*values.values())), BytesIO(), 7)
    with pytest.raises(ValueError, match="^Worker packet header mismatch$"):
        transport.receive("stepResult", 1)


def test_decode_throughput():
    ids = IDS[:12]
    packet = _packet(ROUTE2, ids)
    timings = {_stock: [], decode_result: [], decode_ready: []}
    for decode in timings:
        decode(packet, ROUTE2, ids)
    repeats = 100
    for i in range(7):
        for decode in timings if i % 2 else reversed(timings):
            elapsed = timeit(partial(decode, packet, ROUTE2, ids), number=repeats)
            timings[decode].append(elapsed * 1e6 / repeats)
    stock, fast, ready = map(median, timings.values())
    print(
        f"12 envs, median us/packet: stock={stock:.2f}, vectorized={fast:.2f}, {stock / fast:.2f}x, "
        f"ready={ready:.2f}, vs materialized={fast / ready:.2f}x"
    )
    assert stock / fast > 1.2
    assert ready < fast


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "layout",
    [
        SMALL,
        ROUTE2,
        create_layout(tuple(name for name in ROUTE2.block_ids if name != "projectiles")),
    ],
)
def test_ready_staging_matches_materialized_bits(layout: Layout, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ids = IDS[:12]
    packet = _packet(layout, ids)
    packed, stats = decode_ready(packet, layout, ids)
    expected, telemetry = _stock(packet, layout, ids)
    assert stats == telemetry
    rows = [r for r in packed if isinstance(r, PacketRow)]
    assert [r.transition() for r in rows] == expected
    mixed = _packet(layout, ids, mixed=True)
    assert decode_ready(mixed, layout, ids) == _stock(mixed, layout, ids)
    pool = Staging(torch.device(device), 25)
    try:
        obs = [r.observation for r in expected]
        reference = pool.stage([*obs, obs[3], *obs])
        actual = pool.borrow_ready([*rows, obs[3], *rows])
        for field, value in vars(reference).items():
            assert torch.equal(value.view(torch.uint8), getattr(actual, field).view(torch.uint8))
    finally:
        pool.close()
