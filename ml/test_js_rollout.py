import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from train_bc_macro import (
    CARD_EMBED_DIM,
    CARD_EMBED_VOCAB,
    DELAYS,
    HAND_SLOTS,
    MACROS,
    GENERIC_MACRO_V2_SCHEMA,
    GENERIC_MACRO_V3_SCHEMA,
    MACRO_V4_ENV_DIM,
    MACRO_V4_SCHEMA,
    MACRO_V4_SELF_DIM,
    ROOT,
    has_card_tokens,
    verify_js,
)
from train_bc_gru import model_dimensions
from train_ppo_macro import (
    CriticMacroGRUNet,
    EpisodeQueues,
    MacroFrameBatch,
    MacroThreadPool,
    MacroWorkers,
    POOL_CLOSE,
    YoumuMacroGRUNet,
    balance_configs,
    collect_js_rollout,
    conditioned,
    gather,
    masked_log_probs,
    opponent_cost,
    pack_actor,
    post_js_rollout,
    stop_worker,
)


SCHEMAS = (GENERIC_MACRO_V2_SCHEMA, GENERIC_MACRO_V3_SCHEMA, MACRO_V4_SCHEMA)


def metadata(schema):
    version, own, env = {
        GENERIC_MACRO_V2_SCHEMA: (2, 77, 91),
        GENERIC_MACRO_V3_SCHEMA: (3, 115, 91),
        MACRO_V4_SCHEMA: (4, MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM),
    }[schema]
    meta = dict(
        arch="gru_macro",
        feature_version=version,
        self_dim=own,
        env_dim=env,
        hidden_dim=32,
        self_vocab={7: 1},
        opp_vocab={i: i + 1 for i in range(1024)},
        self_mean=np.linspace(-0.3, 0.9, own, dtype=np.float32),
        self_std=np.linspace(0.6, 1.2, own, dtype=np.float32),
        env_mean=np.linspace(-0.3, 0.9, env, dtype=np.float32),
        env_std=np.linspace(0.6, 1.2, env, dtype=np.float32),
        delay=0,
        mask_prev_input=False,
        macro_schema=schema,
        opp_act_layout="fixed-1024-unk0",
        delay_buckets=DELAYS,
    )
    if schema != MACRO_V4_SCHEMA:
        meta.update(char_id=2, macro_mode="generic")
    if has_card_tokens(meta):
        meta.update(
            card_vocab_size=CARD_EMBED_VOCAB, card_embed_dim=CARD_EMBED_DIM, hand_slots=HAND_SLOTS
        )
    return meta


@pytest.mark.parametrize("schema", SCHEMAS)
def test_binary_logits_match_pytorch(schema):
    meta = {**metadata(schema), "hidden_dim": 256}
    torch.manual_seed(273)
    actor = YoumuMacroGRUNet(
        *model_dimensions(meta), feature_version=meta["feature_version"], macro_schema=schema
    )
    rng = np.random.default_rng(25)
    count = MACROS
    own = rng.standard_normal((count, meta["self_dim"]), dtype=np.float32)
    env = rng.standard_normal((count, meta["env_dim"]), dtype=np.float32)
    acts = np.column_stack((rng.choice([7, -1, 11], count), rng.integers(-100, 1200, count)))
    cards = (
        tuple(
            rng.integers(0, CARD_EMBED_VOCAB, (count, HAND_SLOTS), dtype=np.int32) for _ in range(2)
        )
        if has_card_tokens(meta)
        else ()
    )
    sample = SimpleNamespace(
        metadata=meta, parity_sample=(own, env, acts, np.arange(count), *cards)
    )
    with torch.inference_mode():
        actor.macro_head.weight.mul_(2)
        actor.delay_head[-1].weight.mul_(2)
    result = verify_js(
        actor, sample, Path("unused.json"), torch.device("cpu"), pack_actor(actor, meta)
    )
    assert result["macroMaxAbsDiff"] < 1e-5
    assert result["delayMaxAbsDiff"] < 1e-5


def test_balance_retains_draws_and_limits_prefix_skew():
    rng = np.random.default_rng(0)
    opponents = [
        {"type": "neural", "pool": "human-bc", "oppCharId": 2},
        {"type": "neural", "oppCharId": 6},
        {"type": "neural", "oppCharId": 5},
        {"type": "lua"},
        {"type": "defense-sparring"},
    ]
    configs = [
        {"seed": i, "opponent": opponents[j]}
        for i, j in enumerate(rng.integers(len(opponents), size=192))
    ]
    queues, loads = balance_configs(configs, [0] * 6)
    assert balance_configs(configs, [0] * 6) == (queues, loads)
    assert (
        sorted((config for batch in queues for config in batch), key=lambda c: c["seed"]) == configs
    )
    for depth in range(1, 33):
        prefix = [sum(map(opponent_cost, queue[:depth])) for queue in queues]
        assert max(prefix) - min(prefix) <= max(map(opponent_cost, configs)) - 1
        assert sorted(config["seed"] for queue in queues for config in queue[:depth]) == list(
            range(depth * 6)
        )
    unbalanced = [sum(map(opponent_cost, configs[i : i + 32])) for i in range(0, len(configs), 32)]
    assert max(loads) - min(loads) < max(unbalanced) - min(unbalanced)


@pytest.mark.parametrize("threaded", [True, False], ids=["threads", "processes"])
@pytest.mark.parametrize("schema", SCHEMAS)
def test_rollout_continues_hidden_after_sync_and_refills_terminal_envs(threaded, schema):
    torch.manual_seed(7)
    meta = metadata(schema)
    entry = "rl-env-worker-pool.mjs" if threaded else "rl-env-worker-macro.mjs"
    worker_args = ["2", str(meta["env_dim"]), "--chars", "2,5", "--pipeline-telemetry"]
    if schema != MACRO_V4_SCHEMA:
        worker_args += ["--p1-char", "2", "--macro-schema", schema]
    procs = [
        subprocess.Popen(
            ["node", str(ROOT / "ml" / entry), *(["2"] if threaded else []), *worker_args],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        for _ in range(1 if threaded else 2)
    ]
    host = MacroThreadPool(procs[0], 2) if threaded else None
    workers = MacroWorkers(
        host.workers if host else procs, 2, meta["env_dim"], meta["self_dim"], macro_schema=schema
    )
    n, horizon, hdim = 4, 4, meta["hidden_dim"]
    records = np.empty((n, horizon), dtype=workers.transition_dtype)
    start_hidden = np.empty((n, hdim), np.float32)
    counts = np.zeros(n, np.int64)
    args = SimpleNamespace(
        envs_per_worker=2, rollout_steps=horizon, rollout_sleep_ms=0.0, chunk_len=2, bc_aux_coef=0.1
    )
    model_schema = dict(feature_version=meta["feature_version"], macro_schema=schema)
    actor = YoumuMacroGRUNet(*model_dimensions(meta), **model_schema)
    critic = CriticMacroGRUNet(*model_dimensions(meta), **model_schema)
    ref = deepcopy(actor).requires_grad_(False)
    batch = MacroFrameBatch(meta, n * horizon)
    final_batch = MacroFrameBatch(meta, n)
    carry = torch.zeros(1, n, hdim)
    last_done = np.zeros(n, bool)
    critic_h = ref_h = carry.clone()

    def config(seed):
        return dict(
            seed=seed,
            gamma=0.997,
            maxFrames=1,
            oppChars=[5],
            opponent={"type": "lua", "oppCharId": 5},
        )

    queues = EpisodeQueues(config, 2, 2, counts, 7, prefetch=1)
    initial = queues.initial()
    for worker in range(2):
        initial[worker * 2 + 1]["maxFrames"] = 3000
    try:
        with ThreadPoolExecutor(max_workers=2) as readers, torch.inference_mode():
            workers.sync_actor(actor, readers, meta)
            workers.reset(range(n), iter(initial).__next__)
            for i in range(2):
                workers.start_update()
                queues.start_update()
                timings = dict.fromkeys(("reset", "send", "receive", "scatter", "resetWorker"), 0.0)
                episodes, _, refills = collect_js_rollout(
                    args, workers, readers, queues, records, start_hidden, timings
                )
                assert refills >= 2
                assert len(episodes) == 8
                assert counts.tolist() == [1 + 4 * (i + 1), 1] * 2
                assert np.all(records["dt"] > 0)
                assert np.array_equal(
                    records["done"].astype(bool),
                    np.tile([[True] * horizon, [False] * horizon], (2, 1)),
                )
                assert workers.rollout_samples[0][0][3] > 0
                # The long episodes finish their chunk while their siblings wait for a refill.
                assert workers.rollout_step_times[0].size == horizon + 2
                torch.testing.assert_close(
                    torch.from_numpy(start_hidden)[None], carry, atol=3e-6, rtol=0
                )

                batch.load_rollout(records)
                final_batch.load(workers.observations)
                obs = [x.reshape(n, horizon, *x.shape[1:]).transpose(0, 1) for x in batch.tensors]
                resets = np.vstack((last_done, records["done"].T[:-1])).astype(bool)
                last_done = records["done"][:, -1].astype(bool)
                final_obs = final_batch.tensors
                masks, delay_masks, actions = (
                    torch.tensor(records[key].transpose(1, 0, 2).copy(), dtype=dtype)
                    for key, dtype in (
                        ("macroMask", torch.bool),
                        ("delayMask", torch.uint8),
                        ("action", torch.long),
                    )
                )
                shifts = torch.arange(len(DELAYS))
                (
                    old_lp,
                    values,
                    bootstrap,
                    prior,
                    actor_chunks,
                    critic_chunks,
                    got_critic,
                    got_ref,
                ) = post_js_rollout(
                    args,
                    actor,
                    critic,
                    ref,
                    obs,
                    final_obs,
                    resets,
                    last_done,
                    torch.from_numpy(start_hidden)[None],
                    critic_h,
                    ref_h,
                    masks,
                    delay_masks,
                    actions,
                    shifts,
                )
                assert old_lp.isfinite().all()
                assert prior[2].shape == (horizon, n, MACROS, len(DELAYS))
                carry = torch.from_numpy(start_hidden)[None].clone()
                for t, is_done in enumerate(resets):
                    terminal = torch.from_numpy(is_done).view(1, n, 1)
                    for h in (carry, critic_h, ref_h):
                        h.masked_fill_(terminal, 0)
                    if t % args.chunk_len == 0:
                        torch.testing.assert_close(
                            actor_chunks[t // args.chunk_len], carry[0], atol=2e-6, rtol=0
                        )
                        torch.testing.assert_close(
                            critic_chunks[t // args.chunk_len], critic_h[0], atol=2e-6, rtol=0
                        )
                    frame = [x[t].unsqueeze(1) for x in obs]
                    active, carry = actor.encode_observations(frame, carry)
                    value, critic_h = critic(frame, critic_h)
                    frozen, ref_h = ref.encode_observations(frame, ref_h)
                    macro, delay = actions[t].unbind(-1)
                    macro_log = masked_log_probs(actor.macro_head(active[:, 0]), masks[t])
                    delay_log, multiple = conditioned(
                        actor, active[:, 0], macro, delay_masks[t], shifts
                    )
                    assert masks[t].gather(-1, macro[:, None]).all()
                    assert ((delay_masks[t].gather(-1, macro[:, None])[:, 0] >> delay) & 1).all()
                    torch.testing.assert_close(
                        old_lp[t],
                        gather(macro_log, macro) + multiple * gather(delay_log, delay),
                        atol=2e-6,
                        rtol=0,
                    )
                    torch.testing.assert_close(values[t], value[:, 0], atol=2e-6, rtol=0)
                    torch.testing.assert_close(
                        prior[0][t],
                        masked_log_probs(ref.macro_head(frozen[:, 0]), masks[t]),
                        atol=2e-6,
                        rtol=0,
                    )
                for h in (carry, critic_h, ref_h):
                    h.masked_fill_(torch.from_numpy(last_done).view(1, n, 1), 0)
                expected, _ = critic([x.unsqueeze(1) for x in final_obs], critic_h)
                torch.testing.assert_close(bootstrap, expected[:, 0], atol=2e-6, rtol=0)
                torch.testing.assert_close(got_critic, critic_h, atol=2e-6, rtol=0)
                torch.testing.assert_close(got_ref, ref_h, atol=2e-6, rtol=0)
                if i == 0:
                    actor.gru.bias_ih_l0.add_(0.15)
                    if schema == GENERIC_MACRO_V3_SCHEMA:
                        actor.self_card_emb.weight[:, 0].add_(0.75)
                        actor.opp_card_emb.weight[:, 1].sub_(0.5)
                    workers.sync_actor(actor, readers)

            # Read the states produced using the updated weights without taking another step.
            for w in range(2):
                workers.request_rollout(w, [0, 0], [])
                _, final_hidden, transitions, _ = workers.receive_rollout(w, hdim)
                assert not transitions.size
                torch.testing.assert_close(
                    torch.from_numpy(final_hidden), carry[0, w * 2 : (w + 1) * 2], atol=3e-6, rtol=0
                )
    finally:
        assert all([stop_worker(child, POOL_CLOSE if threaded else b"\x03") for child in procs])
        if host:
            host.reader.join()


@pytest.mark.parametrize("threaded", [True, False], ids=["threads", "processes"])
def test_js_cli_trains_two_updates(threaded, tmp_path):
    mode = "threads" if threaded else "processes"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "ml/train_ppo_macro.py"),
            "--out-dir",
            str(tmp_path),
            "--out-tag",
            "js_test",
            "--device",
            "cpu",
            "--torch-threads",
            "1",
            "--worker-mode",
            mode,
            "--rollout-infer-device",
            "js",
            "--num-envs",
            "2",
            "--envs-per-worker",
            "1",
            "--rollout-steps",
            "4",
            "--chunk-len",
            "2",
            "--max-frames",
            "1",
            "--updates",
            "2",
            "--snapshot-interval",
            "0",
            "--ppo-epochs",
            "2",
            "--bc-aux-coef",
            ".1",
        ],
        cwd=ROOT,
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        timeout=90,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads((tmp_path / "youmu_js_test_metrics.json").read_bytes())
    assert report["rolloutInferDevice"] == "js"
    assert report["cleanWorkerShutdown"] == 2
    for row in report["updates"]:
        assert row["macroSteps"] == row["completedEpisodes"] == 8
        assert row["rolloutInferCalls"] == 0
        assert np.isfinite(
            [row[key] for key in ("approxKl", "gradNorm", "kl", "bcForwardKl")]
        ).all()
        pipeline = row["pipeline"]
        assert pipeline["pythonBreakdownMs"]["weightSyncMs"] > 0
        assert pipeline["pythonBreakdownMs"]["onlineInferMs"] == 0
        assert sum(pipeline["pythonBreakdownMs"].values()) == pytest.approx(row["updateSec"] * 1000)
        assert pipeline["workerBreakdownMs"]["p1NnMs"] > 0
        assert sum(pipeline["workerBreakdownMs"].values()) == pytest.approx(
            row["rolloutJsSimSec"] * 1000
        )
