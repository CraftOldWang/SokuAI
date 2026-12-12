# 验证游戏模拟、JS 推理和 PyTorch 策略逐步输出一致，并检查隐藏状态。
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from macro_model_utils import model_dimensions
from torch_macro_inference import TorchMacroPolicy
from train_bc_macro import (
    CARD_EMBED_DIM,
    CARD_EMBED_VOCAB,
    DELAYS,
    GENERIC_MACRO_V2_SCHEMA,
    GENERIC_MACRO_V3_SCHEMA,
    HAND_SLOTS,
    MACRO_V4_ENV_DIM,
    MACRO_V4_SCHEMA,
    MACRO_V4_SELF_DIM,
    MACROS,
    ROOT,
    Dataset,
    has_card_tokens,
    verify_js,
)
from train_ppo_macro import (
    POOL_CLOSE,
    CriticMacroGRUNet,
    EpisodeQueues,
    MacroFrameBatch,
    MacroThreadPool,
    MacroWorkers,
    Opponents,
    YoumuMacroGRUNet,
    args_for_run,
    balance_configs,
    collect_js_rollout,
    conditioned,
    gather,
    masked_log_probs,
    opponent_cost,
    pack_actor,
    post_js_rollout,
    rollout_inference_target,
    stop_worker,
)
from training_fixtures import seed_actor
from worker_ipc import SingleFrameBatch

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
            "--bc-ckpt",
            str(seed_actor(tmp_path)),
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


def write_dataset(folder):
    folder.mkdir()
    count = 18
    rng = np.random.default_rng(29)
    own = rng.normal(size=(count, MACRO_V4_SELF_DIM)).astype("<f4")
    env = rng.normal(size=(count, MACRO_V4_ENV_DIM)).astype("<f4")
    actions = rng.integers(0, 8, size=(count, 2)).astype("<i2")
    masks = np.zeros((count, MACROS), np.uint8)
    masks[:, :3] = 1
    delays = masks.copy()
    delays[:, 1:3] = 5
    targets = np.where(np.arange(count) % 2, 2, 1 | (2 << 8)).astype("<u2")
    cards = rng.integers(0, CARD_EMBED_VOCAB, size=(2, count, HAND_SLOTS)).astype("<u2")
    cards[0, :, 0] = 0
    cards[1, :, -1] = 256
    for name, array in {
        "self.f32": own,
        "env.f32": env,
        "acts.i16": actions,
        "macro_masks.u8": masks,
        "delay_masks.u8": delays,
        "targets.u16": targets,
        "flags.u8": np.full(count, 7, "u1"),
        "dt.u16": np.ones(count, "<u2"),
        "self_card_ids.bin": cards[0],
        "opp_card_ids.bin": cards[1],
    }.items():
        array.tofile(folder / name)
    half = count // 2
    metadata = dict(
        schema=MACRO_V4_SCHEMA,
        macroSchema=MACRO_V4_SCHEMA,
        featureVersion=4,
        handSlots=HAND_SLOTS,
        cardVocabSize=CARD_EMBED_VOCAB,
        selfDim=MACRO_V4_SELF_DIM,
        envDim=MACRO_V4_ENV_DIM,
        macroCount=MACROS,
        delayBuckets=DELAYS,
        holdCadence=4,
        oppActLayout="fixed-1024-unk0",
        totalMacroSteps=count,
        totalFightingFrames=count,
        actionable=True,
        valid=count,
        cancels=count,
        replayIds=["first", "second"],
        episodes=[
            dict(start=i * half, length=half, frames=half, replayId=replay_id, group=i, side=0)
            for i, replay_id in enumerate(["first", "second"])
        ],
    )
    (folder / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")


class MacroV4PipelineTest(unittest.TestCase):
    def run_training(self, *args):
        run = subprocess.run(
            [sys.executable, *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PYTHONIOENCODING": "utf-8",
            },
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-3000:])

    def assert_parity(self, name, parity):
        for head in ("macroMaxAbsDiff", "delayMaxAbsDiff"):
            self.assertLessEqual(parity[head], 1e-5)
        print(f"{name} parity {json.dumps(parity)}")

    def test_packed_worker_slices_match_legacy_normalization_and_cards(self):
        rng = np.random.default_rng(81)
        n = 6
        own, env = (
            rng.normal(size=(n, width)).astype(np.float32)
            for width in (MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM)
        )
        acts = rng.integers(0, 8, size=(2, n), dtype=np.int16)
        cards = rng.integers(0, CARD_EMBED_VOCAB, size=(2, n, HAND_SLOTS), dtype=np.uint16)
        meta = dict(
            feature_version=4,
            self_dim=own.shape[1],
            env_dim=env.shape[1],
            self_mean=own.mean(0),
            env_mean=env.mean(0),
            self_std=own.std(0),
            env_std=env.std(0),
            self_vocab={1: 1, 2: 2},
            opp_vocab={2: 1, 3: 2},
        )
        observations = (own, env, *acts, None, None, *cards)
        legacy = SingleFrameBatch(meta, n)
        legacy.load(observations)
        packed = MacroFrameBatch(meta, n)
        packed.load(observations, slice(4, 6), slice(0, 2))
        packed.load(observations, slice(0, 2), slice(2, 4))
        for actual, expected in zip(packed.tensors, (*legacy.tensors, *cards), strict=True):
            np.testing.assert_array_equal(actual.numpy()[:4], np.asarray(expected)[[4, 5, 0, 1]])

    def test_inference_coalescing_defaults_and_opt_out(self):
        with patch("sys.argv", ["train_ppo_macro.py"]):
            args = args_for_run()
        self.assertEqual(args.infer_coalesce_ms, 1.5)
        self.assertEqual([rollout_inference_target(args, n) for n in (1, 3, 6, 12)], [1, 1, 3, 4])
        with patch(
            "sys.argv",
            ["train_ppo_macro.py", "--infer-min-workers", "1", "--infer-coalesce-ms", "0"],
        ):
            args = args_for_run()
        self.assertEqual((rollout_inference_target(args, 12), args.infer_coalesce_ms), (1, 0))

    def test_dataset_rejects_card_tokens_outside_the_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset"
            write_dataset(path)
            own = np.fromfile(path / "self_card_ids.bin", dtype="<u2")
            own[0] = CARD_EMBED_VOCAB
            own.tofile(path / "self_card_ids.bin")
            with self.assertRaisesRegex(ValueError, "embedding vocabulary"):
                Dataset(SimpleNamespace(data=path))

    def test_streamed_bc_batches_match_preloaded_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset"
            write_dataset(path)
            args = SimpleNamespace(
                data=path,
                seq_len=4,
                stride=4,
                val_groups=1,
                seed=7,
                class_weight_pow=0.0,
                wait_weight=1.0,
                batch_size=2,
            )
            dataset = Dataset(args)
            device = torch.device("cpu")
            windows = np.random.default_rng(args.seed).permutation(dataset.train_windows)
            streamed = list(dataset.batches(windows, args, device))
            dataset.preload(device)
            preloaded = list(dataset.batches(windows, args, device))
            self.assertEqual(len(streamed), 2)
            self.assertTrue(any(not batch[-1].all() for batch in streamed))
            for actual, expected in zip(streamed, preloaded, strict=True):
                for actual_field, expected_field in zip(actual, expected, strict=True):
                    torch.testing.assert_close(actual_field, expected_field, rtol=0, atol=0)

    def test_v4_1_checkpoint_accepts_new_shaping_flags(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "old-resume.pt"
        torch.save({"args": {}, "meta": {"macro_schema": MACRO_V4_SCHEMA}}, path)
        argv = ["train_ppo_macro.py", "--resume-ckpt", str(path)]
        with patch("sys.argv", argv):
            defaults = args_for_run()
        self.assertEqual((defaults.graze_bonus, defaults.wasted_spell_penalty), (0.0, 0.0))
        with patch("sys.argv", [*argv, "--graze-bonus", ".02", "--wasted-spell-penalty", ".4"]):
            args = args_for_run()
        self.assertEqual(
            (args.pressure_reward["graze"], args.pressure_reward["wastedSpell"]), (0.02, 0.4)
        )
        self.assertEqual(args.resume_state["meta"]["macro_schema"], MACRO_V4_SCHEMA)

    def test_v4_league_routes_legacy_anchors_to_their_characters(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            youmu, sakuya = path / "youmu.json", path / "sakuya.json"
            youmu.write_text('{"macroSchema":"youmu-allchar-macro-v3"}', encoding="utf-8")
            sakuya.write_text('{"macroSchema":"generic-macro-v2","charId":2}', encoding="utf-8")
            with patch(
                "sys.argv",
                [
                    "train_ppo_macro.py",
                    "--lua-prob",
                    "0",
                    "--anchor-models",
                    str(youmu),
                    str(sakuya),
                ],
            ):
                args = args_for_run()
            args.all_chars = args.macro_v4 = True
            pool = Opponents(args, path / "v4.json")
            matches = [pool.choose(seed) for seed in range(20)]
            by_name = {match["name"]: match["oppCharId"] for match in matches}
            self.assertEqual(by_name, {"v4": 5, "youmu": 5, "sakuya": 2})
            args.opp_chars = (2,)
            pool = Opponents(args, path / "v4.json")
            self.assertEqual(pool.choose(0)["modelPath"], str(sakuya.resolve()))

    def test_bc_parity_and_resumable_ppo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data = path / "dataset"
            write_dataset(data)
            self.run_training(
                "ml/train_bc_macro.py",
                "--data",
                data,
                "--out-dir",
                path,
                "--device",
                "cpu",
                "--epochs",
                1,
                "--val-groups",
                1,
                "--seq-len",
                9,
                "--stride",
                9,
                "--gpu-mem-fraction",
                "0.55",
                "--torch-threads",
                4,
            )
            bc_stem = "youmu_bc_allchar_macro_v4"
            metadata = json.loads((path / f"{bc_stem}.json").read_bytes())
            self.assertEqual(
                (
                    metadata["featureVersion"],
                    metadata["macroSchema"],
                    metadata["handSlots"],
                    metadata["cardVocabSize"],
                    metadata["cardEmbedDim"],
                ),
                (4, MACRO_V4_SCHEMA, 5, 257, 8),
            )
            for key in ("self_card_emb.weight", "opp_card_emb.weight"):
                weights = np.asarray(metadata["weights"][key])
                self.assertEqual(weights.shape, (257, 8))
                self.assertTrue(np.all(weights[0] == 0))
            self.assertEqual(
                len(metadata["weights"]["enc.0.weight"][0]),
                MACRO_V4_SELF_DIM + MACRO_V4_ENV_DIM + 48 + 80,
            )
            bc_metrics = json.loads((path / f"{bc_stem}_metrics.json").read_bytes())
            self.assert_parity("BC V4", bc_metrics["parity"])

            ppo = "ml/train_ppo_macro.py"
            self.run_training(
                ppo,
                "--bc-ckpt",
                path / f"{bc_stem}.pt",
                "--out-dir",
                path,
                "--device",
                "cpu",
                "--workers",
                4,
                "--envs-per-worker",
                1,
                "--rollout-steps",
                2,
                "--chunk-len",
                2,
                "--updates",
                1,
                "--ppo-epochs",
                1,
                "--checkpoint-interval",
                1,
                "--snapshot-interval",
                0,
                "--max-frames",
                3,
                "--opp-chars",
                "5",
                "--lua-prob",
                0,
            )
            ppo_stem = "youmu_ppo_allchar_macro_v4"
            resume = path / f"{ppo_stem}_resume.pt"
            legacy = torch.load(resume, map_location="cpu", weights_only=False)
            for key in (
                "infer_min_workers",
                "infer_coalesce_ms",
                "graze_bonus",
                "wasted_spell_penalty",
            ):
                del legacy["args"][key]
            torch.save(legacy, resume)
            self.run_training(
                ppo,
                "--resume-ckpt",
                resume,
                "--updates",
                2,
                "--verify-parity",
                "--parity-data",
                data,
                "--graze-bonus",
                ".02",
                "--wasted-spell-penalty",
                ".4",
            )
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(saved["update"], 2)
            for state in (saved["actor"], saved["critic"]):
                self.assertEqual(tuple(state["self_card_emb.weight"].shape), (257, 8))
                self.assertEqual(tuple(state["opp_card_emb.weight"].shape), (257, 8))
            self.assertEqual(
                {int(value["step"]) for value in saved["optimizer"]["state"].values()}, {2}
            )
            report = json.loads((path / f"{ppo_stem}_metrics.json").read_bytes())
            self.assertEqual([row["update"] for row in report["updates"]], [1, 2])
            self.assertEqual(report["cleanWorkerShutdown"], 4)
            self.assertEqual(report["pressureReward"]["graze"], 0.02)
            self.assertEqual(report["pressureReward"]["wastedSpell"], 0.4)
            for row in report["updates"]:
                self.assertEqual(
                    [row["pressureEvents"][key] for key in ("graze", "wastedSpell")], [0, 0]
                )
                self.assertGreaterEqual(row["rolloutInferMeanBatch"], 1)
                self.assertLessEqual(row["rolloutInferMeanBatch"], 4)
            self.assert_parity("PPO V4", report["parity"][ppo_stem])


@pytest.fixture
def exports(tmp_path):
    rng = np.random.default_rng(8123)
    shapes = {
        "self_act_emb.weight": (3, 2),
        "opp_act_emb.weight": (4, 2),
        "self_card_emb.weight": (7, 2),
        "opp_card_emb.weight": (7, 2),
        "enc.0.weight": (8, 31),
        "enc.0.bias": (8,),
        "enc.1.weight": (8,),
        "enc.1.bias": (8,),
        "gru.weight_ih_l0": (15, 8),
        "gru.bias_ih_l0": (15,),
        "gru.weight_hh_l0": (15, 5),
        "gru.bias_hh_l0": (15,),
        "out_ln.weight": (5,),
        "out_ln.bias": (5,),
        "macro_head.weight": (55, 5),
        "macro_head.bias": (55,),
        "macro_emb.weight": (55, 3),
        "delay_head.0.weight": (6, 8),
        "delay_head.0.bias": (6,),
        "delay_head.2.weight": (6, 6),
        "delay_head.2.bias": (6,),
    }
    weights = {k: rng.normal(0, 0.4, s).astype("<f4") for k, s in shapes.items()}
    meta = {
        "arch": "gru_macro",
        "macroSchema": "generic-macro-v3",
        "hiddenDim": 5,
        "selfMean": [0] * 3,
        "selfStd": [1] * 3,
        "envMean": [0] * 4,
        "envStd": [1] * 4,
        "selfVocab": {"0": 1, "201": 2},
        "oppVocab": {"0": 1, "8": 2, "501": 3},
    }
    j, b = (tmp_path / ("actor" + ext) for ext in (".json", ".bin"))
    j.write_text(json.dumps({**meta, "weights": {k: v.tolist() for k, v in weights.items()}}))
    header = json.dumps({**meta, "tensors": list(shapes.items())}).encode()
    b.write_bytes(
        struct.pack("<I", len(header)) + header + b"".join(v.tobytes() for v in weights.values())
    )
    return j, b


def frame(policy, hidden=None, raw=201):
    return policy.step(
        [0.5, -3.0, 0.1], [1.0, 2.0, 3.0, 4.0], raw, 501, [0, 1, 2, 3, 4], [0, 6, 1, 0, 0], hidden
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_disk_formats_recurrent_carry_and_conditional_delay(exports, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a, b = [TorchMacroPolicy.from_export(p, device) for p in exports]
    ha = hb = None
    for _ in range(3):
        ma, ya, ha = frame(a, ha)
        mb, yb, hb = frame(b, hb)
        assert all(t.dtype == torch.float32 and t.device.type == device for t in (ma, ya, ha))
        assert torch.equal(ma, mb) and torch.equal(ha, hb)
        assert torch.equal(a.delay_logits(ya, ma.argmax()), b.delay_logits(yb, mb.argmax()))
    assert not torch.equal(ha, frame(a)[-1])
    assert torch.equal(frame(a, raw=-1234)[0], frame(a, raw=40000)[0])
    with pytest.raises(ValueError, match="out of bounds"):
        a.delay_logits(ya, 55)


def test_batch_matches_two_independent_sequences(exports):
    a = TorchMacroPolicy.from_export(exports[0])
    macro, output, h = a.step(
        [[0.5, -3.0, 0.1]] * 2,
        [[1.0, 2.0, 3.0, 4.0]] * 2,
        [201, 201],
        [501, 501],
        [[0, 1, 2, 3, 4]] * 2,
        [[0, 6, 1, 0, 0]] * 2,
    )
    m, y, hidden = frame(a)
    torch.testing.assert_close(macro, m.expand_as(macro), rtol=0, atol=1e-7)
    torch.testing.assert_close(h, hidden.expand_as(h), rtol=0, atol=1e-7)
    torch.testing.assert_close(
        a.delay_logits(output, [3, 3]), a.delay_logits(y, 3).expand(2, -1), rtol=0, atol=1e-7
    )


def test_binary_rejects_truncation(exports):
    p = exports[1]
    p.write_bytes(p.read_bytes()[:-4])
    with pytest.raises(ValueError, match="Truncated"):
        TorchMacroPolicy.from_export(p)
