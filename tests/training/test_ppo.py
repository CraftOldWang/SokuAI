# 验证 PPO 与分组强化学习的更新、奖惩、断点恢复和并行训练。
import ctypes
import io
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from behavior_telemetry import (
    COUNTER_KEYS,
    REWARD_KEYS,
    WIRE,
    masked_entropy_norm,
    summarize_behavior,
)
from pipeline_telemetry import summarize
from train_bc_macro import build_parser
from train_ppo_macro import (
    ROOT,
    Opponents,
    TrainingMetrics,
    YoumuMacroGRUNet,
    approximate_kl,
    args_for_run,
    bc_forward_kl,
    delay_logits,
    episode_config,
    explained_variance,
    group_advantages,
    masked_log_probs,
    node_worker_command,
)
from train_ppo_macro_multi import load_jobs
from training_fixtures import checksum, okizeme_pool, seed_actor, specialist_pools
from training_throttle import apply_limits, idle, subprocess_priority_flags


class BehaviorTelemetryTest(unittest.TestCase):
    def test_normalized_entropy_masks_singletons_and_illegal_logits(self):
        logits = torch.tensor([[99.0, 0.0, 0.0], [99.0, 99.0, 0.0], [99.0, math.log(3), 0.0]])
        legal = torch.tensor([[False, True, True], [False, False, True], [False, True, True]])
        result = masked_entropy_norm(masked_log_probs(logits, legal), legal)
        self.assertAlmostEqual(result[0].item(), 1.0)
        self.assertTrue(math.isnan(result[1]))
        self.assertAlmostEqual(
            result[2].item(),
            -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2),
            places=6,
        )

    def test_opponents_top_two_and_absolute_reward_shares(self):
        totals = np.zeros(WIRE.size // 8)
        totals[:4] = [8, 6, 1, 1]
        totals[COUNTER_KEYS.index("airJ6cContacts")] = 4
        totals[COUNTER_KEYS.index("airJ6cGapCount")] = 3
        totals[len(COUNTER_KEYS) : len(COUNTER_KEYS) + 2] = [8, -4]
        totals[len(COUNTER_KEYS) + len(REWARD_KEYS) :][:2] = [8, 12]
        masks = np.array([np.nan, 1.0, 0.5, 0.5, np.nan, 0.4, 0.8, 0.6])
        opponents = np.array([25, 25, 25, 25, 45, 45, 45, 45])
        actions = np.array([0, 4, 4, 6, 0, 7, 8, 9])
        episodes = [dict(oppCharId=5, pool="lua", winner="neural_p1", dmgDealt=95, dmgTaken=20)]
        behavior = summarize_behavior(
            opponents,
            actions,
            masks,
            np.arange(8),
            np.arange(8) / 2,
            episodes,
            totals,
            {"approxKl": 0.01, "kl": 0.1, "bcForwardKl": 0.2},
        )
        lua = behavior["byOpponent"]["5:lua"]
        self.assertEqual(
            (lua["episodes"], lua["winRate"], lua["meanDmgDiff"], lua["steps"]), (1, 1.0, 75.0, 4)
        )
        self.assertEqual(lua["top2Macros"], [4, 6])
        self.assertEqual(lua["top2ActionShare"], 1.0)
        self.assertAlmostEqual(lua["maskedEntropyNorm"], 2 / 3, places=6)
        self.assertEqual(lua["explainedVariance"], 0.75)
        anchor = behavior["byOpponent"]["5:anchor"]
        self.assertIsNone(anchor["winRate"])
        self.assertEqual(anchor["top2Macros"], [7, 8])
        self.assertAlmostEqual(anchor["top2ActionShare"], 2 / 3, places=6)
        self.assertEqual(behavior["global"]["top2ActionShare"], 0.5)
        self.assertEqual(behavior["macroHealth"]["invalidCancelRate"], 0.125)
        self.assertEqual(behavior["badHabits"]["airJ6cGapRate"], 0.75)
        shares = behavior["rewardShares"]
        self.assertEqual(shares["damageTaken"], {"signedMean": -0.5, "absoluteShare": 0.6})
        self.assertAlmostEqual(sum(part["absoluteShare"] for part in shares.values()), 1.0)
        self.assertAlmostEqual(sum(part["signedMean"] for part in shares.values()), 0.5)


class ForwardKLTest(unittest.TestCase):
    def test_joint_distribution_and_masked_gradients(self):
        torch.manual_seed(17)
        actor = YoumuMacroGRUNet(4, 4, 4, 4, 8)
        ref = YoumuMacroGRUNet(4, 4, 4, 4, 8).requires_grad_(False)
        hidden = torch.randn(1, 1, 8)
        bits = torch.tensor([[[1, 5, 0]]], dtype=torch.uint8)
        logits = torch.tensor([[[0.6, -0.3, 100.0]]], requires_grad=True)
        macro = masked_log_probs(logits, bits.bool())
        teacher = masked_log_probs(torch.zeros_like(logits), bits.bool())
        loss = bc_forward_kl(actor, ref, hidden, hidden, macro, teacher, bits, torch.arange(6))

        # Enumerate the three legal (macro, delay) pairs: (0,0), (1,0), (1,2).
        def joint(model, log_macro):
            delay = delay_logits(model, hidden[0, 0], torch.tensor(1))[[0, 2]].log_softmax(-1)
            return torch.cat((log_macro[0, 0, :1], log_macro[0, 0, 1] + delay))

        p, q = joint(actor, macro), joint(ref, teacher)
        torch.testing.assert_close(loss, (q.exp() * (q - p)).sum())
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 2].item(), 0.0)
        self.assertGreater(actor.delay_head[-1].bias.grad.abs().sum().item(), 0.0)
        self.assertEqual(actor.delay_head[-1].bias.grad[1].item(), 0.0)


class EpisodeConfigTest(unittest.TestCase):
    @staticmethod
    def args(*flags):
        with patch("sys.argv", ["train_ppo_macro.py", *flags]):
            args = args_for_run()
            args.all_chars = True
            return args

    def test_node_v8_pool_size_is_a_node_cli_flag(self):
        for flags, expected, entry in (
            ((), [], "rl-env-worker-macro.mjs"),
            (("--worker-mode", "threads"), ["--v8-pool-size=0"], "rl-env-worker-pool.mjs"),
            (
                ("--worker-mode", "threads", "--node-v8-pool-size", "8"),
                ["--v8-pool-size=8"],
                "rl-env-worker-pool.mjs",
            ),
            (("--node-v8-pool-size", "2"), ["--v8-pool-size=2"], "rl-env-worker-macro.mjs"),
        ):
            with self.subTest(flags=flags):
                command = node_worker_command(self.args(*flags))
                self.assertEqual(command[:-1], ["node", *expected])
                self.assertEqual(Path(command[-1]).name, entry)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--node-v8-pool-size", "-1")
        with patch("train_ppo_macro.torch.load", return_value={"args": {"worker_mode": "threads"}}):
            self.assertEqual(
                node_worker_command(self.args("--resume-ckpt", "old.pt"))[1], "--v8-pool-size=0"
            )
            command = node_worker_command(
                self.args("--resume-ckpt", "old.pt", "--worker-mode", "processes")
            )
            self.assertEqual(len(command), 2)

    def test_dropout_resume_override_and_episode_draw(self):
        with patch("train_ppo_macro.torch.load", return_value={"args": {"opp_char_dropout": 0.75}}):
            self.assertEqual(self.args("--resume-ckpt", "old.pt").opp_char_dropout, 0.75)
            args = self.args("--resume-ckpt", "old.pt", "--opp-char-dropout", ".25")
        self.assertEqual(args.opp_char_dropout, 0.25)
        pool = Opponents(args, Path("selfplay.json"))
        masks = [episode_config(args, pool, seed, 190)["maskOppChar"] for seed in range(256)]
        self.assertTrue(45 <= sum(masks) <= 85)
        args.opp_char_dropout = 0
        self.assertNotIn("maskOppChar", episode_config(args, pool, 7, 190))

    def test_defense_sparring_samples_every_requested_character(self):
        chars = (0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18)
        for allowed in ((13,), chars):
            args = self.args("--sparring-ratio", "1", "--opp-chars", ",".join(map(str, allowed)))
            pool = Opponents(args, Path("selfplay.json"))
            sampled = [episode_config(args, pool, seed, 102)["opponent"] for seed in range(128)]
            self.assertEqual({row["type"] for row in sampled}, {"defense-sparring"})
            self.assertEqual({row["oppCharId"] for row in sampled}, set(allowed))

    def test_worker_character_union_includes_all_pool_and_model_characters(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixtures = {
                "pressure": {"snapshots": [{"opponent": 2}, {"opponent": 3, "p1": 4, "p2": 2}]},
                "combo": {
                    "targetChar": 0,
                    "snapshots": [{"opponent": 7, "p2": {"characterId": 8}}],
                },
                "specialist": {"snapshots": [{"opponent": 6, "p1": {"charId": 9}}]},
                "anchor": {"charId": 13},
                "human": {
                    "arch": "gru",
                    "featureVersion": 2,
                    "selfDim": 61,
                    "envDim": 71,
                    "delay": 0,
                    "charId": 18,
                },
            }
            paths = {name: root / f"{name}.json" for name in fixtures}
            for name, content in fixtures.items():
                paths[name].write_text(json.dumps(content))
            args = self.args(
                "--p1-char",
                "0",
                "--opp-chars",
                "2,11",
                "--snapshot-ratio",
                ".2",
                "--snapshot-pool",
                str(paths["pressure"]),
                "--combo-pool",
                str(paths["combo"]),
                "--specialist-pool",
                str(paths["specialist"]),
                "--anchor-models",
                str(paths["anchor"]),
                "--human-opp-models",
                str(paths["human"]),
            )
            pool = Opponents(args, Path("selfplay.json"))
            self.assertEqual(pool.snapshot_chars, (2,))
            self.assertEqual(pool.worker_chars(), (0, 2, 3, 4, 6, 7, 8, 9, 11, 13, 18))

    def test_worker_character_defaults_and_invalid_snapshot_id(self):
        args = self.args()
        args.all_chars = False
        pool = Opponents(args, Path("selfplay.json"))
        self.assertEqual(pool.worker_chars(), (5,))
        with tempfile.TemporaryDirectory() as folder:
            args.specialist_pool = Path(folder) / "specialist.json"
            args.specialist_pool.write_text('{"snapshots":[{"opponent":20}]}')
            with self.assertRaisesRegex(ValueError, "Invalid opponent character ID 20"):
                pool.worker_chars()

    def test_legacy_seeds_and_v3_deck_overrides(self):
        args = self.args("--lua-prob", "0")
        pool = Opponents(args, Path("selfplay.json"))
        self.assertEqual(
            (args.combo_ratio, args.combo_horizon, args.limit100_bonus, args.combo_drop_penalty),
            (0.0, 200, 0.0, 0.0),
        )
        for seed in range(10):
            rng = random.Random(seed)
            legacy = episode_config(args, pool, seed, 91)
            self.assertEqual(
                (legacy["p1DeckId"], legacy["p2DeckId"]), (rng.randrange(4), rng.randrange(4))
            )
            current = episode_config(args, pool, seed, 102)
            self.assertEqual(current["opponent"], legacy["opponent"])
            self.assertNotIn("p1DeckId", current)
            self.assertNotIn("p2DeckId", current)
            self.assertNotIn("comboPool", current)
        args.lua_prob = 1.0
        self.assertEqual(
            episode_config(args, pool, 7, 91)["p2DeckId"],
            episode_config(args, pool, 7, 102)["p2DeckId"],
        )
        args.p1_deck = "2"
        self.assertEqual(episode_config(args, pool, 7, 102)["p1Deck"], "2")

    def test_disjoint_reset_intervals_and_dummy(self):
        args = self.args(
            "--combo-pool",
            "combo.json",
            "--combo-ratio",
            ".25",
            "--combo-horizon",
            "123",
            "--limit100-bonus",
            "7",
            "--combo-drop-penalty",
            "2",
        )
        pool = Opponents(args, Path("selfplay.json"))
        args.snapshot_ratio, args.snapshot_pool, pool.snapshot_chars = (
            0.5,
            Path("pressure.json"),
            (0,),
        )
        kinds = set()
        for seed in range(64):
            draw = random.Random(seed ^ 0x5743).random()
            config = episode_config(args, pool, seed, 102)
            self.assertEqual("snapshotPool" in config, draw < 0.5)
            self.assertEqual("comboPool" in config, 0.5 <= draw < 0.75)
            if "comboPool" in config:
                self.assertEqual(config["opponent"], {"type": "always-tech"})
                self.assertEqual(
                    (config["comboHorizon"], config["limit100Bonus"], config["comboDropPenalty"]),
                    (123, 7, 2),
                )
            kinds.add(("snapshotPool" in config, "comboPool" in config))
        self.assertEqual(len(kinds), 3)

    def test_human_opponents_respect_matchups_and_fresh_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            models = []
            for char in (0, 2):
                path = Path(folder) / f"{char}.json"
                path.write_text(
                    json.dumps(
                        dict(
                            arch="gru",
                            featureVersion=2,
                            selfDim=61,
                            envDim=71,
                            delay=0,
                            charId=char,
                        )
                    )
                )
                models.append(str(path))
            args = self.args(
                "--human-opp-models", *models, "--human-opp-prob", "1", "--opp-chars", "2"
            )
            pool = Opponents(args, Path("selfplay.json"))
            for seed in range(8):
                config = episode_config(args, pool, seed, 102)
                self.assertEqual(config["opponent"]["oppCharId"], 2)
                self.assertEqual(config["opponent"]["pool"], "human-bc")
                self.assertNotIn("p2DeckId", config)
            pool.snapshot_chars = (2,)
            self.assertEqual(pool.choose(1, demonstration=True)["type"], "lua")
            args.opp_chars = (7,)
            with self.assertRaisesRegex(ValueError, "match --opp-chars"):
                Opponents(args, Path("selfplay.json"))

    def test_reject_invalid_probabilities_horizon_and_coefficients(self):
        for flags in (
            ["--specialist-ratio", "nan"],
            ["--specialist-ratio", ".1"],
            [
                "--combo-ratio",
                ".4",
                "--combo-pool",
                "c",
                "--specialist-ratio",
                ".7",
                "--specialist-pool",
                "s",
            ],
            ["--punish-bonus", "-1"],
            ["--tech-catch-bonus", "inf"],
            ["--specialist-horizon", "65536"],
            ["--combo-ratio", ".1"],
            [
                "--snapshot-ratio",
                ".8",
                "--snapshot-pool",
                "p",
                "--combo-ratio",
                ".3",
                "--combo-pool",
                "c",
            ],
            ["--combo-ratio", "nan"],
            ["--combo-horizon", "65536"],
            ["--limit100-bonus", "inf"],
            ["--combo-drop-penalty", "-1"],
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.args(*flags)

    def test_generic_youmu_league(self):
        with tempfile.TemporaryDirectory() as folder:
            anchor = Path(folder) / "youmu.json"
            anchor.write_text('{"arch":"gru_macro"}')
            args = self.args("--p1-char", "2", "--anchor-models", str(anchor), "--lua-prob", ".5")
            pool = Opponents(args, Path("sakuya.json"))
            matches = [episode_config(args, pool, seed, 91) for seed in range(100)]
            opponents = [match["opponent"] for match in matches]
            self.assertEqual({o["oppCharId"] for o in opponents}, {5})
            self.assertEqual(
                {o["difficulty"] for o in opponents if o["type"] == "lua"},
                {"normal", "hard", "super", "human"},
            )
            self.assertEqual(
                {o["modelPath"] for o in opponents if o["type"] == "neural"},
                {str(anchor.resolve())},
            )
            self.assertTrue(all("p1DeckId" not in m and "p2DeckId" not in m for m in matches))

    def test_interrupt_finishes_current_update_without_periodic_saves(self):
        root = Path(__file__).resolve().parents[2]
        # Deliver an actual Python signal during a minibatch on Windows and POSIX.
        script = """
import signal, sys
sys.path.insert(0, 'ml')
import train_ppo_macro as ppo
sig = getattr(signal, sys.argv.pop(1))
optimize = ppo.optimize
def interrupt(*args):
    signal.raise_signal(sig)
    return optimize(*args)
ppo.optimize = interrupt
ppo.main()
"""
        for sig in ("SIGINT", "SIGTERM"):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as directory:
                run = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        script,
                        sig,
                        "--bc-ckpt",
                        str(seed_actor(directory)),
                        "--device",
                        "cpu",
                        "--torch-threads",
                        "1",
                        "--num-envs",
                        "1",
                        "--envs-per-worker",
                        "1",
                        "--rollout-steps",
                        "1",
                        "--chunk-len",
                        "1",
                        "--max-frames",
                        "1",
                        "--updates",
                        "2",
                        "--ppo-epochs",
                        "1",
                        "--out-dir",
                        directory,
                        "--out-tag",
                        "signal",
                        "--checkpoint-interval",
                        "0",
                    ],
                    cwd=root,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    capture_output=True,
                    encoding="utf-8",
                    timeout=90,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                out = Path(directory)
                ckpt = torch.load(
                    out / "youmu_signal_resume.pt", map_location="cpu", weights_only=False
                )
                self.assertEqual(ckpt["update"], 1)
                self.assertEqual({int(v["step"]) for v in ckpt["optimizer"]["state"].values()}, {1})
                report = json.loads((out / "youmu_signal_metrics.json").read_bytes())
                self.assertEqual((len(report["updates"]), report["cleanWorkerShutdown"]), (1, 1))
                self.assertEqual(
                    json.loads((out / "youmu_signal_metrics.jsonl").read_bytes()),
                    report["updates"][0],
                )

    def test_resume_with_changed_workers_and_output_tag(self):
        root = Path(__file__).resolve().parents[2]
        script = """
import json, sys, time
from types import SimpleNamespace
sys.path.insert(0, 'ml')
import train_ppo_macro as ppo
sleeps, timers = [], []
timer = ppo.rollout_timer
def sleep(seconds):
    sleeps.append(seconds)
    time.sleep(seconds)
def rollout_timer(enabled):
    timers.append(enabled)
    return timer(enabled)
ppo.time = SimpleNamespace(perf_counter=time.perf_counter, sleep=sleep)
ppo.rollout_timer = rollout_timer
ppo.main()
print(json.dumps([sleeps, timers]))
"""
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)

            def run(*flags):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        script,
                        "--bc-ckpt",
                        str(seed_actor(out)),
                        *map(str, flags),
                    ],
                    cwd=root,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    encoding="utf-8",
                    capture_output=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-1200:])
                return json.loads(result.stdout.splitlines()[-1])

            suffixes = (".pt", ".json", "_resume.pt", "_metrics.json", "_metrics.jsonl")
            run(
                "--out-dir",
                out,
                "--out-tag",
                "original",
                "--device",
                "cpu",
                "--torch-threads",
                "1",
                "--gpu-mem-fraction",
                ".40",
                "--num-envs",
                "6",
                "--envs-per-worker",
                "3",
                "--rollout-steps",
                "1",
                "--chunk-len",
                "1",
                "--max-frames",
                "1",
                "--ppo-epochs",
                "1",
                "--minibatch-chunks",
                "16",
                "--updates",
                "1",
                "--checkpoint-interval",
                "1",
                "--snapshot-interval",
                "1",
            )
            old_files = {
                out / f"youmu_original{suffix}": (out / f"youmu_original{suffix}").read_bytes()
                for suffix in suffixes
            }
            old_snapshot = out / "youmu_original_pool/snap_u0001.json"
            old_files[old_snapshot] = old_snapshot.read_bytes()
            original = out / "youmu_original_resume.pt"
            old = torch.load(original, map_location="cpu", weights_only=False)

            fork = out / "fork"
            sleeps, timers = run(
                "--resume-ckpt",
                original,
                "--out-dir",
                fork,
                "--out-tag",
                "quieter",
                "--workers",
                "1",
                "--updates",
                "2",
                "--snapshot-interval",
                "0",
                "--checkpoint-interval",
                "0",
                "--no-pipeline",
                "--rollout-sleep-ms",
                "2",
                "--process-priority",
                "below_normal",
            )
            new_path = fork / "youmu_quieter_resume.pt"
            saved = torch.load(new_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["updates"][0], old["updates"][0])
            self.assertEqual(saved["resets_by_env"], [r + 2 for r in old["resets_by_env"][:3]])
            self.assertEqual(saved["pool_snapshots"], [str(old_snapshot.resolve())])
            self.assertTrue(all((fork / f"youmu_quieter{suffix}").is_file() for suffix in suffixes))
            report = json.loads((fork / "youmu_quieter_metrics.json").read_bytes())
            self.assertEqual(
                (report["tag"], report["numEnvs"], report["cleanWorkerShutdown"]), ("quieter", 3, 1)
            )
            latest = report["updates"][-1]
            self.assertEqual([row["update"] for row in report["updates"]], [1, 2])
            self.assertEqual(
                json.loads((fork / "youmu_quieter_metrics.jsonl").read_bytes()), latest
            )
            self.assertEqual((latest["poolSize"], latest["macroSteps"]), (1, 3))
            self.assertEqual(sleeps, [0.002] * latest["rolloutInferCalls"])
            self.assertEqual(timers, [True])
            self.assertTrue(
                all(math.isfinite(latest[k]) for k in ("policyLoss", "valueLoss", "kl"))
            )

            run(
                "--resume-ckpt",
                new_path,
                "--out-tag",
                "expanded",
                "--num-envs",
                "9",
                "--updates",
                "3",
                "--rollout-sleep-ms",
                "0",
                "--snapshot-interval",
                "1",
                "--max-snapshots",
                "1",
            )
            expanded = torch.load(
                fork / "youmu_expanded_resume.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(
                expanded["resets_by_env"],
                [r + 2 for r in saved["resets_by_env"]] + [max(saved["resets_by_env"]) + 3] * 6,
            )
            self.assertEqual(expanded["pool_snapshots"], ["snap_u0003.json"])
            for path, contents in old_files.items():
                self.assertEqual(path.read_bytes(), contents, str(path))

    def test_resume_two_plus_two_with_all_three_reset_pools(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="youmu-specialist-") as directory:
            analysis, test_env = specialist_pools(Path(directory))
            cmd = [
                sys.executable,
                "ml/train_ppo_macro.py",
                "--bc-ckpt",
                str(seed_actor(directory, 3)),
                "--device",
                "cpu",
                "--num-envs",
                "3",
                "--envs-per-worker",
                "3",
                "--rollout-steps",
                "8",
                "--chunk-len",
                "4",
                "--total-updates",
                "2",
                "--ppo-epochs",
                "1",
                "--minibatch-chunks",
                "3",
                "--snapshot-interval",
                "0",
                "--checkpoint-interval",
                "2",
                "--out-tag",
                "specialist_smoke",
                "--out-dir",
                directory,
                "--tech-catch-bonus",
                "1.5",
                "--punish-bonus",
                "2",
                "--sparring-ratio",
                "1",
            ]
            for flag, name, ratio in [
                ("snapshot", "pressure", ".3"),
                ("combo", "combo", ".3"),
                ("specialist", "specialist", ".4"),
            ]:
                cmd.extend(
                    [
                        f"--{flag}-pool",
                        str(analysis / f"{name}.json"),
                        f"--{flag}-ratio",
                        ratio,
                        f"--{flag}-horizon",
                        "3",
                    ]
                )
            run = subprocess.run(
                cmd,
                cwd=root,
                env={
                    **os.environ,
                    **test_env,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "PYTHONIOENCODING": "utf-8",
                },
                capture_output=True,
                encoding="utf-8",
                timeout=240,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-1000:])
            report = json.loads(
                (Path(directory) / "youmu_specialist_smoke_metrics.json").read_text()
            )
            self.assertEqual(report["cleanWorkerShutdown"], 1)
            self.assertEqual(len(report["updates"]), 2)
            for key in ("snapshotEpisodes", "comboEpisodes", "specialistEpisodes"):
                self.assertGreater(sum(u[key] for u in report["updates"]), 0, key)
            out = Path(directory)
            resume = out / "youmu_specialist_smoke_resume.pt"
            first = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(first["update"], 2)
            journal = out / "youmu_specialist_smoke_metrics.jsonl"
            with journal.open("ab") as stream:
                stream.write(b'{"update":3,"abandoned":true}\n{"update":4')
            run = subprocess.run(
                [*cmd[:2], "--resume-ckpt", str(resume), "--updates", "4"],
                cwd=root,
                env={
                    **os.environ,
                    **test_env,
                    "PYTHONIOENCODING": "utf-8",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                capture_output=True,
                encoding="utf-8",
                timeout=240,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-1000:])
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(saved["update"], 4)
            self.assertEqual(saved["updates"][:2], first["updates"])
            self.assertGreater(min(saved["resets_by_env"]), min(first["resets_by_env"]))
            self.assertGreater(
                next(iter(saved["optimizer"]["state"].values()))["step"],
                next(iter(first["optimizer"]["state"].values()))["step"],
            )
            report = json.loads((out / "youmu_specialist_smoke_metrics.json").read_text())
            self.assertEqual(report["updates"], json.loads(json.dumps(saved["updates"])))
            self.assertEqual([u["update"] for u in report["updates"]], [1, 2, 3, 4])
            self.assertEqual(
                [json.loads(line) for line in journal.read_bytes().splitlines()],
                report["updates"][2:],
            )
            for row in report["updates"]:
                self.assertTrue(
                    all(
                        math.isfinite(row[k])
                        for k in ("policyLoss", "valueLoss", "kl", "bcForwardKl")
                    )
                )
            for suffix in ("", "_final"):
                path = out / f"youmu_specialist_smoke{suffix}.json"
                subprocess.run(
                    [
                        "node",
                        "--input-type=module",
                        "-e",
                        "import {loadModel} from './ml/policy-runtime.mjs'; await loadModel(process.argv[1]);",
                        str(path),
                    ],
                    cwd=root,
                    check=True,
                    timeout=30,
                )


class TrainingMetricsTest(unittest.TestCase):
    def test_pipeline_metrics_count_append_and_all_snapshot_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            report = {"updates": [{"update": 1, "name": "試合"}]}
            with TrainingMetrics(path) as metrics:
                metrics.initialize(report, resuming=True)
                previous = {"update": 2, "pipeline": {"resources": {"diskWrittenKb": 0.0}}}
                latest = {"update": 3, "pipeline": {"resources": {"diskWrittenKb": 0.0}}}
                metrics.append(previous, 2, 3)
                first_line = metrics.journal.read_bytes()
                self.assertEqual(
                    previous["pipeline"]["resources"]["diskWrittenKb"] * 1024, len(first_line)
                )
                metrics.append(latest, 3, 4)
                journal_size = metrics.journal.stat().st_size - len(first_line)
                metrics.sync()
                first_sync_size = path.stat().st_size
                report["cleanWorkerShutdown"] = 2
                metrics.sync()
                expected = (
                    journal_size
                    + first_sync_size
                    + path.stat().st_size
                    + 2 * metrics.disk_field_width
                )
                self.assertEqual(latest["pipeline"]["resources"]["diskWrittenKb"] * 1024, expected)
                lines = metrics.journal.read_bytes().splitlines()
                self.assertEqual(
                    list(map(json.loads, lines)), json.loads(path.read_bytes())["updates"][1:]
                )

    def test_pipeline_phase_totals_batch_quantiles_worker_tail_and_gc(self):
        timing = dict.fromkeys(("ipc", "pack", "online", "post", "receive", "reset", "ppo"), 0.125)
        samples = [
            [
                (8.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.25),
                (12.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0),
            ],
            [
                (4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0),
                (8.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.75),
            ],
        ]
        row = summarize(1000, timing, [6, 12, 6, 18], samples, 16, {}, (2, 0.5))
        self.assertEqual(sum(row["pythonBreakdownMs"].values()), 1000)
        self.assertEqual(row["pythonBreakdownMs"]["otherMs"], 125)
        self.assertEqual(sum(row["workerBreakdownMs"].values()), 16)
        self.assertEqual(row["workerBreakdownMs"]["workerOtherMs"], 3.5)
        self.assertAlmostEqual(row["inferBatch"]["p95"], 17.1)
        self.assertEqual(
            {key: value for key, value in row["inferBatch"].items() if key != "p95"},
            {"calls": 4, "mean": 10.5, "p50": 9.0, "max": 18},
        )
        self.assertEqual(row["workerStepTailMs"]["p50"], 8.0)
        self.assertEqual(row["workerStepTailMs"]["count"], 4)
        self.assertAlmostEqual(row["workerStepTailMs"]["p99"], 11.88)
        self.assertEqual(
            row["stragglerMs"],
            {
                "gapMs": 4.0,
                "spreadMs": 8.0,
                "minWorkerMs": 12.0,
                "meanWorkerMs": 16.0,
                "maxWorkerMs": 20.0,
            },
        )
        self.assertEqual(row["nodeGc"], {"count": 5, "pauseMs": 1.5})

    def test_steady_append_writes_exactly_one_line_and_interrupt_syncs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_metrics.json"
            journal = path.with_suffix(".jsonl")
            matchup = dict.fromkeys(
                range(20), {"episodes": 35, "winRate": 0.641025641, "distinctMacros": 12}
            )
            timings = dict.fromkeys(
                ("pack", "inference", "send", "receive", "reset", "ppo", "other"), 1.12345678
            )
            events = dict.fromkeys(
                (
                    "guardCrush",
                    "spiritDamage",
                    "techCatches",
                    "cleanPunishes",
                    "lowSpiritFlight",
                    "pressureReset",
                    "selfCrush",
                    "cornerPressure",
                    "specialistEpisode",
                ),
                123,
            )
            history = [
                {
                    "update": i,
                    "oppCharId": matchup,
                    "pool": matchup,
                    "timingBreakdown": timings,
                    "pressureEvents": events,
                }
                for i in range(1, 361)
            ]
            report = {
                "arch": "gru_macro",
                "updates": history,
                "selectedUpdate": 360,
                "elapsedSeconds": 6800,
            }
            stats = {**history[-1], "update": 361, "updateSec": 19}
            expected = (json.dumps(stats, separators=(",", ":")) + "\n").encode()

            with self.assertRaises(KeyboardInterrupt), TrainingMetrics(path) as metrics:
                metrics.initialize(report, resuming=True)
                before = path.read_bytes(), path.stat().st_mtime_ns
                with patch("train_ppo_macro.json_atomic") as atomic:
                    metrics.append(stats, 361, 6819)
                    atomic.assert_not_called()
                self.assertEqual(journal.read_bytes(), expected)
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
                self.assertLess(len(expected), 4096)
                self.assertGreater(len(before[0]), 1_500_000)
                raise KeyboardInterrupt
            self.assertEqual(
                path.read_bytes(), json.dumps(report, indent=2).replace("\n", os.linesep).encode()
            )
            self.assertEqual(len(json.loads(path.read_bytes())["updates"]), 361)

    def test_training_syncs_on_best_periodic_and_final_exports(self):
        root = Path(__file__).resolve().parents[2]
        script = """
import json, os, sys, torch
sys.path.insert(0, 'ml')
import train_ppo_macro as ppo
from pathlib import Path
out = Path(sys.argv[1])
path = out / 'youmu_sync_metrics.json'
journal = path.with_suffix('.jsonl')
collect, atomic, checkpoint = ppo.collect_rollout, ppo.json_atomic, ppo.write_checkpoint
rollouts, events = 0, []
def rows():
    return [json.loads(line) for line in journal.read_bytes().splitlines()]
def rollout(*args):
    global rollouts
    rollouts += 1
    if rollouts == 2:
        assert not path.exists()
        assert len(rows()) == 1
    if rollouts == 4:
        assert json.loads(path.read_bytes())['updates'] == rows()
    episodes, elapsed, calls = collect(*args)
    if rollouts == 2:
        episodes += [dict(episodes[0], opponentType='lua', snapshot=False)] * 20
    return episodes, elapsed, calls
def export(directory, name, *args):
    checkpoint(directory, name, *args)
    events.append((name, len(rows())))
def sync(target, payload, *args):
    atomic(target, payload, *args)
    if target == path:
        update = len(payload['updates'])
        assert json.loads(path.read_bytes())['updates'] == rows()
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(payload))
        if update == 3:
            saved = torch.load(out / 'youmu_sync_resume.pt', weights_only=False)
            assert saved['update'] == 3
            assert json.loads(json.dumps(saved['updates'])) == rows()
        events.append(('metrics', update))
ppo.collect_rollout, ppo.json_atomic, ppo.write_checkpoint = rollout, sync, export
sys.argv = ['train_ppo_macro.py', '--bc-ckpt', sys.argv[2], '--out-dir', str(out), '--out-tag', 'sync', '--device', 'cpu',
            '--torch-threads', '1', '--num-envs', '1', '--envs-per-worker', '1',
            '--rollout-steps', '1', '--chunk-len', '1', '--max-frames', '1', '--updates', '4',
            '--checkpoint-interval', '3', '--ppo-epochs', '1']
ppo.main()
assert events == [('youmu_sync', 2), ('metrics', 2), ('metrics', 3),
                  ('youmu_sync_final', 4), ('youmu_sync', 4), ('metrics', 4)], events
"""
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run(
                [sys.executable, "-c", script, directory, str(seed_actor(directory))],
                cwd=root,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True,
                encoding="utf-8",
                timeout=90,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-1500:])


class PPOHealthTest(unittest.TestCase):
    def test_approximate_kl_is_the_schulman_estimator(self):
        ratios = torch.tensor([0.5, 1.0, 2.0])
        expected = ((ratios - 1) - ratios.log()).mean()
        torch.testing.assert_close(approximate_kl(ratios.log()), expected)
        self.assertEqual(approximate_kl(torch.zeros(4)).item(), 0)
        self.assertGreaterEqual(approximate_kl(torch.tensor([-1e-7, 1e-7])).item(), 0)

    def test_explained_variance_handles_constant_and_negative_cases(self):
        returns = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(explained_variance(returns, returns + 1), 1)
        self.assertEqual(explained_variance(returns, torch.zeros_like(returns)), 0)
        self.assertEqual(explained_variance(returns, -returns), -3)
        self.assertIsNone(explained_variance(torch.tensor([1.0]), torch.tensor([2.0])))
        self.assertIsNone(explained_variance(torch.tensor([0.0, 1e-7]), torch.zeros(2)))

    def test_cpu_rollout_matches_training_device_and_preserves_ppo_updates(self):
        self.assertEqual(EpisodeConfigTest.args().rollout_infer_device, "same")
        self.assertEqual(
            EpisodeConfigTest.args("--rollout-infer-device", "cpu").rollout_infer_device, "cpu"
        )
        root = Path(__file__).resolve().parents[2]
        script = """
import json, math, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, 'ml')
import torch
import train_ppo_macro as ppo

out = Path(sys.argv[1])
checkpoint = sys.argv[2]
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
sample, masked, clip, optimize = (ppo.sample_rollout_actions, ppo.masked_log_probs,
                                  torch.nn.utils.clip_grad_norm_, ppo.optimize)

def shared_draw(probs, count):
    assert count == 1
    # Feed both devices the same uniform draw for a masked categorical sample.
    draws = torch.linspace(.23, .85, len(probs), device=probs.device).unsqueeze(-1)
    return (probs.cumsum(-1) < draws).sum(-1, keepdim=True)

def sample_and_record(actor, frames, hidden, macro_mask, delay_mask, shifts):
    assert hidden.device.type == expected_infer
    if device == 'cuda' and expected_infer == 'cpu':
        assert torch.get_num_threads() == 1
    logs = []
    def record_logs(logits, mask):
        result = masked(logits, mask)
        logs.append(result.cpu())
        return result
    with patch.object(torch, 'multinomial', shared_draw), patch.object(ppo, 'masked_log_probs', record_logs):
        result = sample(actor, frames, hidden, macro_mask, delay_mask, shifts)
    traces.append((*logs, *(t.cpu() for t in result)))
    return result

def optimize_and_record(*args):
    norms = []
    def record_norm(*clip_args, **kwargs):
        norm = clip(*clip_args, **kwargs)
        norms.append(float(norm))
        return norm
    assert args[6][0].device.type == device
    with patch.object(torch.nn.utils, 'clip_grad_norm_', record_norm):
        result = optimize(*args)
    norms_per_update.append(norms)
    return result

ppo.sample_rollout_actions = sample_and_record
ppo.optimize = optimize_and_record
run_traces, checkpoints = [], []
for mode in ('same', 'cpu'):
    expected_infer = device if mode == 'same' else 'cpu'
    traces, norms_per_update = [], []
    sys.argv = ['train_ppo_macro.py', '--bc-ckpt', checkpoint, '--device', device, '--rollout-infer-device', mode,
                '--worker-mode', 'threads', '--num-envs', '3', '--envs-per-worker', '3',
                '--rollout-steps', '2', '--chunk-len', '2', '--max-frames', '60', '--max-grad-norm', '.01',
                '--updates', '2', '--ppo-epochs', '2', '--minibatch-chunks', '2', '--no-pipeline',
                '--out-dir', str(out), '--out-tag', mode, '--checkpoint-interval', '2']
    ppo.main()
    report = json.loads((out / f'youmu_{mode}_metrics.json').read_bytes())
    assert report['rolloutInferDevice'] == expected_infer
    assert report['cleanWorkerShutdown'] == 1
    assert len(report['updates']) == len(norms_per_update) == 2
    assert max(map(max, norms_per_update)) > .01, norms_per_update
    for stats, norms in zip(report['updates'], norms_per_update):
        assert len(norms) == 4
        assert math.isclose(stats['gradNorm'], sum(norms) / len(norms), rel_tol=1e-6)
        assert math.isclose(stats['maxGradNorm'], max(norms), rel_tol=1e-6)
        assert math.isfinite(stats['approxKl']) and stats['approxKl'] >= 0
        assert stats['explainedVariance'] is None or math.isfinite(stats['explainedVariance'])
    run_traces.append(traces)
    ckpt = torch.load(out / f'youmu_{mode}_resume.pt', map_location='cpu', weights_only=False)
    assert {int(state['step']) for state in ckpt['optimizer']['state'].values()} == {8}
    checkpoints.append(ckpt)

assert len(run_traces[0]) == len(run_traces[1]) == 4
for same, cpu in zip(*run_traces):
    for a, b in zip(same, cpu):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a, b, rtol=0, atol=0 if a.dtype == torch.long else 1e-4)
for model in ('actor', 'critic'):
    torch.testing.assert_close(checkpoints[0][model], checkpoints[1][model], rtol=0, atol=1e-4)
"""
        with tempfile.TemporaryDirectory() as folder:
            run = subprocess.run(
                [sys.executable, "-c", script, folder, str(seed_actor(folder))],
                cwd=root,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-2000:])


def short_macro_dataset(path, schema, groups):
    """Three supervised decisions per episode with a legal two-way delay."""
    path.mkdir()
    generic = schema == "generic-macro-v3"
    own, env = (115, 91) if generic else (138, 190)
    count = 3 * len(groups)
    meta = dict(
        schema=schema,
        featureVersion=3 if generic else 4,
        selfDim=own,
        envDim=env,
        macroCount=55,
        delayBuckets=[0, 1, 2, 4, 8, 14],
        oppActLayout="fixed-1024-unk0",
        cardVocabSize=257,
        handSlots=5,
        cardEmbedDim=8,
        holdCadence=4,
        actionable=True,
        myonDeliveryGate=not generic,
        totalMacroSteps=count,
        totalFightingFrames=count,
        valid=count,
        cancels=count,
        replayIds=[],
        episodes=[],
    )
    if generic:
        meta.update(charId=2, macroMode="generic")
    for i, group in enumerate(groups):
        replay = f"{path.name}-{i}"
        meta["replayIds"].append(replay)
        meta["episodes"].append(
            dict(start=3 * i, length=3, frames=3, group=group, replayId=replay, side=0, round=1)
        )
    (path / "routes.json").write_text(
        json.dumps({"audit": {"heldOutOverlap": 0}, "routes": meta["episodes"]})
    )
    (path / "meta.json").write_text(json.dumps(meta))
    for name, width in (("self", own), ("env", env)):
        np.zeros((count, width), "<f4").tofile(path / f"{name}.f32")
        np.full((count, 5), 17, "<u2").tofile(
            path / ("self_card_ids.bin" if name == "self" else "opp_card_ids.bin")
        )
    np.zeros((count, 2), "<i2").tofile(path / "acts.i16")
    masks = np.zeros((count, 55), "u1")
    masks[:, [0, 28]] = 1
    masks.tofile(path / "macro_masks.u8")
    masks[:, 28] = 3
    masks.tofile(path / "delay_masks.u8")
    np.full(count, 28 + 256, "<u2").tofile(path / "targets.u16")
    np.ones(count, "<u2").tofile(path / "dt.u16")
    np.full(count, 7, "u1").tofile(path / "flags.u8")
    return path


def test_bc_short_demo_mixing_and_generic_card_auxiliary(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from macro_model_utils import model_dimensions
    from train_ppo_macro import ROOT, DemoBatches

    schema = "generic-macro-v3"
    human = short_macro_dataset(tmp_path / "human", schema, ["left", "right"])
    demos = short_macro_dataset(tmp_path / "demos", schema, ["combo"])
    subprocess.run(
        [
            sys.executable,
            "ml/train_bc_macro.py",
            "--data",
            str(human),
            "--demo-data",
            str(demos),
            "--verified-demo-routes-sha256",
            checksum(demos / "routes.json"),
            "--demo-repeat",
            "3",
            "--demo-weight",
            ".5",
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--val-groups",
            "1",
            "--torch-threads",
            "1",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        check=True,
        timeout=90,
    )
    metrics = json.loads((tmp_path / "char2_bc_macro_v3_metrics.json").read_bytes())
    assert (metrics["demoTrainSteps"], metrics["demoWindows"], metrics["demoRepeat"]) == (3, 1, 3)
    meta = torch.load(tmp_path / "char2_bc_macro_v3.pt", weights_only=False)
    model = YoumuMacroGRUNet(*model_dimensions(meta), feature_version=3, macro_schema=schema)
    model.load_state_dict(meta.pop("model_state"))
    batches = DemoBatches(
        SimpleNamespace(
            chunk_len=16,
            demo_batch_size=2,
            seed=7,
            demo_data=demos,
            verified_demo_routes_sha256=checksum(demos / "routes.json"),
        ),
        meta,
    )
    loss, _, count = batches.loss(model, torch.arange(6))
    assert count.item() == 6
    loss.backward()
    for grad in (
        model.macro_head.bias.grad,
        model.delay_head[-1].bias.grad,
        model.self_card_emb.weight.grad,
    ):
        assert grad.abs().sum() > 0
    assert model.macro_head.bias.grad[1] == model.delay_head[-1].bias.grad[2] == 0

    for mode in ("same", "js"):
        subprocess.run(
            [
                sys.executable,
                "ml/train_ppo_macro.py",
                "--bc-ckpt",
                str(tmp_path / "char2_bc_macro_v3.pt"),
                "--out-dir",
                str(tmp_path),
                "--out-tag",
                mode,
                "--device",
                "cpu",
                "--torch-threads",
                "1",
                "--worker-mode",
                "threads",
                "--rollout-infer-device",
                mode,
                "--num-envs",
                "1",
                "--envs-per-worker",
                "1",
                "--rollout-steps",
                "2",
                "--chunk-len",
                "2",
                "--updates",
                "1",
                "--ppo-epochs",
                "1",
                "--max-frames",
                "4",
                "--opp-chars",
                "5",
                "--lua-prob",
                "1",
                "--demo-data",
                str(demos),
                "--verified-demo-routes-sha256",
                checksum(demos / "routes.json"),
                "--demo-coef",
                ".3",
                "--demo-batch-size",
                "2",
            ],
            cwd=ROOT,
            check=True,
            timeout=90,
        )
        update = json.loads((tmp_path / f"{mode}_metrics.json").read_bytes())["updates"][0]
        assert update["demo_loss"] > 0 and 0 <= update["demo_acc"] <= 1

    from train_bc_macro import check_demo_provenance

    pin = {"id": "excluded-demo", "set": "excluded-group", "sha256": "a" * 64}
    fake = tmp_path / "benchmarks/held-out"
    fake.mkdir(parents=True)
    (fake / "held-out-replays.json").write_text(json.dumps([pin]))
    (fake / "combo-benchmark-baseline.json").write_text(
        json.dumps(dict(heldReplays=[], snapshots=[], heldSets=[]))
    )
    monkeypatch.setattr("train_bc_macro.ROOT", tmp_path)
    demo_meta = json.loads((demos / "meta.json").read_bytes())
    for field, value in (("replayId", pin["id"]), ("group", pin["set"]), ("sha256", pin["sha256"])):
        (demos / "routes.json").write_text(json.dumps({"routes": [{field: value}]}))
        with np.testing.assert_raises_regex(ValueError, "held-out"):
            check_demo_provenance(demos, demo_meta)


def test_group_relative_advantage_uses_population_variance_and_clips():
    returns = np.array([0.0, 1.0, -2.0, 9.0])
    expected = np.clip((returns - np.mean(returns)) / (np.std(returns, ddof=0) + 1e-6), -0.8, 0.8)
    advantages, flat = group_advantages(returns, 0.8)
    np.testing.assert_allclose(advantages, expected, rtol=0, atol=1e-14)
    assert not flat
    for sample in ([1.0], [3.0, 3.0, 3.0, 3.0], [1.0, 1.0 + 1e-7]):
        advantages, flat = group_advantages(sample, 3.0)
        assert flat
        np.testing.assert_array_equal(advantages, np.zeros(len(sample)))


@pytest.mark.parametrize("mode", ["same", "js"])
def test_grouped_snapshot_ppo_completes_and_keeps_the_critic_on_ordinary_steps(tmp_path, mode):
    pool_path = ROOT / "benchmarks/manifests/grpo-snapshots-v4-4.json"
    source = json.loads(pool_path.read_bytes())
    row = next(
        row
        for row in source["snapshots"]
        if row["category"] == "22b_crush" and row["replay"] == "20261107-youmu-utsuho-102"
    )
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"format": source["format"], "snapshots": [row]}), encoding="utf-8")
    okizeme = okizeme_pool(tmp_path)
    opponent = json.loads(okizeme.read_bytes())["snapshots"][0]["opponent"]
    ckpt = seed_actor(tmp_path, 4)
    command = [
        sys.executable,
        str(ROOT / "ml/train_ppo_macro.py"),
        "--bc-ckpt",
        str(ckpt),
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--worker-mode",
        "threads",
        "--rollout-infer-device",
        mode,
        "--num-envs",
        "1",
        "--envs-per-worker",
        "1",
        "--rollout-steps",
        "2",
        "--chunk-len",
        "1",
        "--updates",
        "1",
        "--ppo-epochs",
        "1",
        "--max-frames",
        "3",
        "--checkpoint-interval",
        "0",
        "--snapshot-interval",
        "0",
        "--opp-chars",
        str(opponent),
        "--lua-prob",
        "1",
        "--out-tag",
        "test",
        "--bc-aux-coef",
        ".03",
    ]

    def run(name, flags):
        folder = tmp_path / name
        result = subprocess.run(
            [*command, "--out-dir", str(folder), *flags], cwd=ROOT, capture_output=True, timeout=120
        )
        assert result.returncode == 0, (result.stdout + result.stderr).decode(
            "utf-8", errors="replace"
        )
        metrics = [
            json.loads(line)
            for line in (folder / "youmu_test_metrics.jsonl").read_text().splitlines()
        ]
        update = next(row for row in metrics if row["update"] == 1)
        final = torch.load(folder / "youmu_test_final.pt", map_location="cpu", weights_only=False)
        return update, final

    plain, baseline = run("ordinary", [])
    guided, model = run(
        "grouped",
        [
            "--grpo-pool",
            str(okizeme),
            "--grpo-pool-sha256",
            checksum(okizeme),
            "--grpo-ratio",
            ".5",
            "--grpo-group-size",
            "4",
            "--grpo-horizon",
            "130",
        ],
    )

    demos = short_macro_dataset(tmp_path / "demo", "youmu-allchar-macro-v4", ["combo"])
    assisted, _ = run(
        "supervised",
        [
            "--demo-data",
            str(demos),
            "--verified-demo-routes-sha256",
            checksum(demos / "routes.json"),
            "--demo-coef",
            ".3",
            "--demo-batch-size",
            "2",
            "--opp-chars",
            str(row["opponent"]),
            "--grpo-pool",
            str(pool),
            "--grpo-pool-sha256",
            checksum(pool),
            "--grpo-ratio",
            ".5",
            "--grpo-group-size",
            "4",
            "--grpo-horizon",
            "130",
        ],
    )
    assert assisted["demo_loss"] > 0 and 0 <= assisted["demo_acc"] <= 1
    assert assisted["grpo"]["perTag"]["22b_crush"]["trajectories"] == 4
    assert "demo_loss" not in guided
    grpo = guided["grpo"]
    assert "grpo" not in plain
    assert grpo["groups"] == 1
    assert grpo["trajectories"] == 4
    assert grpo["criticSteps"] == 0
    assert grpo["steps"] >= 4
    assert grpo["perTag"]["okizeme"]["trajectories"] == 4
    assert grpo["bestReturn"] >= grpo["meanReturn"]
    assert grpo["advStd"] > 0
    assert guided["valueLoss"] == plain["valueLoss"]
    for key, tensor in baseline["critic_state"].items():
        torch.testing.assert_close(tensor, model["critic_state"][key], rtol=0, atol=0)
    assert any(
        not torch.equal(tensor, model["model_state"][key])
        for key, tensor in baseline["model_state"].items()
    )


@pytest.mark.parametrize("schedule", ["concurrent", "round-robin"])
def test_multi_training_writes_standalone_artifacts(tmp_path, schedule):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            [
                {"name": "first", "workers": 1, "updates": 2, "rollout_infer_device": "js"},
                {"name": "second", "workers": 1, "updates": 2, "worker_mode": "processes"},
            ]
        )
    )
    entry = ROOT / "ml/train_ppo_macro_multi.py"
    command = [
        sys.executable,
        str(entry),
        "--bc-ckpt",
        str(seed_actor(tmp_path)),
        "--jobs-config",
        str(jobs),
        "--schedule",
        schedule,
        "--out-dir",
        str(tmp_path),
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--worker-mode",
        "threads",
        "--node-v8-pool-size",
        "1",
        "--envs-per-worker",
        "1",
        "--rollout-steps",
        "2",
        "--chunk-len",
        "1",
        "--ppo-epochs",
        "1",
        "--max-frames",
        "10",
        "--round-robin-chunk",
        "1",
        "--checkpoint-interval",
        "0",
        "--snapshot-interval",
        "0",
    ]
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as process:
        output, _ = process.communicate(timeout=120)
        assert process.returncode == 0, output[-4000:]
        pid = process.pid
    summary = json.loads((tmp_path / "multi_run_summary.json").read_text())
    assert (summary["status"], summary["schedule"], summary["pythonPid"]) == (
        "completed",
        schedule,
        pid,
    )
    for name, job in summary["jobs"].items():
        assert job["lastUpdate"] == 2 and job["cleanWorkerShutdown"] == 1
        path = Path(job["metrics"])
        report = json.loads(path.read_text())
        journal = list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))
        assert report["updates"] == journal
        assert [row["update"] for row in journal] == [1, 2]
        for row in journal:
            behavior = row["behavior"]
            assert sum(bucket["steps"] for bucket in behavior["byOpponent"].values()) == 2
            assert behavior["macroHealth"]["totalMacros"] == 2
            assert sum(
                part["signedMean"] for part in behavior["rewardShares"].values()
            ) == pytest.approx(row["rolloutMeanStepReward"])
        assert torch.load(job["resume"], weights_only=False, map_location="cpu")["update"] == 2
        assert (tmp_path / f"youmu_{name}.json").is_file()
        assert (tmp_path / f"youmu_{name}_final.json").is_file()


def test_multi_rejects_overlapping_job_outputs(tmp_path):
    config = tmp_path / "jobs.json"
    config.write_text(
        json.dumps(
            [{"name": "first", "out_tag": "shared"}, {"name": "second", "out_tag": "youmu_shared"}]
        )
    )
    with pytest.raises(ValueError, match="output tags overlap"):
        load_jobs(config, ["--out-dir", str(tmp_path)], "concurrent")


def test_multi_passes_grouped_rollouts_and_telemetry(tmp_path):
    config = tmp_path / "jobs.json"
    config.write_text(
        json.dumps(
            [
                {
                    "name": "first",
                    "behavior_telemetry": False,
                    "grpo_pool": "first.json",
                    "grpo_ratio": 0.12,
                    "grpo_group_size": 6,
                    "grpo_horizon": 160,
                    "grpo_coef": 1.0,
                    "grpo_adv_clip": 3.0,
                },
                {"name": "second", "behavior-telemetry": True},
            ]
        )
    )
    first, second = load_jobs(config, ["--behavior-telemetry"], "round-robin")
    assert first.args.behavior_telemetry is False
    assert second.args.behavior_telemetry is True
    assert (
        first.args.grpo_pool,
        first.args.grpo_ratio,
        first.args.grpo_group_size,
        first.args.grpo_horizon,
        first.args.grpo_coef,
        first.args.grpo_adv_clip,
    ) == (Path("first.json"), 0.12, 6, 160, 1.0, 3.0)


class ThrottleTest(unittest.TestCase):
    def test_cli_defaults_and_limits(self):
        for parse, flag in [
            (build_parser().parse_args, "--minibatch-sleep-ms"),
            (args_for_run, "--minibatch-sleep-ms"),
        ]:
            with patch("sys.argv", ["train"]):
                args = parse()
            self.assertIsNone(args.gpu_mem_fraction)
            self.assertIsNone(args.torch_threads)
            self.assertEqual(args.process_priority, "normal")
            self.assertEqual(getattr(args, flag[2:].replace("-", "_")), 0)
            for key, value in [
                (flag, "-1"),
                ("--torch-threads", "0"),
                ("--gpu-mem-fraction", "1.01"),
                ("--process-priority", "high"),
            ]:
                with (
                    patch("sys.argv", ["train", key, value]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse()
            with patch(
                "sys.argv",
                ["train", flag, "15", "--gpu-mem-fraction", ".45", "--torch-threads", "4"],
            ):
                args = parse()
            with (
                patch("torch.cuda.set_per_process_memory_fraction") as mem,
                patch("torch.set_num_threads") as threads,
                patch("torch.set_num_interop_threads", side_effect=RuntimeError) as interop,
            ):
                apply_limits(args, torch.device("cpu"))
                mem.assert_not_called()
                apply_limits(args, torch.device("cuda"))
                mem.assert_called_once_with(0.45)
                threads.assert_called_with(4)
                self.assertEqual(interop.call_count, 2)
                interop.assert_called_with(1)

    def test_rollout_sleep_cli(self):
        with patch("sys.argv", ["train"]):
            self.assertEqual(args_for_run().rollout_sleep_ms, 0)
        for text in ("-1", "nan", "inf"):
            with (
                self.subTest(text=text),
                patch("sys.argv", ["train", "--rollout-sleep-ms", text]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                args_for_run()

    def test_process_priority_and_creation_flags(self):
        for priority, flag, adjustment in [
            ("normal", 0, 0),
            ("below_normal", 0x4000, 5),
            ("idle", 0x40, 10),
        ]:
            with (
                self.subTest(priority=priority),
                patch("sys.argv", ["train", "--process-priority", priority]),
            ):
                args = args_for_run()
                kernel = Mock()
                with (
                    patch("training_throttle.os", SimpleNamespace(name="nt")),
                    patch.object(ctypes, "windll", SimpleNamespace(kernel32=kernel), create=True),
                ):
                    self.assertEqual(subprocess_priority_flags(args), flag)
                    apply_limits(args, torch.device("cpu"))
                    if flag:
                        kernel.SetPriorityClass.assert_called_once_with(
                            kernel.GetCurrentProcess.return_value, flag
                        )
                    else:
                        kernel.SetPriorityClass.assert_not_called()
                nice = Mock()
                with patch("training_throttle.os", SimpleNamespace(name="posix", nice=nice)):
                    self.assertEqual(subprocess_priority_flags(args), 0)
                    apply_limits(args, torch.device("cpu"))
                    if adjustment:
                        nice.assert_called_once_with(adjustment)
                    else:
                        nice.assert_not_called()

    def test_gpu_is_idle_during_sleep(self):
        with patch("torch.cuda.synchronize") as sync, patch("time.sleep") as sleep:
            idle(0.0, torch.device("cuda"))
            sync.assert_not_called()
            sleep.assert_not_called()
            idle(0.015, torch.device("cuda"))
            sync.assert_called_once()
            sleep.assert_called_once_with(0.015)
