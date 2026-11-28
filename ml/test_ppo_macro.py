import unittest
import io
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch

from train_ppo_macro import (Opponents, YoumuMacroGRUNet, args_for_run, bc_forward_kl, delay_logits,
                             episode_config, masked_log_probs)


class ForwardKLTest(unittest.TestCase):
    def test_joint_distribution_and_masked_gradients(self):
        torch.manual_seed(17)
        actor = YoumuMacroGRUNet(4, 4, 4, 4, 8)
        ref = YoumuMacroGRUNet(4, 4, 4, 4, 8).requires_grad_(False)
        hidden = torch.randn(1, 1, 8)
        bits = torch.tensor([[[1, 5, 0]]], dtype=torch.uint8)
        logits = torch.tensor([[[.6, -.3, 100.]]], requires_grad=True)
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
        self.assertEqual(logits.grad[0, 0, 2].item(), 0.)
        self.assertGreater(actor.delay_head[-1].bias.grad.abs().sum().item(), 0.)
        self.assertEqual(actor.delay_head[-1].bias.grad[1].item(), 0.)


class EpisodeConfigTest(unittest.TestCase):
    @staticmethod
    def args(*flags):
        with patch("sys.argv", ["train_ppo_macro.py", *flags]):
            args = args_for_run()
            args.all_chars = True
            return args

    def test_defense_sparring_samples_every_requested_character(self):
        chars = (0, 2, 3, 5, 6, 7, 9, 13, 14, 17, 18)
        for allowed in ((13,), chars):
            args = self.args('--sparring-ratio', '1', '--opp-chars', ','.join(map(str, allowed)))
            pool = Opponents(args, Path('selfplay.json'))
            sampled = [episode_config(args, pool, seed, 102)['opponent'] for seed in range(128)]
            self.assertEqual({row['type'] for row in sampled}, {'defense-sparring'})
            self.assertEqual({row['oppCharId'] for row in sampled}, set(allowed))

    def test_legacy_seeds_and_v3_deck_overrides(self):
        args = self.args("--lua-prob", "0")
        pool = Opponents(args, Path("selfplay.json"))
        self.assertEqual((args.combo_ratio, args.combo_horizon, args.limit100_bonus, args.combo_drop_penalty),
                         (0., 200, 0., 0.))
        for seed in range(10):
            rng = random.Random(seed)
            legacy = episode_config(args, pool, seed, 91)
            self.assertEqual((legacy["p1DeckId"], legacy["p2DeckId"]), (rng.randrange(4), rng.randrange(4)))
            current = episode_config(args, pool, seed, 102)
            self.assertEqual(current["opponent"], legacy["opponent"])
            self.assertNotIn("p1DeckId", current)
            self.assertNotIn("p2DeckId", current)
            self.assertNotIn("comboPool", current)
        args.lua_prob = 1.
        self.assertEqual(episode_config(args, pool, 7, 91)["p2DeckId"], episode_config(args, pool, 7, 102)["p2DeckId"])
        args.p1_deck = "2"
        self.assertEqual(episode_config(args, pool, 7, 102)["p1Deck"], "2")

    def test_disjoint_reset_intervals_and_dummy(self):
        args = self.args("--combo-pool", "combo.json", "--combo-ratio", ".25", "--combo-horizon", "123",
                         "--limit100-bonus", "7", "--combo-drop-penalty", "2")
        pool = Opponents(args, Path("selfplay.json"))
        args.snapshot_ratio, args.snapshot_pool, pool.snapshot_chars = .5, Path("pressure.json"), (0,)
        kinds = set()
        for seed in range(64):
            draw = random.Random(seed ^ 0x5743).random()
            config = episode_config(args, pool, seed, 102)
            self.assertEqual("snapshotPool" in config, draw < .5)
            self.assertEqual("comboPool" in config, .5 <= draw < .75)
            if "comboPool" in config:
                self.assertEqual(config["opponent"], {"type": "always-tech"})
                self.assertEqual((config["comboHorizon"],config["limit100Bonus"],config["comboDropPenalty"]), (123,7,2))
            kinds.add(("snapshotPool" in config, "comboPool" in config))
        self.assertEqual(len(kinds),3)

    def test_human_opponents_respect_matchups_and_fresh_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            models = []
            for char in (0, 2):
                path = Path(folder) / f"{char}.json"
                path.write_text(json.dumps(dict(arch="gru", featureVersion=2, selfDim=61, envDim=71, delay=0, charId=char)))
                models.append(str(path))
            args = self.args("--human-opp-models", *models, "--human-opp-prob", "1", "--opp-chars", "2")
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
        for flags in (["--specialist-ratio", "nan"], ["--specialist-ratio", ".1"],
                      ["--combo-ratio", ".4", "--combo-pool", "c", "--specialist-ratio", ".7", "--specialist-pool", "s"],
                      ["--punish-bonus", "-1"], ["--tech-catch-bonus", "inf"], ["--specialist-horizon", "65536"],
                      ["--combo-ratio", ".1"], ["--snapshot-ratio", ".8", "--snapshot-pool", "p",
                      "--combo-ratio", ".3", "--combo-pool", "c"], ["--combo-ratio", "nan"],
                      ["--combo-horizon", "65536"], ["--limit100-bonus", "inf"], ["--combo-drop-penalty", "-1"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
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
            self.assertEqual({o["difficulty"] for o in opponents if o["type"] == "lua"},
                             {"normal", "hard", "super", "human"})
            self.assertEqual({o["modelPath"] for o in opponents if o["type"] == "neural"}, {str(anchor.resolve())})
            self.assertTrue(all("p1DeckId" not in m and "p2DeckId" not in m for m in matches))

    def test_interrupt_finishes_current_update_without_periodic_saves(self):
        root = Path(__file__).resolve().parents[1]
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
                run = subprocess.run([sys.executable, "-c", script, sig, "--device", "cpu", "--torch-threads", "1",
                                      "--num-envs", "1", "--envs-per-worker", "1", "--rollout-steps", "1",
                                      "--chunk-len", "1", "--max-frames", "1", "--updates", "2", "--ppo-epochs", "1",
                                      "--out-dir", directory, "--out-tag", "signal", "--checkpoint-interval", "0"],
                                     cwd=root, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True,
                                     encoding="utf-8", timeout=90)
                self.assertEqual(run.returncode, 0, run.stderr)
                out = Path(directory)
                ckpt = torch.load(out / "youmu_signal_resume.pt", map_location="cpu", weights_only=False)
                self.assertEqual(ckpt["update"], 1)
                self.assertEqual({int(v["step"]) for v in ckpt["optimizer"]["state"].values()}, {1})
                report = json.loads((out / "youmu_signal_metrics.json").read_bytes())
                self.assertEqual((len(report["updates"]), report["cleanWorkerShutdown"]), (1, 1))

    def test_resume_with_changed_workers_and_output_tag(self):
        root = Path(__file__).resolve().parents[1]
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
                result = subprocess.run([sys.executable, "-c", script, *map(str, flags)], cwd=root,
                                        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8",
                                        capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-1200:])
                return json.loads(result.stdout.splitlines()[-1])

            suffixes = (".pt", ".json", "_resume.pt", "_metrics.json")
            run("--out-dir", out, "--out-tag", "original", "--device", "cpu", "--torch-threads", "1",
                "--gpu-mem-fraction", ".40", "--num-envs", "6", "--envs-per-worker", "3", "--rollout-steps", "1",
                "--chunk-len", "1", "--max-frames", "1", "--ppo-epochs", "1", "--minibatch-chunks", "16",
                "--updates", "1", "--checkpoint-interval", "1", "--snapshot-interval", "1")
            old_files = {out / f"youmu_original{suffix}": (out / f"youmu_original{suffix}").read_bytes()
                         for suffix in suffixes}
            old_snapshot = out / "youmu_original_pool/snap_u0001.json"
            old_files[old_snapshot] = old_snapshot.read_bytes()
            original = out / "youmu_original_resume.pt"
            old = torch.load(original, map_location="cpu", weights_only=False)

            fork = out / "fork"
            sleeps, timers = run("--resume-ckpt", original, "--out-dir", fork, "--out-tag", "quieter",
                                 "--workers", "1", "--updates", "2", "--snapshot-interval", "0",
                                 "--checkpoint-interval", "0", "--no-pipeline", "--rollout-sleep-ms", "2",
                                 "--process-priority", "below_normal")
            new_path = fork / "youmu_quieter_resume.pt"
            saved = torch.load(new_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["updates"][0], old["updates"][0])
            self.assertEqual(saved["resets_by_env"], [r + 2 for r in old["resets_by_env"][:3]])
            self.assertEqual(saved["pool_snapshots"], [str(old_snapshot.resolve())])
            self.assertTrue(all((fork / f"youmu_quieter{suffix}").is_file() for suffix in suffixes))
            report = json.loads((fork / "youmu_quieter_metrics.json").read_bytes())
            self.assertEqual((report["tag"], report["numEnvs"], report["cleanWorkerShutdown"]), ("quieter", 3, 1))
            latest = report["updates"][-1]
            self.assertEqual((latest["poolSize"], latest["macroSteps"]), (1, 3))
            self.assertEqual(sleeps, [.002] * latest["rolloutInferCalls"])
            self.assertEqual(timers, [True])
            self.assertTrue(all(math.isfinite(latest[k]) for k in ("policyLoss", "valueLoss", "kl")))

            run("--resume-ckpt", new_path, "--out-tag", "expanded", "--num-envs", "9", "--updates", "3",
                "--rollout-sleep-ms", "0", "--snapshot-interval", "1", "--max-snapshots", "1")
            expanded = torch.load(fork / "youmu_expanded_resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(expanded["resets_by_env"],
                             [r + 2 for r in saved["resets_by_env"]] + [max(saved["resets_by_env"]) + 3] * 6)
            self.assertEqual(expanded["pool_snapshots"], ["snap_u0003.json"])
            for path, contents in old_files.items():
                self.assertEqual(path.read_bytes(), contents, str(path))

    def test_resume_two_plus_two_with_all_three_reset_pools(self):
        root = Path(__file__).resolve().parents[1]
        analysis = root / "output/analysis"
        with tempfile.TemporaryDirectory(prefix="youmu-specialist-") as directory:
            cmd = [sys.executable, "ml/train_ppo_macro.py", "--bc-ckpt",
                   "output/ml-models/youmu_bc_top10_high1000_v3.pt", "--device", "cpu",
                   "--num-envs", "3", "--envs-per-worker", "3", "--rollout-steps", "8", "--chunk-len", "4",
                   "--total-updates", "2", "--ppo-epochs", "1", "--minibatch-chunks", "3",
                   "--snapshot-interval", "0", "--checkpoint-interval", "2", "--out-tag", "specialist_smoke", "--out-dir", directory,
                   "--tech-catch-bonus", "1.5", "--punish-bonus", "2", "--sparring-ratio", "1"]
            for flag, name, ratio in [("snapshot", "pressure", ".3"), ("combo", "combo", ".3"),
                                      ("specialist", "specialist", ".4")]:
                cmd.extend([f"--{flag}-pool", str(analysis / f"{name}-train-snapshots-top10.json"),
                            f"--{flag}-ratio", ratio, f"--{flag}-horizon", "3"])
            run = subprocess.run(cmd, cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                                     "PYTHONIOENCODING": "utf-8"},
                                 capture_output=True, encoding="utf-8", timeout=240)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-1000:])
            report = json.loads((Path(directory) / "youmu_specialist_smoke_metrics.json").read_text())
            self.assertEqual(report["cleanWorkerShutdown"], 1)
            self.assertEqual(len(report["updates"]), 2)
            for key in ("snapshotEpisodes", "comboEpisodes", "specialistEpisodes"):
                self.assertGreater(sum(u[key] for u in report["updates"]), 0, key)
            out = Path(directory)
            resume = out / "youmu_specialist_smoke_resume.pt"
            first = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(first["update"], 2)
            run = subprocess.run([*cmd[:2], "--resume-ckpt", str(resume), "--updates", "4"], cwd=root,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
                                      "MKL_NUM_THREADS": "1"}, capture_output=True, encoding="utf-8", timeout=240)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-1000:])
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(saved["update"], 4)
            self.assertEqual(saved["updates"][:2], first["updates"])
            self.assertGreater(min(saved["resets_by_env"]), min(first["resets_by_env"]))
            self.assertGreater(next(iter(saved["optimizer"]["state"].values()))["step"],
                               next(iter(first["optimizer"]["state"].values()))["step"])
            report = json.loads((out / "youmu_specialist_smoke_metrics.json").read_text())
            self.assertEqual(report["updates"], json.loads(json.dumps(saved["updates"])))
            self.assertEqual([u["update"] for u in report["updates"]], [1, 2, 3, 4])
            for row in report["updates"]:
                self.assertTrue(all(math.isfinite(row[k]) for k in ("policyLoss", "valueLoss", "kl", "bcForwardKl")))
            for suffix in ("", "_final"):
                path = out / f"youmu_specialist_smoke{suffix}.json"
                subprocess.run(["node", "--input-type=module", "-e",
                                "import {loadModel} from './ml/policy-runtime.mjs'; await loadModel(process.argv[1]);",
                                str(path)], cwd=root, check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
