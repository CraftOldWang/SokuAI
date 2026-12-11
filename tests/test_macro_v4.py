import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from train_bc_macro import (
    CARD_EMBED_VOCAB,
    DELAYS,
    HAND_SLOTS,
    MACROS,
    MACRO_V4_ENV_DIM,
    MACRO_V4_SCHEMA,
    MACRO_V4_SELF_DIM,
    Dataset,
)
from train_ppo_gru import SingleFrameBatch
from train_ppo_macro import MacroFrameBatch, Opponents, args_for_run, rollout_inference_target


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
        path = ROOT / "output/ml-models/youmu_ppo_macro_v4_1_resume.pt"
        if not path.is_file():
            self.skipTest("V4.1 training checkpoint is unavailable")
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
