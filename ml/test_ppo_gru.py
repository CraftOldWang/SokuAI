import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from train_ppo_gru import parse_args, output_stem, export_policy
from torch import nn


class RivalTests(unittest.TestCase):
    def test_export_character_and_prefix(self):
        checkpoint = dict(
            hidden_dim=2,
            delay=0,
            mask_prev_input=True,
            self_dim=1,
            env_dim=1,
            self_vocab=[0],
            opp_vocab=[0],
            self_mean=[0],
            env_mean=[0],
            self_std=[1],
            env_std=[1],
        )
        for char, key in [(2, "sakuya"), (6, "remilia")]:
            for tag in ["ppo_gru_v1", key + "_ppo_gru_v1"]:
                args = SimpleNamespace(p1_char=char, out_tag=tag, action_repeat=1)
                self.assertEqual(output_stem(args), key + "_ppo_gru_v1")
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / (output_stem(args) + ".json")
                    export_policy(args, checkpoint, nn.Linear(1, 1), path)
                    self.assertEqual(json.loads(path.read_bytes())["charId"], char)

    def test_legacy_defaults(self):
        with patch("sys.argv", ["train"]):
            args = parse_args()
        self.assertEqual((args.p1_char, args.p2_char, args.action_repeat), (5, 5, 2))
        self.assertEqual(output_stem(args), "youmu_ppo_gru_v1")
        self.assertEqual(args.lua_difficulties, [("normal", 1)])
        with patch("sys.argv", ["train", "--scheme1"]):
            self.assertEqual(parse_args().lua_difficulties, [("normal", 1)])
        with patch("sys.argv", ["train", "--scheme1", "--p2-char", "5"]):
            self.assertEqual(len(parse_args().lua_difficulties), 4)
