"""相同 BC 起点时，主动作实验只改变 PPO 掩码，组间不覆盖。"""

import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

from ml.train.recipes import starter
from tools import mask_pair


@pytest.mark.parametrize("initial", [None, "open", "legal"])
def test_controlled_primary_filter_arms(tmp_path, monkeypatch, initial):
    args = ["mask_pair", "ppo", "--root", str(tmp_path), "--recipe", "start.json", "--seed", "302"]
    if initial:
        args.extend(["--bc-arm", initial])
    monkeypatch.setattr(sys, "argv", args)
    train = Mock()
    verify = Mock()
    monkeypatch.setattr(mask_pair, "train_stage", train)
    monkeypatch.setattr(mask_pair, "verify_frozen", verify)
    ppo = replace(starter("ppo"), cycleHead=True, youmuPlannerMode="static")
    bc = replace(starter("bc"), cycleHead=True)

    def load(file):
        if file.name == "start.json":
            return ppo
        return replace(bc, unmaskPrimary=file.parent.parent.name == "open")

    monkeypatch.setattr(mask_pair, "load_recipe", load)
    mask_pair.main()
    assert train.call_count == verify.call_count == 2
    for i, arm in enumerate(("open", "legal")):
        source = initial or arm
        folder = tmp_path / source / "bc"
        assert verify.call_args_list[i].args == (folder,)
        plan, out, _ = train.call_args_list[i].args
        assert plan.unmaskPrimary == (arm == "open")
        assert plan.initWeights == str(folder / "checkpoint.pt")
        suffix = "" if source == arm else "-from-" + source
        assert out == tmp_path / arm / ("ppo-302" + suffix)

    if initial:
        assert (
            replace(train.call_args_list[0].args[0], unmaskPrimary=False)
            == (train.call_args_list[1].args[0])
        )
