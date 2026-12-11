import hashlib
import json

import numpy as np
import pytest
import torch

from normal_human_aux import NormalHumanAux, normal_aux_feature_digest
from train_ppo_macro import YoumuMacroGRUNet, args_for_run
from train_bc_macro import GENERIC_MACRO_V3_SCHEMA


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(folder, illegal=False):
    meta = dict(
        char_id=0,
        macro_schema=GENERIC_MACRO_V3_SCHEMA,
        self_dim=2,
        env_dim=3,
        hand_slots=5,
        card_vocab_size=257,
        self_mean=[0, 0],
        self_std=[1, 1],
        env_mean=[0, 0, 0],
        env_std=[1, 1, 1],
        self_vocab={300: 1},
        opp_vocab={301: 1},
    )
    own = np.zeros((2, 3, 2), dtype="f4")
    env = np.zeros((2, 3, 3), dtype="f4")
    acts = np.zeros((2, 3), dtype="i2")
    cards = np.zeros((2, 3, 5), dtype="u2")
    mask = np.zeros((2, 55), dtype="u1")
    mask[:, [0, 28]] = 1
    windows = folder / "windows.npz"
    np.savez(
        windows,
        own=own,
        env=env,
        selfAct=acts,
        oppAct=acts,
        selfCards=cards,
        oppCards=cards,
        macroMask=mask,
        macro=np.array([45 if illegal else 28, 28]),
        delay=np.array([1, 1]),
        delayBits=np.array([3, 3]),
    )
    manifest = dict(
        format="normal-human-aux/v1",
        charId=0,
        split="train",
        heldOutOverlap=0,
        censusOverlap=0,
        devOverlap=0,
        ackOverlap=0,
        evaluationOverlap=0,
        windowsSha256=sha(windows),
        featuresSha256=normal_aux_feature_digest(meta),
        sourceBcSha256="0" * 64,
    )
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf8")
    return meta, path, manifest


def test_aux_loss_masked_last_step_conditional_delay_and_actor_gradients(tmp_path):
    meta, path, _ = artifact(tmp_path)
    aux = NormalHumanAux(tmp_path, sha(path), meta, 4, 0.25)
    model = YoumuMacroGRUNet(2, 3, 2, 2, 8, macro_schema=GENERIC_MACRO_V3_SCHEMA)
    with torch.no_grad():
        model.macro_head.weight.zero_()
        model.macro_head.bias.zero_()
        model.delay_head[-1].weight.zero_()
        model.delay_head[-1].bias.zero_()
    loss = aux.loss(model, torch.arange(6), None)
    assert loss.item() == pytest.approx(1.25 * np.log(2), abs=1e-6)
    loss.backward()
    assert model.macro_head.bias.grad[28] == pytest.approx(-0.5)
    assert model.macro_head.bias.grad[39] == 0
    assert model.delay_head[-1].bias.grad[1] == pytest.approx(-0.125)
    assert model.delay_head[-1].bias.grad[2] == 0
    stats = aux.update_stats()
    assert stats["samples"] == stats["timedChoices"] == 4 and stats["minibatches"] == 1
    assert stats["macroCE"] == pytest.approx(np.log(2))


def test_aux_checks_provenance_weights_and_masks(tmp_path):
    meta, path, manifest = artifact(tmp_path)
    with pytest.raises(ValueError, match="manifest digest"):
        NormalHumanAux(tmp_path, "1" * 64, meta, 4, 0.0)
    for k, value in (("devOverlap", 1), ("featuresSha256", "0" * 64), ("windowsSha256", "1" * 64)):
        path.write_text(json.dumps({**manifest, k: value}), encoding="utf8")
        with pytest.raises(ValueError):
            NormalHumanAux(tmp_path, sha(path), meta, 4, 0.0)
    meta, path, _ = artifact(tmp_path, illegal=True)
    with pytest.raises(ValueError, match="Illegal"):
        NormalHumanAux(tmp_path, sha(path), meta, 4, 0.0)
    assert args_for_run([]).normal_aux_coef == 0
    flags = [
        "--normal-aux-coef",
        ".10",
        "--normal-aux-data",
        str(tmp_path),
        "--normal-aux-sha256",
        sha(path),
    ]
    with pytest.raises(SystemExit):
        args_for_run(flags)
    args = args_for_run(["--reward-profile", "rival_normal_v3_3", *flags])
    assert args.normal_aux_coef == 0.10 and args.normal_aux_delay_coef == 0.25
