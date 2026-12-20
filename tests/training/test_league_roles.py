import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from ml.datasets import BCDataset
from ml.networks import Policy, StateEncoder, export_weights, load_checkpoint
from ml.networks.policy import MACROS
from ml.rollout import SubprocessWorkerPool
from ml.sampling import EpisodeSpec
from ml.train.bc.trainer import train
from ml.train.online import WORKER_SCRIPT, online_curriculum
from ml.train.recipes import parse_recipe, starter


@pytest.mark.parametrize("hold", [1, 4])
def test_generic_bc_checkpoint_identity_and_js_logits(tmp_path: Path, hold: int):
    recipe = replace(
        starter("bc"),
        blockIds=("self", "actions"),
        hiddenDim=8,
        macroMode="generic",
        charId=13,
        holdCadence=hold,
        device="cpu",
    )
    mask = torch.ones(5, MACROS, dtype=torch.uint8)
    data = BCDataset(
        torch.randn(5, 29),
        torch.ones(5, 2, dtype=torch.long),
        torch.tensor([0, 1, 3, 46, 52]),
        torch.zeros(5, dtype=torch.long),
        torch.ones(5),
        macro_mask=mask,
        delay_mask=mask,
        macro_mode="generic",
        char_id=13,
        hold_cadence=hold,
    )
    net = train(recipe, tmp_path, data)
    saved = load_checkpoint(tmp_path / "checkpoint.pt")
    assert saved.hold_cadence == net.hold_cadence == hold
    with pytest.raises(ValueError, match="holdCadence"):
        train(recipe, tmp_path / "bad-hold", replace(data, hold_cadence=5 - hold))
    assert net.char_id == saved.char_id == 13 and net.macro_mode == saved.macro_mode == "generic"
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(
            tmp_path / "checkpoint.pt",
            Policy(StateEncoder(recipe.blockIds, 8), char_id=1, macro_mode="generic"),
        )
    with pytest.raises(ValueError, match="charId"):
        train(recipe, tmp_path / "bad", replace(data, char_id=1))
    js = """
    import {loadMacroModel} from './agents/neural/loader.ts';
    const net=await loadMacroModel(process.argv[1]);
    if ((net.options.holdCadence??4)!==Number(process.argv[3])) throw Error('Wrong hold cadence');
    const logits=net.infer({dense:JSON.parse(process.argv[2]),tokens:[1,1],validityMask:[]});
    console.log(JSON.stringify([net.options.charId,Array.from(logits.macroLogits),Array.from(logits.delayLogits(46))]));
    """
    row = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                js,
                str(tmp_path / "actor.json"),
                json.dumps(data.dense[0].tolist()),
                str(hold),
            ]
        )
    )
    expected = net(data.dense[:1], data.tokens[:1], macro=torch.tensor([46]))
    assert row[0] == 13
    for ref, actual in zip([expected.macro_logits[0], expected.delay_logits[0]], row[1:]):
        torch.testing.assert_close(ref, torch.tensor(actual), rtol=2e-5, atol=2e-5)


def test_invalid_role_combinations():
    raw = json.loads(json.dumps(asdict(starter("bc"))))
    for keys in [
        {"charId": True},
        {"charId": 1},
        {"charId": 20, "macroMode": "generic"},
        {"macroMode": "generic", "holdCadence": True},
        {"macroMode": "unknown"},
    ]:
        with pytest.raises(ValueError):
            parse_recipe({**raw, **keys})


@pytest.mark.parametrize("player,rival", [(1, 5), (5, 13), (13, 1), (4, 19), (5, 5)])
def test_worker_handles_generic_on_either_side(tmp_path: Path, player: int, rival: int):
    blocks = ("self", "environment", "actions", "macro-context")
    source = tmp_path / "actor.json"
    policy = Policy(
        StateEncoder(blocks, 8), char_id=rival, macro_mode="generic" if rival != 5 else "youmu"
    )
    export_weights(policy, source)
    name = "neural:" + str(source)
    recipe = replace(
        starter("ppo"),
        charId=player,
        macroMode="generic" if player != 5 else "youmu",
        opponentMix={name: 1.0},
        workers=1,
        lookaheadBlockSize=2,
        blockIds=blocks,
        opponentPlannerMode="static",
        youmuPlannerMode="static",
    )
    curriculum, args = online_curriculum(recipe)
    assert curriculum.characters[str(source)] == rival
    with SubprocessWorkerPool(
        1, policy.encoder.layout, worker_script=WORKER_SCRIPT, worker_args=args, horizon=128
    ) as pool:
        client = pool.clients[0]
        obs = client.reset({0: EpisodeSpec(413, name)})[0]
        assert obs.dense[29 + 17 + rival] == 1
        for _ in range(10):
            assert obs.macro_mask[0]
            obs = client.step([(0, 0, 0)])[0].observation
