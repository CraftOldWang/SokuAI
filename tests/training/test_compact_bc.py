"""Compact macro columns and compatible projectile projections."""

import json
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ml.datasets import BCDataset
from ml.networks import Policy, StateEncoder, export_weights, load_checkpoint, save_checkpoint
from ml.networks.policy import MACROS
from ml.train import bc
from ml.train.recipes import load_recipe

BLOCKS = load_recipe(Path("ml/train/recipes/youmu_bc_route2.json")).blockIds


def test_compact_export(tmp_path: Path) -> None:
    source = tmp_path / "replays"
    source.mkdir()
    replay = bytearray(43 + 4 * 200)
    struct.pack_into("<I", replay, 0, 210)
    replay[10:13] = bytes([0, 1, 3])
    replay[14] = 5
    replay[33] = 14
    struct.pack_into("<II", replay, 35, 7, 400)
    (source / "idle.rep").write_bytes(replay)

    def export(name: str, *options: str) -> BCDataset:
        folder = tmp_path / name
        result = subprocess.run(
            [
                "node",
                "ml/datasets/export-macro-dataset.ts",
                "--v5",
                "--replays",
                str(source),
                "--out",
                str(folder),
                "--player-filter",
                "any",
                "--basic-hold-cadence",
                "4",
                *options,
            ],
            check=False,
            capture_output=True,
        )
        # One idle replay intentionally leaves many constant columns.
        assert result.returncode == 1 and b"health gate" in result.stderr, result.stderr
        return BCDataset.load(folder, basic_hold_cadence=4)

    full = export("full")
    flags = ("--skip-legacy-v5", "--dense-dtype", "f16")
    small = export("small", *flags)
    static = export("static", *flags, "--planner", "static")
    folder = tmp_path / "small"
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["legacyV5"] is False and meta["denseFile"] == "dense.f16"
    assert meta["denseDtype"] == "f16" and meta["planner"] == "forecast"
    assert json.loads((tmp_path / "static/meta.json").read_text())["planner"] == "static"
    for name in (
        "self.f32",
        "env.f32",
        "acts.i16",
        "self_card_ids.bin",
        "opp_card_ids.bin",
        "dense.f32",
    ):
        assert (tmp_path / "full" / name).exists() and not (folder / name).exists()
    assert small.dense.dtype == static.dense.dtype == torch.float16
    assert (full.dense - small.dense.float()).abs().max() < 1e-2
    assert torch.equal(full.macro, small.macro) and len(static) > 0
    assert small.block_ids
    encoder = StateEncoder(small.block_ids)
    encoder.fit_dense(small.dense)
    assert torch.equal(
        encoder.denseMean,
        torch.std_mean(small.dense.float()[:, : encoder.layout.dense_dim], dim=0, correction=0)[1],
    )
    with (folder / "dense.f16").open("r+b") as file:
        first = file.read(1)
        file.seek(0)
        file.write(bytes([first[0] ^ 1]))
    with pytest.raises(ValueError, match="hash mismatch"):
        BCDataset.load(folder, basic_hold_cadence=4)


def test_owner_projection(tmp_path: Path) -> None:
    torch.manual_seed(7)
    legacy = StateEncoder(BLOCKS, 16)
    model = Policy(StateEncoder(BLOCKS, 16, omit_projectile_owner_emb=True))
    enc = model.encoder
    assert legacy.enc[0].in_features == 775 and enc.enc[0].in_features == 647
    assert legacy.layout == enc.layout and "owner_emb" not in enc.embeddings
    with pytest.raises(ValueError, match="omitProjectileOwnerEmb"):
        StateEncoder(("projectile-threats",), omit_projectile_owner_emb=True)
    save_checkpoint(model, tmp_path / "model.pt")
    restored = load_checkpoint(tmp_path / "model.pt")
    actor = tmp_path / "actor.json"
    export_weights(restored, actor)
    recipe = json.loads(actor.read_text())["recipe"]
    assert recipe["omitProjectileOwnerEmb"] is True
    assert len(recipe["embeddings"]) == enc.layout.token_dim - 16
    dense = torch.randn(1, enc.layout.dense_dim + enc.layout.capacity)
    dense[:, enc.layout.dense_dim :] = 1
    tokens = torch.arange(1, enc.layout.token_dim + 1).view(1, -1)
    owner = legacy.token_offsets[
        next(i for i, g in enumerate(legacy.groups) if g.name == "owner_emb")
    ]
    tokens[:, owner : owner + 16] = 1
    result = model.infer(dense, tokens)
    tokens[:, owner : owner + 16] = 2
    assert torch.equal(result.macro_logits, restored.infer(dense, tokens).macro_logits)
    delay = model.delay_head(enc.out_ln(result.hidden), torch.tensor([28]))
    script = """
    import {loadMacroModel} from './agents/neural/loader.ts';
    import assert from 'node:assert/strict';
    import {prepareLinear8} from './agents/neural/linear-simd.ts';
    assert(prepareLinear8(new Float32Array(8*647), new Float32Array(8), 647));
    const [dense, tokens] = JSON.parse(process.argv[2]);
    const results = [];
    for (const mode of ['0', '1']) {
      process.env.SOKU_WASM_SIMD = mode;
      const net = await loadMacroModel(process.argv[1]);
      const d = net.options.layout.denseDim;
      const r = net.infer({dense: Float32Array.from(dense.slice(0,d)),
        validityMask: Uint8Array.from(dense.slice(d)), tokens: Int32Array.from(tokens)});
      results.push([[...r.macroLogits], [...r.delayLogits(28)]]);
    }
    assert.deepEqual(results[0], results[1]);
    console.log(JSON.stringify(results[0]));
    """
    inputs = json.dumps([dense[0].tolist(), tokens[0].tolist()])
    rows = json.loads(
        subprocess.check_output(["node", "--input-type=module", "-e", script, str(actor), inputs])
    )
    for actual, expected in zip(rows, (result.macro_logits, delay)):
        torch.testing.assert_close(torch.tensor(actual), expected[0], rtol=0, atol=1e-5)


def test_threats_only_training_gate(tmp_path: Path) -> None:
    blocks = tuple(b for b in BLOCKS if b != "projectiles")
    recipe = replace(
        load_recipe(Path("ml/train/recipes/youmu_bc_route2.json")),
        blockIds=blocks,
        hiddenDim=8,
        device="cpu",
        updates=1,
        bcLanes=2,
        bcWindowSteps=64,
        bcStatefulWindows=True,
    )
    model = Policy(StateEncoder(blocks, 8, recipe.recurrentSemantics))
    layout = model.encoder.layout
    assert len(blocks) == 10 and model.encoder.enc[0].in_features == 567
    with torch.no_grad():
        model.get_parameter("macro_head.weight").zero_()
        model.get_parameter("macro_head.bias")[28] = 10
        model.get_parameter("delay_head.layers.2.weight").zero_()
        model.get_parameter("delay_head.layers.2.bias")[1] = 10
    n = 128
    dense = torch.zeros(n, layout.dense_dim + layout.capacity, dtype=torch.float16)
    start = sum(d * (s or 1) for d, _, s in layout.entries[: blocks.index("projectile-threats")])
    dense[::2, start] = 1
    mask = torch.zeros(n, MACROS, dtype=torch.uint8)
    mask[:, [0, 28]] = 1
    data = BCDataset(
        dense,
        torch.zeros(n, layout.token_dim, dtype=torch.long),
        torch.full((n,), 28),
        torch.ones(n, dtype=torch.long),
        torch.ones(n),
        macro_mask=mask,
        delay_mask=mask * 3,
        block_ids=blocks,
        basic_hold_cadence=recipe.basicHoldCadence,
        episode_start=torch.arange(n) % 64 == 0,
    )
    bc.train(recipe, tmp_path, data, model=model, val=data)
    assert json.loads((tmp_path / "bc_health.json").read_text())["gatePassed"]
