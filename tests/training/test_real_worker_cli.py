"""用常驻 Node 工作进程、真实回放导出器和训练命令验证跨语言链路。"""

import json
import math
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest
import torch

from dashboard.render import render_dashboard
from ml.datasets import BCDataset
from ml.networks import (
    Policy,
    StateEncoder,
    create_layout,
    export_weights,
    load_checkpoint,
    save_checkpoint,
)
from ml.rollout import SubprocessWorkerPool
from ml.rollout.transport import PROTOCOL
from ml.sampling import EpisodeSpec
from ml.train.cli import main
from ml.train.online import WORKER_SCRIPT
from ml.train.recipes import load_recipe, starter


def cli(algorithm: str, out: Path, *options: str, variant: str = "v1") -> list[str]:
    return [
        "--recipe",
        f"ml/train/recipes/youmu_{algorithm}_{variant}.json",
        "--out",
        str(out),
        "--override",
        "device=cpu",
        "--override",
        "hiddenDim=8",
        "--override",
        "stepsPerUpdate=2",
        "--override",
        "epochs=1",
        *options,
    ]


@pytest.mark.parametrize(
    "route2, static",
    [(False, False), (True, False), (True, True)],
    ids=["compact", "route2", "route2-static-youmu"],
)
def test_two_persistent_workers(tmp_path: Path, route2: bool, static: bool) -> None:
    """验证常驻进程按新版协议返回两路战斗帧。"""
    assert PROTOCOL.schemaVersion == 8
    ids = (
        load_recipe(Path("ml/train/recipes/youmu_bc_route2.json")).blockIds
        if route2
        else ("self", "actions", "projectiles")
    )
    layout = create_layout(ids)
    path = tmp_path / "对手.json"
    export_weights(Policy(StateEncoder(layout.block_ids, 8)), path)
    with SubprocessWorkerPool(
        2,
        layout,
        worker_script=WORKER_SCRIPT,
        worker_args=[
            "--deck-policy",
            "mainstream",
            *(["--youmu-planner-mode", "static"] if static else []),
        ],
        horizon=2,
        gamma=0.9,
    ) as pool:
        processes = [t.process for t in pool.transports]
        assert processes[0].pid != processes[1].pid
        for i, client in enumerate(pool.clients):
            obs = client.reset({7: EpisodeSpec(i, "lua", "easy"), 8: EpisodeSpec(10, "scripted")})
            first = obs[7]
            assert first.round_start and not first.forced and len(first.validity) == 16
            assert len(first.dense) == layout.dense_dim and len(first.tokens) == layout.token_dim
            if route2:
                assert first.dense[-18:] == (0.0,) * 16 + (-1.0, 0.0)
            assert len(first.macro_mask) == len(first.delay_mask) == 55
            assert set(first.macro_mask) == {0, 1}
            assert first.macro_mask[1] and first.delay_mask[1] & 1
            assert max(first.delay_mask) < 65536
            assert client.reset({8: EpisodeSpec(12, str(path))})[8].round_start
            pool.submit(i, [(7, 1, 0), (8, 1, 0)])
        for i in (1, 0):
            first_step = pool.receive(i)
            assert all(r.duration_frames == 1 and not r.truncated for r in first_step)
            pool.submit(i, [(7, 1, 0), (8, 1, 0)])
        for i in (1, 0):
            rows = pool.receive(i)
            assert [r.env_id for r in rows] == [7, 8]
            for r in rows:
                assert r.duration_frames == 1 and r.discount == pytest.approx(0.9)
                assert r.outcome == "timeout"
                assert r.truncated and r.final_obs and r.observation.round_start
                assert not r.final_obs.round_start
                assert len(r.observation.macro_mask) == 55
                if route2:
                    features = r.final_obs.dense[-18:]
                    assert all(value in (0.0, 1.0) for value in (*features[:16], features[17]))
                    assert -1 <= features[16] <= 1
            stats = pool.clients[i].telemetry
            assert stats and stats.episodes_completed == 2 and stats.sim_ms > 0
            assert stats.fighting_frames == 2
    assert all(p.poll() == 0 for p in processes)


@pytest.mark.parametrize("planner_mode", ["forecast", "static"])
def test_frozen_generic_worker(tmp_path: Path, planner_mode: str) -> None:
    """旧版通用对手按角色开局，复用文件时两局记忆独立，学习方仍用配方布局。"""
    path = tmp_path / "rival.json"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            "import { recurrentFixture } from './tests/helpers/policy-fixtures.mjs';"
            "import { writeFileSync } from 'node:fs';"
            "const m = recurrentFixture({cards:true, charId:0});"
            "m.skipForcedObservation=true; writeFileSync(process.argv[1],JSON.stringify(m));",
            str(path),
        ],
        check=True,
    )
    with SubprocessWorkerPool(
        1,
        create_layout(("self", "actions")),
        worker_script=WORKER_SCRIPT,
        worker_args=["--deck-policy", "mainstream", "--opponent-planner-mode", planner_mode],
        horizon=500,
        gamma=0.997,
    ) as pool:
        worker = pool.clients[0]
        spec = EpisodeSpec(7, "neural:" + str(path))
        obs = worker.reset({1: spec, 2: EpisodeSpec(7, "neural", str(path))})
        assert obs[1] == obs[2]
        first = [worker.step([(1, 0, 0)])[0].observation for _ in range(6)]
        assert first == [worker.step([(2, 0, 0)])[0].observation for _ in range(6)]


def test_ppo_cli_resume_and_dashboard(tmp_path: Path) -> None:
    """核对单步 PPO 更新后的诊断、续训计数及看板曲线。"""
    args = cli(
        "ppo",
        tmp_path,
        "--override",
        "envsPerWorker=1",
        "--override",
        'opponentMix={"lua":1}',
        "--override",
        "saveEvery=2",
        "--override",
        "klCoef=0.1",
    )
    start = perf_counter()
    subprocess.run(
        [sys.executable, "-m", "ml.train.cli", *args, "--override", "updates=2"],
        check=True,
        timeout=45,
    )
    print(f"PPO CLI including Python startup: {perf_counter() - start:.3f}s")
    checkpoint = tmp_path / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["step"] == 2 and saved["optimizer"]["state"]
    assert json.loads((tmp_path / "recipe.snapshot.json").read_text())["updates"] == 2
    assert json.loads((tmp_path / "actor.json").read_text())["arch"] == "gru_macro"
    # 单独测量已加载 PyTorch 的入口，包括创建、握手与回收两个真实进程。
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], foreach=False)
    start = perf_counter()
    main(
        [
            *args,
            "--resume",
            str(checkpoint),
            "--override",
            "updates=2",
            "--override",
            "learningRate=0.0001",
        ]
    )
    elapsed = perf_counter() - start
    print(f"Two PPO updates including worker lifecycle: {elapsed:.3f}s")
    assert elapsed < 5
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert all(group["lr"] == 0.0001 for group in resumed["optimizer"]["param_groups"])
    assert resumed["step"] == 4 and all(
        state["step"] == 4 for state in resumed["optimizer"]["state"].values()
    )
    for name, param in saved["anchor"].items():
        torch.testing.assert_close(resumed["anchor"][name], param)
    journal = tmp_path / "updates.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    assert [row["metrics"]["optimizer_steps"] for row in rows] == [1, 2, 3, 4]
    for row in rows:
        metrics = row["metrics"]
        assert metrics["approx_kl"] > 0 and metrics["fighting_frames"] > 0
        assert all(
            math.isfinite(metrics[key])
            for key in (
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "kl",
                "win_rate",
                "mean_reward",
                "fps",
                "rollout_ms",
                "worker_sim_ms",
                "train_cuda_ms",
            )
        )
        assert metrics["worker_sim_ms"] > 0 and metrics["fps"] > 0
        assert metrics["rollout.fps"] == metrics["fps"] > metrics["train.total_fps"] > 0
        assert 1 <= metrics["rollout.worker_imbalance_ratio"] <= 2
        assert metrics["worker.advance_ms"] > 0 and metrics["worker.p1_plan_ms"] > 0
        assert metrics["worker.opp_plan_ms"] > 0 and metrics["worker.opp_infer_ms"] == 0
    events = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    for key in (
        "rollout.fps",
        "train.total_fps",
        "rollout.worker_imbalance_ratio",
        "worker.advance_ms",
        "worker.p1_plan_ms",
        "worker.opp_plan_ms",
        "worker.opp_infer_ms",
        "train.cuda_ms",
    ):
        assert [e["value"] for e in events if e["name"] == key] == [
            row["metrics"][key] for row in rows
        ]
    assert rows[1]["metrics"]["kl"] > 0
    assert "rollout.worker_sim_ms" in (tmp_path / "metrics.jsonl").read_text()
    page = render_dashboard("ppo", tmp_path, journal)
    assert '"update": 4' in page
    script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
    data = page.split('id="chart-data"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]
    code = (
        "const palette ="
        + script
        + "\nconst rows = JSON.parse(require('fs').readFileSync(0)).updates;"
        "console.log(JSON.stringify(Object.fromEntries(chartConfigs(rows,{},'gru_macro')"
        ".flatMap(c=>c.series.map(s=>[s.key,valueAt(rows.at(-1),s)])))));"
    )
    curves = json.loads(
        subprocess.check_output(["node", "-e", code], input=data, text=True, encoding="utf8")
    )
    for key in (
        "optimizer_steps",
        "grad_norm_pre_clip",
        "grad_norm_pre_clip_max",
        "grad_clip_fraction",
        "grad_norm_encoder",
        "grad_norm_macro",
        "grad_norm_delay",
        "grad_norm_value",
        "explained_variance",
        "approx_kl",
        "clip_fraction",
        "damage_dealt_per_1k",
        "damage_taken_per_1k",
    ):
        assert curves[key] == pytest.approx(
            rows[-1]["metrics"][key] * (100 if key.endswith("fraction") else 1)
        )


def test_track2_separate_critic_cli(tmp_path: Path) -> None:
    recipe = load_recipe(Path("ml/train/recipes/youmu_ppo_track2.json"))
    checkpoint = tmp_path / "bc.pt"
    save_checkpoint(
        Policy(StateEncoder(recipe.blockIds, 8, recipe.recurrentSemantics)),
        checkpoint,
        algorithm="bc",
    )
    rival = tmp_path / "p7.json"
    export_weights(Policy(StateEncoder(starter("bc").blockIds, 8)), rival)
    out = tmp_path / "track2"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.train.cli",
            *cli(
                "ppo",
                out,
                "--init-weights",
                str(checkpoint),
                "--override",
                "allowFailedBcGate=true",
                "--override",
                "snapshotPoolPath=",
                "--override",
                "snapshotPoolSha256=",
                "--override",
                'opponentMix={"frozen":1}',
                "--override",
                "frozenOpponents=" + json.dumps([str(rival)]),
                "--override",
                "workers=2",
                "--override",
                "envsPerWorker=1",
                "--override",
                "stepsPerUpdate=3",
                "--override",
                "horizonFrames=2",
                "--override",
                "updates=2",
                variant="track2",
            ),
        ],
        check=True,
        timeout=45,
    )
    rows = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    for row in rows:
        metrics = row["metrics"]
        for key in (
            "grad_norm_actor_pre_clip",
            "grad_norm_critic_pre_clip",
            "actor_clip_fraction",
            "critic_clip_fraction",
            "actor_update_norm",
            "critic_update_norm",
            "critic_rollout_ms",
            "update_wall_ms",
        ):
            assert math.isfinite(metrics[key]) and metrics[key] >= 0
        assert metrics["critic_rollout_ms"] > 0 and metrics["update_wall_ms"] > 0
        assert metrics["worker.opp_infer_ms"] > 0

    saved = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert saved["critic_mode"] == "separate"
    assert any(name.startswith("critic_encoder.") for name in saved["weights"])
    actor = out / "actor.json"
    exported = json.loads(actor.read_text())
    assert exported["recipe"]["blockIds"] == list(recipe.blockIds)
    assert "critic_mode" not in exported
    assert not any(
        name.startswith(("critic_encoder.", "value_head.")) for name in exported["weights"]
    )
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            (
                "import {loadMacroModel} from './agents/neural/loader.ts'; "
                "await loadMacroModel(process.argv[1]);"
            ),
            str(actor),
        ],
        check=True,
        timeout=30,
    )


def test_replay_export_bc_and_grpo(tmp_path: Path) -> None:
    torch.manual_seed(17)
    route2 = load_recipe(Path("ml/train/recipes/youmu_bc_route2.json"))
    blocks = (
        "self",
        "actions",
        "projectiles",
        "environment",
        "myon",
        "cards",
        *route2.blockIds[6:],
    )
    actor = tmp_path / "input.json"
    export_weights(Policy(StateEncoder(starter("bc").blockIds, 8)), actor)
    root, dataset, out = tmp_path / "replays", tmp_path / "dataset", tmp_path / "bc"
    for seed in (3, 7):
        subprocess.run(
            [
                "node",
                "tools/export-replay.ts",
                "--model",
                str(actor),
                "--p2-model",
                str(actor),
                "--max-frames",
                "100",
                "--seed",
                str(seed),
                "--verify",
                "--no-copy-to-game",
                "--out",
                str(root / str(seed) / "match.rep"),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
    exported = subprocess.run(
        [
            "node",
            "ml/datasets/export-macro-dataset.ts",
            "--workers",
            "1",
            "--replays",
            str(root),
            "--out",
            str(dataset),
            "--player-filter",
            "any",
            "--schema",
            "v2",
            "--blocks",
            ",".join(blocks),
        ],
        capture_output=True,
        timeout=45,
    )
    # Two 100-frame fixtures have constant core columns. The exporter keeps the
    # audited files for inspection and returns failure for this tiny sample.
    assert exported.returncode == 1 and b"health gate #1 failed" in exported.stderr
    health = json.loads((dataset / "health.json").read_text())
    assert not health["passed"] and health["checks"]["unexpected_constant_columns"]["value"]
    assert health["invalid_token_count"] == health["raw_nonfinite_before_sanitization"] == 0
    all_rows = BCDataset.load(dataset, block_ids=route2.blockIds)
    train = BCDataset.load(dataset, split="train", block_ids=starter("bc").blockIds)
    val = BCDataset.load(dataset, split="val")
    assert len(all_rows) == len(train) + len(val)
    assert train.weights.sum() and val.weights.sum()
    route2_layout = create_layout(route2.blockIds)
    assert all_rows.dense.shape[1] == route2_layout.dense_dim + route2_layout.capacity
    new_features = all_rows.dense[:, route2_layout.dense_dim - 18 : route2_layout.dense_dim]
    assert torch.isfinite(new_features).all() and new_features.abs().max() <= 1
    layout = create_layout(starter("bc").blockIds)
    assert train.dense.shape[1] == layout.dense_dim + layout.capacity
    assert train.tokens.shape[1] == layout.token_dim
    assert train.round_index is not None and train.frame_index is not None
    assert train.frame_index.max() > train.frame_index.min()
    assert train.macro_mask is not None and train.delay_mask is not None
    assert train.macro_mask.shape == train.delay_mask.shape == (len(train), 55)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.train.cli",
            *cli(
                "bc",
                out,
                "--quiet",
                "--override",
                f"datasetPath={dataset}",
                "--override",
                "workers=9",
            ),
        ],
        check=True,
        capture_output=True,
        timeout=45,
    )
    assert not result.stdout
    recipe = json.loads((out / "recipe.snapshot.json").read_text())
    assert recipe["workers"] == 4 and recipe["quietCooldownMs"] == 150
    metrics = json.loads((out / "report.json").read_text())["metrics"]
    assert math.isfinite(metrics["val_loss"]) and 0 <= metrics["val_macro_acc"] <= 1
    bc = load_checkpoint(out / "checkpoint.pt")
    grouped = tmp_path / "grpo"
    main(
        cli(
            "grpo",
            grouped,
            "--init-weights",
            str(out / "checkpoint.pt"),
            "--override",
            "workers=1",
            "--override",
            "groupSize=2",
            "--override",
            "klCoef=0.1",
            "--override",
            'opponentMix={"neural":1}',
            "--override",
            "frozenOpponents=" + json.dumps([str(out / "actor.json")]),
        )
    )
    policy = load_checkpoint(grouped / "checkpoint.pt")
    torch.testing.assert_close(bc.value_head.weight, policy.value_head.weight)
    ties = json.loads((grouped / "report.json").read_text())["metrics"]["tie_rate"]
    assert isinstance(bc.macro_head.weight, torch.Tensor)
    assert isinstance(policy.macro_head.weight, torch.Tensor)
    assert torch.equal(bc.macro_head.weight, policy.macro_head.weight) == (ties == 1)


def test_online_sources_and_non_mirror_resets(tmp_path: Path) -> None:
    import hashlib
    from dataclasses import replace

    from ml.train.online import online_curriculum

    path = tmp_path / "mixed.json"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
        import {loadMatchData,startMatch} from './battle/engine.ts';
        import {packSnapshot,poolFormat,sourceTypes} from './scenarios/snapshots/index.ts';
        import {writeFileSync} from 'node:fs';
        const data = await loadMatchData(5,6);
        const snapshots = [0,1].flatMap(side=>sourceTypes.map((sourceType,i)=>{
          const state=startMatch(data,side?6:5,31,14,side?5:6);
          state.players[side].hp=1000*(i+1);
          return packSnapshot({side,opponent:6,sourceType,replay:'sample',set:1,category:'mid_guard',
            frame:state.frame,round:state.currentRound},state);
        }));
        writeFileSync(process.argv[1],JSON.stringify({format:poolFormat,snapshots}));
    """,
            str(path),
        ],
        check=True,
    )
    sequences = []
    for i, source in enumerate(("human_replay", "synthetic_drill", "self_play")):
        recipe = replace(
            starter("ppo"),
            snapshotPoolPath=str(path),
            freshStartRatio=0,
            sourceType=source,
            snapshotPoolSha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            opponentMix={"scripted": 1},
        )
        curriculum, args = online_curriculum(recipe)
        episodes = curriculum.schedule(32).take(32)
        assert episodes == online_curriculum(recipe)[0].schedule(32).take(32)
        anchors = tuple(e.anchor for e in episodes)
        assert set(anchors) == {str(i), str(i + 3)}
        sequences.append(anchors)
        with SubprocessWorkerPool(
            1,
            create_layout(recipe.blockIds),
            worker_script=WORKER_SCRIPT,
            worker_args=args,
            horizon=2,
        ) as pool:
            for side in (0, 1, 0):
                spec = next(e for e in episodes if e.anchor == str(i + 3 * side))
                obs = pool.reset([spec])[0].observations[0]
                assert obs.dense[6] == pytest.approx((i + 1) / 10)
                assert obs.dense[29 + 17 + 6] == 1
                assert not pool.clients[0].step([(0, 1, 0)])[0].truncated
                assert pool.clients[0].step([(0, 1, 0)])[0].truncated
    assert len(set(sequences)) == 3
