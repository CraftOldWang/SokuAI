"""验证训练分区标准化、独立词表、跨语言推理及 CUDA 恢复后的循环层。"""

import json
import subprocess
import warnings
from dataclasses import replace

import pytest
import torch

from actor_parity import reference
from ml.datasets import BCDataset
from ml.networks import load_checkpoint
from ml.train import bc
from ml.train.recipes import starter
from ml.train.run import TrainingRun
from training_fixtures import WIDTH, TOKENS


def test_train_statistics_and_export_parity(tmp_path):
    torch.manual_seed(1)
    recipe = replace(starter("bc"), device="cpu", epochs=1, updates=4)
    dense = torch.randn(128, WIDTH) + 0.3
    dense[:, 0] = 3
    dense[:, -16:] = torch.randint(0, 2, (128, 16))
    tokens = torch.randint(0, 200, (128, TOKENS))
    tokens[:, -16:] = torch.randint(0, 3, (128, 16))
    data = BCDataset(dense, tokens, torch.arange(128) % 55, torch.arange(128) % 6, torch.ones(128))
    bc.train(recipe, tmp_path, data, val=replace(data, dense=dense + 8))
    model = load_checkpoint(tmp_path / "checkpoint.pt")
    enc = model.encoder
    d = enc.layout.dense_dim
    torch.testing.assert_close(enc.denseMean, dense[:, :d].mean(0))
    torch.testing.assert_close(enc.denseStd, dense[:, :d].std(0, correction=0).clamp_min(0.001))
    actor = json.loads((tmp_path / "actor.json").read_text())
    ckpt = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    for k in ("denseMean", "denseStd"):
        assert actor[k] == ckpt[k] == getattr(enc, k).tolist()
    for kind, size in (("act", 24), ("card", 8)):
        left, right = [enc.embeddings[f"{s}_{kind}_emb"] for s in ("self", "opp")]
        assert left.embedding_dim == right.embedding_dim == size
        assert not torch.equal(left.weight, right.weight)
        assert not left.weight[0].any() and not right.weight[0].any()
    assert model.delay_head.macro_emb.embedding_dim == 32
    assert ckpt["optimizer"]["param_groups"][0]["weight_decay"] == 1e-4
    logs = [
        json.loads(line)["metrics"]
        for line in (tmp_path / "updates.jsonl").read_text().splitlines()
    ]
    assert [r["learning_rate"] for r in logs] == pytest.approx(
        [
            0.5 * recipe.learningRate * (1 + torch.cos(torch.tensor(i * torch.pi / 4)).item())
            for i in range(4)
        ]
    )
    unseen = dense.clone()
    unseen[0, 0] += 1
    projected = []
    handle = enc.enc[0].register_forward_pre_hook(lambda _, args: projected.append(args[0]))
    enc.project(unseen, tokens)
    handle.remove()
    assert projected[0][0, 0] == 10
    torch.testing.assert_close(projected[0][:, d:WIDTH], dense[:, d:])
    reference(tmp_path, model, unseen, tokens)
    metrics = json.loads(
        subprocess.check_output(["node", "tests/helpers/actor-parity.ts", str(tmp_path)])
    )
    print(metrics)
    assert metrics["rows"] == 128 and metrics["disagreements"] == 0
    assert max(metrics["maxMacro"], metrics["maxDelay"]) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_learner_and_frozen_anchor_cuda_storage(tmp_path):
    recipe = replace(starter("ppo"), device="cuda", klCoef=0.01)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for resume in (None, tmp_path / "checkpoint.pt"):
            run = TrainingRun("ppo", recipe, tmp_path, resume=resume)
            for model in (run.model, run.anchor):
                enc = model.encoder
                assert len({p.untyped_storage().data_ptr() for p in enc.gru.parameters()}) == 1
                result, _ = enc.sequence(
                    torch.randn(16, 4, WIDTH, device="cuda"),
                    torch.ones(16, 4, TOKENS, device="cuda", dtype=torch.long),
                    enc.initial(4),
                    torch.zeros(16, 4, device="cuda", dtype=torch.bool),
                )
                if model is run.model:
                    result.sum().backward()
                torch.cuda.synchronize()
            run.save()
    assert not [
        w
        for w in caught
        if "contiguous" in str(w.message) or "flatten_parameters" in str(w.message)
    ]
