"""验证训练分区标准化、独立词表、跨语言推理及 CUDA 恢复后的循环层。"""

import json
import subprocess
import warnings
from dataclasses import replace

import pytest
import torch

from actor_parity import reference
from ml.datasets import BCDataset
from ml.networks import Policy, StateEncoder, export_weights, load_checkpoint, save_checkpoint
from ml.train import bc
from ml.train.recipes import starter
from ml.train.run import TrainingRun
from training_fixtures import WIDTH, TOKENS


def test_actor_export_is_byte_identical_with_separate_critic(tmp_path):
    block_ids = starter("ppo").blockIds
    torch.manual_seed(58)
    shared = Policy(StateEncoder(block_ids, 8), aux_heads={"unused": torch.nn.Linear(8, 2)})
    torch.manual_seed(58)
    separate = Policy(
        StateEncoder(block_ids, 8),
        aux_heads={"unused": torch.nn.Linear(8, 2)},
        critic_mode="separate",
    )
    assert separate.critic_encoder is not None
    with torch.no_grad():
        separate.critic_encoder.out_ln.bias.fill_(4)
        separate.value_head.get_parameter("bias").fill_(7)
        separate.aux_heads["unused"].get_parameter("bias").fill_(9)
        separate.register_buffer("training_only", torch.tensor(13))
    shared_path = tmp_path / "shared" / "actor.json"
    separate_path = tmp_path / "separate" / "actor.json"
    for model, path in ((shared, shared_path), (separate, separate_path)):
        path.parent.mkdir()
        export_weights(model, path)
    assert shared_path.read_bytes() == separate_path.read_bytes()
    assert set(json.loads(separate_path.read_bytes())["weights"]) == {
        "self_act_emb.weight",
        "opp_act_emb.weight",
        "self_card_emb.weight",
        "opp_card_emb.weight",
        "owner_emb.weight",
        "enc.0.weight",
        "enc.0.bias",
        "enc.1.weight",
        "enc.1.bias",
        "gru.weight_ih_l0",
        "gru.weight_hh_l0",
        "gru.bias_ih_l0",
        "gru.bias_hh_l0",
        "out_ln.weight",
        "out_ln.bias",
        "macro_head.weight",
        "macro_head.bias",
        "macro_emb.weight",
        "delay_head.0.weight",
        "delay_head.0.bias",
        "delay_head.2.weight",
        "delay_head.2.bias",
    }


def test_separate_checkpoint_and_actor_only_inference(tmp_path):
    model = Policy(StateEncoder(starter("ppo").blockIds, 8), critic_mode="separate")
    assert model.critic_encoder is not None
    with torch.no_grad():
        model.critic_encoder.out_ln.bias.fill_(5)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(model, checkpoint, algorithm="ppo")
    assert torch.load(checkpoint, weights_only=True)["critic_mode"] == "separate"
    restored = load_checkpoint(checkpoint)
    assert restored.critic_mode == "separate"
    assert restored.critic_encoder is not None
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    dense = torch.randn(2, WIDTH)
    tokens = torch.zeros(2, TOKENS, dtype=torch.long)
    carry = torch.randn(2, 8)
    expected_features, expected_hidden = restored.critic_encoder(dense, tokens, carry)
    with_critic = restored.infer(dense, tokens, critic_hidden=carry)
    torch.testing.assert_close(with_critic.critic_hidden, expected_hidden)
    torch.testing.assert_close(
        with_critic.value, restored.value_head(expected_features).squeeze(-1)
    )

    def reject_critic(*_args):
        pytest.fail("actor-only inference entered the critic")

    restored.critic_encoder.register_forward_pre_hook(reject_critic)
    restored.value_head.register_forward_pre_hook(reject_critic)
    actor = restored.infer(dense, tokens, critic=False)
    torch.testing.assert_close(actor.macro_logits, with_critic.macro_logits, rtol=0, atol=0)
    torch.testing.assert_close(actor.delay_logits, with_critic.delay_logits, rtol=0, atol=0)
    torch.testing.assert_close(actor.hidden, with_critic.hidden, rtol=0, atol=0)
    assert actor.critic_hidden is None and actor.value.numel() == 0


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
