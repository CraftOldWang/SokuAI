"""条件切卡在示范、策略、采样和导出之间保持一致。"""

import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import torch

from ml.datasets import BCDataset
from ml.networks import Policy, StateEncoder, export_weights, load_checkpoint, save_checkpoint
from ml.networks.policy import CYCLE_HAND, DELAYS, MACROS, allow_primary_attempts, cycle_allowed
from ml.rollout.transport import HEADER, PROTOCOL, step_payload
from ml.train.bc.trainer import bc_loss
from tools.action_mask_audit import audit


def test_cycle_eligibility_matches_executor_for_every_macro() -> None:
    """训练端与按键端须对每个主动作给出相同的并行切牌许可。"""
    js = """
    import {CYCLE_HAND, MACRO_NAMES, permitsParallelCycle} from './macro/vocabulary.ts';
    const allowed = MACRO_NAMES.map((_, id) => permitsParallelCycle(id));
    console.log(JSON.stringify({slot:CYCLE_HAND, allowed}));
    """
    executor = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js]))
    assert executor["slot"] == CYCLE_HAND
    actions = torch.arange(MACROS)
    mask = torch.ones((2, MACROS), dtype=torch.bool)
    mask[1, CYCLE_HAND] = False
    allowed = cycle_allowed(actions.expand_as(mask), mask)
    assert allowed[0].tolist() == executor["allowed"]
    assert not allowed[1].any()


def test_python_and_node_agree_on_each_packed_delay_and_cycle_bit() -> None:
    """所有延迟与切牌组合都要能按原字节在两个进程之间往返。"""
    packed = [(i, 46, i) for i in range(2 * DELAYS)]
    payload = step_payload(packed, cycle_head=True)
    header = HEADER.pack(PROTOCOL.schemaVersion, PROTOCOL.packets["step"]["id"], 1, 2, len(payload))
    wire = header + payload
    js = """
    import {encodePacket,decodePacket} from './env/workers/protocol.ts';
    const packet = decodePacket(Buffer.from(process.argv[1], 'hex'));
    const rows = packet.actions.map(a => [a.envId, a.macroId, a.delayBucket, !!a.cycle]);
    console.log(JSON.stringify([rows, encodePacket(packet).toString('hex')]));
    """
    rows, encoded = json.loads(
        subprocess.check_output(["node", "--input-type=module", "-e", js, wire.hex()])
    )
    assert rows == [[i, macro, delay % DELAYS, delay >= DELAYS] for i, macro, delay in packed]
    assert encoded == wire.hex()


def test_conditional_probability_and_gradients() -> None:
    net = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True)
    x = torch.randn(5, 8)
    macro = torch.tensor([0, 46, 51, 54, 1])
    mask = torch.ones(5, MACROS, dtype=torch.bool)
    mask[-1, CYCLE_HAND] = False
    delays = mask.long() * 3
    chosen = torch.tensor([DELAYS, 1 + DELAYS, 0, 0, 1])
    out = net.heads(x, x, macro, mask, delays)
    joint = net.joint(x, mask, delays)
    torch.testing.assert_close(joint.selected(macro, chosen), out.log_prob(chosen))
    assert out.macro_logits[:, CYCLE_HAND].isneginf().all()
    assert out.cycle_logits is not None and out.cycle_logits[2:].isneginf().all()
    assert joint.delay[0, 46, DELAYS].isfinite()
    assert joint.delay[0, 51, DELAYS:].isneginf().all()
    torch.testing.assert_close(joint.kl(joint), torch.zeros(5))
    (
        -joint.selected(macro, chosen).sum() - joint.entropy().mean() + joint.kl(joint).sum()
    ).backward()
    assert net.cycle_head is not None
    grad = net.cycle_head.weight.grad
    assert grad is not None and grad.isfinite().all() and grad[46].abs().sum() > 0
    assert not grad[[11, 28, 51, 52, 54]].any()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    with pytest.raises(ValueError):
        step_payload([(0, 46, DELAYS)])
    assert len(step_payload([(0, 46, DELAYS)], cycle_head=True)) == 12


def test_primary_ablation_preserves_cycle_and_penalizes_unavailable_alternatives():
    net = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True)
    mask = torch.zeros((2, MACROS), dtype=torch.bool)
    mask[:, 0] = True
    mask[1, CYCLE_HAND] = True
    inputs = torch.randn(2, 8)
    action = torch.zeros(2, dtype=torch.long)
    filtered = net.heads(inputs, inputs, action, mask, torch.ones_like(mask, dtype=torch.long))
    (-filtered.log_prob(action).mean()).backward()
    assert net.macro_head.bias.grad[28] == 0
    net.zero_grad(set_to_none=True)
    result = net.heads(
        inputs,
        inputs,
        action,
        allow_primary_attempts(mask),
        torch.ones_like(mask, dtype=torch.long),
    )
    assert (result.macro_logits.isfinite().sum(1) == MACROS - 1).all()
    assert result.cycle_logits.isfinite().tolist() == [False, True]
    assert not mask[:, 28].any()
    (-result.log_prob(action).mean()).backward()
    assert net.macro_head.bias.grad[28] > 0
    assert net.macro_head.bias.grad[CYCLE_HAND] == 0


@torch.no_grad()
def test_state_probe_skips_padding_and_preserves_normal_decisions() -> None:
    net = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True)
    net.macro_head.weight.zero_()
    net.macro_head.bias.zero_()
    net.macro_head.bias[28] = 2
    net.macro_head.bias[CYCLE_HAND] = 3
    mask = torch.zeros(5, MACROS, dtype=torch.uint8)
    mask[:, 0] = 1
    mask[1, CYCLE_HAND] = 1
    mask[3:, 28] = 1
    batch = BCDataset(
        torch.randn(5, 29),
        torch.tensor([[51, 1], [52, 1], [151, 1], [1, 1], [3, 1]]),
        torch.zeros(5, dtype=torch.long),
        torch.zeros(5, dtype=torch.long),
        torch.ones(5),
        macro_mask=mask,
        delay_mask=mask,
        cycle=torch.zeros(5, dtype=torch.bool),
        episode_start=torch.tensor([True, False, False, False, True]),
        forced=torch.tensor([True, False, False, False, False]),
    )
    counts: dict[str, Counter[str]] = {}
    plain = audit(net, batch)
    assert plain == audit(net, batch, by_state=counts)
    assert plain["decisions"] == 4
    assert counts["hitstunSkipped"]["rows"] == counts["hitstunSkipped"]["rawAttackOutside"] == 1
    assert counts["hitstunDecision"]["rawAttackOutside"] == 1
    assert counts["guardDecision"]["rawOutside"] == 1
    assert counts["neutralDecision"]["rows"] == 2
    assert counts["neutralDecision"]["rawOutside"] == 0
    assert mask[1, CYCLE_HAND] == 1


@torch.no_grad()
def test_sampling_and_ppo_use_the_same_probability_with_and_without_mask():
    net = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True)
    x = torch.zeros(1, 8)
    allowed = torch.zeros(1, MACROS, dtype=torch.bool)
    allowed[:, [1, 2]] = True
    net.macro_head.bias.fill_(-1000)
    net.macro_head.bias[:3] = torch.log(torch.tensor([0.6, 0.3, 0.1]))
    delay = torch.zeros(1, dtype=torch.long)
    for mask, chosen, expected in [(allowed, 1, 0.75), (allow_primary_attempts(allowed), 0, 0.6)]:
        bits = mask.long()
        action = torch.tensor([chosen])
        actor = net.heads(x, x, action, mask, bits)
        ppo = net.joint(x, mask, bits)
        torch.testing.assert_close(actor.log_prob(delay), ppo.selected(action, delay))
        assert float(actor.log_prob(delay).exp()) == pytest.approx(expected)


def test_bc_cycle_and_node_parity(tmp_path: Path) -> None:
    torch.manual_seed(8)
    net = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True)
    mask = torch.ones(4, MACROS, dtype=torch.uint8)
    batch = BCDataset(
        torch.randn(4, 29),
        torch.ones(4, 2, dtype=torch.long),
        torch.tensor([46, 1, 0, 51]),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4),
        macro_mask=mask,
        delay_mask=mask,
        cycle=torch.tensor([True, False, False, False]),
    )
    bc_loss(net, batch).backward()
    assert net.cycle_head is not None and net.cycle_head.bias.grad[46] < 0
    file = tmp_path / "actor.json"
    save_checkpoint(net, tmp_path / "model.pt")
    export_weights(load_checkpoint(tmp_path / "model.pt"), file)
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(tmp_path / "model.pt", Policy(StateEncoder(("self", "actions"), 8)))
    js = """
    import {loadMacroModel} from './agents/neural/loader.ts';
    const net=await loadMacroModel(process.argv[1]);
    const logits=net.infer({dense:JSON.parse(process.argv[2]),tokens:[1,1],validityMask:[]});
    console.log(JSON.stringify(Array.from(logits.cycleLogits)));
    """
    raw = subprocess.check_output(
        ["node", "--input-type=module", "-e", js, str(file), json.dumps(batch.dense[0].tolist())]
    )
    features, _ = net.encoder(batch.dense[:1], batch.tokens[:1])
    torch.testing.assert_close(
        torch.tensor(json.loads(raw)), net.cycle_head(features)[0], rtol=2e-5, atol=2e-5
    )
