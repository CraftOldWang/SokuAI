"""Exercise the v5.3 demo masks and the separate critic gradient boundary."""

import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from contracts import load_action_contract
from ml.datasets.demo_windows import DemoBatch
from ml.networks import Policy, StateEncoder
from ml.networks.policy import DELAYS, MACROS
from ml.train.objective import demo_objective
from ml.train.recipes import starter
from ml.train.recipes.schema import DemoMacroClassWeights


def policy_and_observations(length: int) -> tuple[Policy, torch.Tensor, torch.Tensor]:
    torch.manual_seed(122)
    encoder = StateEncoder(starter("ppo").blockIds, 8)
    layout = encoder.layout
    dense = torch.randn(1, length, layout.dense_dim + layout.capacity)
    dense[..., layout.dense_dim :] = 0
    tokens = torch.zeros(1, length, layout.token_dim, dtype=torch.long)
    return Policy(encoder, critic_mode="separate"), dense, tokens


def test_demo_objective_masks_and_separate_means():
    model, dense, tokens = policy_and_observations(10)
    macro = torch.tensor([[1, 1, 0, 1, 0, 2, 1, 1, -1, 1]])
    delay = torch.tensor([[1, 1, 0, 0, 0, 0, 3, DELAYS, 0, 1]])
    macro_mask = torch.zeros(1, 10, MACROS, dtype=torch.uint8)
    macro_mask[..., :2] = 1
    macro_mask[0, 3, 0] = 0  # A singleton macro may still have multiple delays.
    macro_mask[0, 9] = 0  # Sampler pads with all-zero masks.
    delay_mask = macro_mask * 0b11
    delay_mask[0, 4, 0] = 0b01  # Single-delay cancel row.
    delay_mask[0, 5, 2] = 0b11  # An otherwise legal delay for a disabled macro.
    batch = DemoBatch(
        dense=dense,
        tokens=tokens,
        macro=macro,
        delay=delay,
        macro_mask=macro_mask,
        delay_mask=delay_mask,
        is_cancel_context=torch.tensor([[1, 1, 0, 1, 1, 1, 1, 1, 1, 0]]),
        supervise_mask=torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 0]]),
    )
    # Set logits so the eligible rows include both correct and wrong predictions.
    with torch.no_grad():
        model.macro_head.get_parameter("weight").zero_()
        model.macro_head.get_parameter("bias")[:2].copy_(torch.tensor([2.0, 1.0]))
        output = model.delay_head.layers[-1]
        assert isinstance(output, nn.Linear)
        output.weight.zero_()
        output.bias[:2].copy_(torch.tensor([0.0, 2.0]))
    result = demo_objective(model, batch, delay_weight=0.25)
    macro_ce = math.log1p(math.exp(-1)) + 1 / 3
    delay_ce = math.log1p(math.exp(-2)) + 1
    assert result["demo_macro_ce"].item() == pytest.approx(macro_ce)
    assert result["demo_delay_ce"].item() == pytest.approx(delay_ce)
    assert result["demo_loss"].item() == pytest.approx(macro_ce + 0.25 * delay_ce)
    assert result["demo_macro_acc"].item() == pytest.approx(2 / 3)
    assert result["demo_macro_rows"].item() == 3
    assert result["demo_delay_rows"].item() == 2


def test_weighted_macro_shares_and_logit_gradients() -> None:
    model, dense, tokens = policy_and_observations(100)
    names = load_action_contract().macroNames
    attack, cycle = names.index("A"), names.index("CYCLE_HAND")
    macro = torch.tensor([[0] * 89 + [1] * 5 + [attack] * 6])
    mask = torch.zeros(1, 100, MACROS, dtype=torch.uint8)
    mask[..., 0] = 1
    mask[:, :47, cycle] = 1
    mask[:, 47:94, 1] = 1
    mask[:, 94:, attack] = 1
    batch = DemoBatch(
        dense=dense,
        tokens=tokens,
        macro=macro,
        delay=torch.zeros_like(macro),
        macro_mask=mask,
        delay_mask=mask,
        is_cancel_context=torch.zeros_like(macro),
        supervise_mask=torch.ones_like(macro),
        finisher_mask=torch.arange(100)[None] == 99,
    )
    # At equal logits with two choices, each row's absolute gradient sums to its CE weight.
    with torch.no_grad():
        for param in model.macro_head.parameters():
            param.zero_()
    uniform = demo_objective(model, batch)
    assert uniform["demo_wait_share"].item() == pytest.approx(0.89)
    assert uniform["demo_weighted_attack_share"].item() == pytest.approx(0.06)

    logits: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        output.retain_grad()
        logits.append(output)

    hook = model.macro_head.register_forward_hook(capture)
    weighted = demo_objective(model, batch, macro_class_weights=DemoMacroClassWeights())
    hook.remove()
    expected = torch.tensor([0.05] * 47 + [0.25] * 42 + [1.0] * 5 + [2.0] * 5 + [3.0])
    expected /= expected.sum()
    assert weighted["demo_wait_share"].item() == pytest.approx(expected[:89].sum().item())
    assert weighted["demo_weighted_attack_share"].item() == pytest.approx(
        expected[94:].sum().item()
    )
    weighted["demo_loss"].backward()
    assert logits[0].grad is not None
    torch.testing.assert_close(logits[0].grad.abs().sum(-1), expected)
    assert all(param.grad is None for param in model.critic_parameters())

    disabled = DemoMacroClassWeights(0.0, 0.0, 0.0, 0.0, 0.0)
    zero = demo_objective(model, batch, macro_class_weights=disabled)
    assert zero["demo_macro_ce"].item() == zero["demo_wait_share"].item() == 0.0
    assert zero["demo_weighted_attack_share"].item() == 0.0
    model.zero_grad(set_to_none=True)
    zero["demo_loss"].backward()
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())


def test_demo_gradient_flows_through_warmup_and_updates_actor_only(monkeypatch):
    model, dense, tokens = policy_and_observations(3)
    macro_mask = torch.zeros(1, 3, MACROS, dtype=torch.uint8)
    macro_mask[0, :2, :2] = 1
    batch = DemoBatch(
        dense=dense.requires_grad_(),
        tokens=tokens,
        macro=torch.tensor([[1, 1, 0]]),
        delay=torch.tensor([[1, 1, 0]]),
        macro_mask=macro_mask,
        delay_mask=macro_mask * 0b11,
        is_cancel_context=torch.tensor([[True, True, False]]),
        supervise_mask=torch.tensor([[False, True, False]]),
    )

    def reject_critic(*_args, **_kwargs):
        pytest.fail("demo objective entered the separate critic")

    assert model.critic_encoder is not None
    monkeypatch.setattr(model.critic_encoder, "sequence", reject_critic)
    model.critic_encoder.register_forward_pre_hook(reject_critic)
    model.value_head.register_forward_pre_hook(reject_critic)
    critic_before = [param.detach().clone() for param in model.critic_parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    loss = demo_objective(model, batch)["demo_loss"]
    (0.02 * loss).backward()
    assert dense.grad is not None and dense.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(dense.grad[0, 2]) == 0
    assert model.encoder.gru.weight_ih_l0.grad.norm() > 0
    assert all(
        param.grad is None or torch.count_nonzero(param.grad) == 0
        for param in model.critic_parameters()
    )
    optimizer.step()
    assert demo_objective(model, batch)["demo_loss"].item() < loss.item()
    assert all(
        torch.equal(before, param)
        for before, param in zip(critic_before, model.critic_parameters(), strict=True)
    )

    optimizer.zero_grad(set_to_none=True)
    empty = demo_objective(
        model, replace(batch, supervise_mask=torch.zeros_like(batch.supervise_mask))
    )
    assert all(part.item() == 0 for part in empty.values())
    empty["demo_loss"].backward()
    assert all(
        param.grad is None or torch.count_nonzero(param.grad) == 0 for param in model.parameters()
    )
