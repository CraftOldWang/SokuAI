"""【ml/networks/ 共享策略层】
用 StateEncoder 预测宏动作和给定宏动作后的延迟，局面价值可使用独立编码器。
训练器可指定已执行的动作重算概率，采集器通过 infer 跳过辅助头。
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import Literal

import torch
from torch import Tensor, nn

from contracts import load_action_contract

from .encoder import StateEncoder

_actions = load_action_contract()
MACROS = len(_actions.macroNames)
DELAYS = len(_actions.delayBuckets)
CYCLE_HAND = _actions.macroNames.index("CYCLE_HAND")
ACTIVATE = _actions.macroNames.index("ACTIVATE_TOP_CARD")
UPGRADE = _actions.macroNames.index("UPGRADE_TOP_SKILL")


def cycle_allowed(macro: Tensor, mask: Tensor | None) -> Tensor:
    """并行换牌可用位沿用旧动作槽，不能和用卡、改卡共帧。"""
    # 同帧切卡会吞掉攻击和冲刺键。只允许方向、等待和必杀输入的方向前缀。
    legal = (macro <= 7) | ((macro >= 43) & (macro <= 50))
    if mask is None:
        return legal
    available = mask[..., CYCLE_HAND].bool()
    return legal & (available.unsqueeze(-1) if macro.ndim == mask.ndim else available)


def allow_primary_attempts(mask: Tensor) -> Tensor:
    """消融实验仅放开主宏的选择。槽 52 仍指示当前能否切牌。"""
    result = torch.ones_like(mask)
    result[..., CYCLE_HAND] = mask[..., CYCLE_HAND]
    return result


def conditional_logits(delay: Tensor, cycle: Tensor | None) -> Tensor:
    """P(d,c | m) = P(d | m) P(c | m)。采样、重算和 KL 共用 d + 6*c。"""
    if cycle is None:
        return delay
    return torch.cat((delay, delay + cycle.unsqueeze(-1)), dim=-1)


class MacroActionHead(nn.Linear):
    """将共享特征投影到动作契约中的各个宏动作，输出未归一化分数。"""

    def __init__(self, width: int):
        """输入宽度为 width，输出列数由宏动作词表决定。"""
        super().__init__(width, MACROS)


class DelayHead(nn.Module):
    """将宏动作嵌入拼到状态特征后，让不同动作拥有各自的延迟分布。"""

    def __init__(self, width: int):
        """为每个宏动作学习 32 维向量，条件延迟头使用 64 或 128 维隐藏层。"""
        super().__init__()
        self.macro_emb = nn.Embedding(MACROS, 32)
        hidden = 128 if width >= 128 else 64
        self.layers = nn.Sequential(
            nn.Linear(width + 32, hidden), nn.GELU(), nn.Linear(hidden, DELAYS)
        )

    def forward(self, x: Tensor, macro: Tensor) -> Tensor:
        """为每行 x 配上对应的 macro 编号，生成 [批量, 延迟档数] 分数。"""
        logits: Tensor = self.layers(torch.cat([x, self.macro_emb(macro)], dim=-1))
        return logits


class ValueHead(nn.Linear):
    """从编码特征估计每个局面的标量价值，供训练时计算优势。"""

    def __init__(self, width: int):
        """将 width 维特征线性映射为单列估值。"""
        super().__init__(width, 1)


def masked_log_probs(logits: Tensor) -> Tensor:
    """无合法延迟的禁用宏保留全负无穷，避免全屏蔽行进入 softmax。"""
    empty = logits.isneginf().all(-1, keepdim=True)
    return logits.masked_fill(empty, 0).log_softmax(-1).masked_fill(empty, -torch.inf)


@dataclass
class JointLogProbs:
    """宏对数概率及每个宏的条件延迟对数概率，末两维依次为宏和延迟。"""

    macro: Tensor
    delay: Tensor

    def selected(self, macro: Tensor, delay: Tensor) -> Tensor:
        """按已执行的动作组合取联合对数概率。"""
        idx = macro[..., None, None].expand(*macro.shape, 1, self.delay.size(-1))
        conditional = self.delay.gather(-2, idx).squeeze(-2)
        return (
            self.macro.gather(-1, macro[..., None]) + conditional.gather(-1, delay[..., None])
        ).squeeze(-1)

    def _expectation(self, reference: JointLogProbs | None) -> Tensor:
        """在当前分布下求和，非法项先清零，宏概率也参与反向传播。"""

        def term(logp: Tensor, logq: Tensor | None) -> Tensor:
            invalid = logp.isneginf()
            score = logp.masked_fill(invalid, 0)
            if logq is not None:
                score = score - logq.masked_fill(invalid, 0)
            return (logp.exp() * score).sum(-1)

        base = term(self.macro, reference.macro if reference else None)
        conditional = term(self.delay, reference.delay if reference else None)
        return base + (self.macro.exp() * conditional).sum(-1)

    def entropy(self) -> Tensor:
        """精确联合熵，按所有宏的概率加权条件熵。"""
        return -self._expectation(None)

    def kl(self, reference: JointLogProbs) -> Tensor:
        """计算当前策略到冻结参考策略的联合 KL。"""
        return self._expectation(reference)


@dataclass
class PolicyOutput:
    """保存每行选定的宏动作、两组分数、价值和下一步记忆，辅助预测按名称索引。"""

    macro_logits: Tensor
    delay_logits: Tensor
    macro: Tensor
    value: Tensor
    hidden: Tensor
    aux: dict[str, Tensor]
    critic_hidden: Tensor | None = None
    cycle_logits: Tensor | None = None

    @property
    def conditional(self) -> Tensor:
        return conditional_logits(self.delay_logits, self.cycle_logits)

    def log_prob(self, delay: Tensor) -> Tensor:
        """将宏动作与其条件延迟的对数概率相加，得到每行实际动作组合的联合对数概率。"""

        def selected(logits: Tensor, ids: Tensor) -> Tensor:
            """按行提取指定编号的对数概率，去掉索引产生的单列维度。"""
            return logits.log_softmax(-1).gather(1, ids[:, None]).squeeze(1)

        return selected(self.macro_logits, self.macro) + selected(self.conditional, delay)


class Policy(nn.Module):
    """先选宏动作再预测延迟，价值头可使用独立的循环状态。"""

    def __init__(
        self,
        encoder: StateEncoder,
        *,
        macro_head: nn.Module | None = None,
        delay_head: nn.Module | None = None,
        value_head: nn.Module | None = None,
        aux_heads: dict[str, nn.Module] | None = None,
        critic_mode: Literal["shared", "separate"] = "shared",
        cycle_head: bool = False,
        char_id: int = 5,
        macro_mode: Literal["youmu", "generic"] = "youmu",
    ):
        """用编码器隐藏宽度构造默认输出头，也可单独替换各头并注册具名辅助任务。"""
        super().__init__()
        self.basic_hold_cadence = 1
        self.hold_cadence = _actions.defaultHoldCadence
        if (
            type(char_id) is not int
            or not 0 <= char_id < 20
            or macro_mode not in ("youmu", "generic")
        ):
            raise ValueError("Invalid charId or macroMode")
        if (macro_mode == "youmu" and char_id != 5) or (macro_mode == "generic" and cycle_head):
            raise ValueError("Incompatible character, macro mode or cycle head")
        self.char_id = char_id
        self.macro_mode = macro_mode
        self.encoder = encoder
        h = encoder.hidden_dim
        self.macro_head = macro_head or MacroActionHead(h)
        self.delay_head = delay_head or DelayHead(h)
        self.value_head = value_head or ValueHead(h)
        # 第 m 行是给定主动作 m 的二元分类器，共用本步的归一化 GRU 输出。
        self.cycle_head = nn.Linear(h, MACROS) if cycle_head else None
        if self.cycle_head is not None:
            nn.init.constant_(self.cycle_head.bias, -4.0)
        self.aux_heads = nn.ModuleDict(aux_heads or {})
        if critic_mode not in ("shared", "separate"):
            raise ValueError(f"Unknown critic mode: {critic_mode}")
        self.critic_encoder = deepcopy(encoder) if critic_mode == "separate" else None

    @property
    def critic_mode(self) -> Literal["shared", "separate"]:
        """根据是否有独立编码器返回当前模式。"""
        return "shared" if self.critic_encoder is None else "separate"

    def actor_parameters(self) -> Iterator[nn.Parameter]:
        """返回动作预测编码器、动作头及辅助头的参数。"""
        return chain(
            self.encoder.parameters(),
            self.macro_head.parameters(),
            self.delay_head.parameters(),
            self.cycle_head.parameters() if self.cycle_head is not None else (),
            self.aux_heads.parameters(),
        )

    def critic_parameters(self) -> Iterator[nn.Parameter]:
        """返回价值头和独立 critic 编码器的参数。"""
        if self.critic_encoder is None:
            return self.value_head.parameters()
        return chain(self.critic_encoder.parameters(), self.value_head.parameters())

    def _macro_logits(self, x: Tensor, mask: Tensor | None) -> Tensor:
        logits: Tensor = self.macro_head(x)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -torch.inf)
        if self.cycle_head is not None:
            logits[..., CYCLE_HAND] = -torch.inf
        return logits

    def forward(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor | None = None,
        *,
        macro: Tensor | None = None,
        round_start: Tensor | None = None,
        forced: Tensor | None = None,
        macro_mask: Tensor | None = None,
        delay_mask: Tensor | None = None,
        sample: bool = False,
        auxiliary: bool = True,
        critic: bool = True,
        macro_noise: Tensor | None = None,
        critic_hidden: Tensor | None = None,
    ) -> PolicyOutput:
        """指定 macro 可重放标签，否则按 sample 采样或取最高分动作。

        macro_mask 标记可选动作，delay_mask 中每个动作的位集标记可选延迟。
        输出包含延迟分数，具体档位由调用方选择。macro_noise 为按环境预采的指数噪声。
        """
        x, h = self.encoder(dense, tokens, hidden, round_start=round_start, forced=forced)
        critic_features, critic_state = None, None
        if critic and self.critic_encoder is not None:
            critic_features, critic_state = self.critic_encoder(
                dense, tokens, critic_hidden, round_start=round_start, forced=forced
            )
        output = self.heads(
            x,
            h,
            macro,
            macro_mask,
            delay_mask,
            sample,
            auxiliary,
            critic,
            macro_noise,
            critic_features=critic_features,
        )
        output.critic_hidden = critic_state
        return output

    def heads(
        self,
        x: Tensor,
        h: Tensor,
        macro: Tensor | None,
        macro_mask: Tensor | None,
        delay_mask: Tensor | None,
        sample: bool = False,
        auxiliary: bool = False,
        critic: bool = False,
        macro_noise: Tensor | None = None,
        *,
        critic_features: Tensor | None = None,
    ) -> PolicyOutput:
        """采样和示范学习只计算选中宏的延迟分布。"""
        logits = self._macro_logits(x, macro_mask)
        if macro is None:
            if macro_noise is not None:
                macro = (logits.softmax(-1) / macro_noise).argmax(-1)
            else:
                macro = (
                    torch.multinomial(logits.softmax(-1), 1).squeeze(1)
                    if sample
                    else logits.argmax(-1)
                )
        delay: Tensor = self.delay_head(x, macro)
        if delay_mask is not None:
            bits = delay_mask.gather(1, macro[:, None])
            delay = delay.masked_fill(
                (bits & (1 << torch.arange(DELAYS, device=bits.device))) == 0, -torch.inf
            )
        aux = {k: head(x) for k, head in self.aux_heads.items()} if auxiliary else {}
        if critic and self.critic_encoder is not None and critic_features is None:
            raise ValueError("Separate critic evaluation requires critic features")
        value = (
            self.value_head(x if critic_features is None else critic_features).squeeze(-1)
            if critic
            else x.new_empty(0)
        )
        cycle = None
        if self.cycle_head is not None:
            selected = self.cycle_head(x).gather(-1, macro.unsqueeze(-1)).squeeze(-1)
            cycle = selected.masked_fill(~cycle_allowed(macro, macro_mask), -torch.inf)
        return PolicyOutput(logits, delay, macro, value, h, aux, cycle_logits=cycle)

    def joint(
        self, x: Tensor, macro_mask: Tensor | None, delay_mask: Tensor | None
    ) -> JointLogProbs:
        """沿宏维批量计算全部合法延迟分布，支持任意前导批次维度。"""
        logits = self._macro_logits(x, macro_mask)
        ids = torch.arange(logits.size(-1), device=x.device).expand_as(logits)
        delay: Tensor = self.delay_head(x.unsqueeze(-2).expand(*ids.shape, x.size(-1)), ids)
        if delay_mask is not None:
            bits = 1 << torch.arange(delay.size(-1), device=x.device)
            delay = delay.masked_fill((delay_mask[..., None] & bits) == 0, -torch.inf)
        delay = delay.masked_fill(logits.isneginf()[..., None], -torch.inf)
        if self.cycle_head is not None:
            cycle = self.cycle_head(x).masked_fill(~cycle_allowed(ids, macro_mask), -torch.inf)
            delay = conditional_logits(delay, cycle)
        return JointLogProbs(masked_log_probs(logits), masked_log_probs(delay))

    @torch.no_grad()
    def infer(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor | None = None,
        *,
        round_start: Tensor | None = None,
        forced: Tensor | None = None,
        macro_mask: Tensor | None = None,
        delay_mask: Tensor | None = None,
        sample: bool = False,
        critic: bool = True,
        macro_noise: Tensor | None = None,
        critic_hidden: Tensor | None = None,
    ) -> PolicyOutput:
        """关闭梯度并跳过 aux_heads，保留宏动作、延迟分数、估值和下一步隐藏状态。"""
        return self.forward(
            dense,
            tokens,
            hidden,
            round_start=round_start,
            forced=forced,
            macro_mask=macro_mask,
            delay_mask=delay_mask,
            sample=sample,
            auxiliary=False,
            critic=critic,
            macro_noise=macro_noise,
            critic_hidden=critic_hidden,
        )
