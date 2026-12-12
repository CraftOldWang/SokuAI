"""【ml/networks/ 共享策略层】
用同一个 StateEncoder 预测宏动作、给定宏动作后的延迟和局面价值。
训练器可指定已执行的动作重算概率，采集器通过 infer 跳过辅助头。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from contracts import load_action_contract

from .encoder import StateEncoder

_actions = load_action_contract()
MACROS = len(_actions.macroNames)
DELAYS = len(_actions.delayBuckets)


class MacroActionHead(nn.Linear):
    """将共享特征投影到动作契约中的各个宏动作，输出未归一化分数。"""

    def __init__(self, width: int):
        """输入宽度为 width，输出列数由宏动作词表决定。"""
        super().__init__(width, MACROS)


class DelayHead(nn.Module):
    """将宏动作嵌入拼到状态特征后，让不同动作拥有各自的延迟分布。"""

    def __init__(self, width: int):
        """为每个宏动作学习 8 维向量，与 width 维状态一起送入两层网络。"""
        super().__init__()
        self.macro_emb = nn.Embedding(MACROS, 8)
        self.layers = nn.Sequential(
            nn.Linear(width + 8, width), nn.GELU(), nn.Linear(width, DELAYS)
        )

    def forward(self, x: Tensor, macro: Tensor) -> Tensor:
        """为每行 x 配上对应的 macro 编号，生成 [批量, 延迟档数] 分数。"""
        logits: Tensor = self.layers(torch.cat([x, self.macro_emb(macro)], dim=-1))
        return logits


class ValueHead(nn.Linear):
    """从共享特征估计每个局面的标量价值，供训练时计算优势。"""

    def __init__(self, width: int):
        """将 width 维特征线性映射为单列估值。"""
        super().__init__(width, 1)


@dataclass
class PolicyOutput:
    """保存每行选定的宏动作、两组分数、价值和下一步记忆，辅助预测按名称索引。"""
    macro_logits: Tensor
    delay_logits: Tensor
    macro: Tensor
    value: Tensor
    hidden: Tensor
    aux: dict[str, Tensor]

    def log_prob(self, delay: Tensor) -> Tensor:
        """将宏动作与其条件延迟的对数概率相加，得到每行实际动作组合的联合对数概率。"""
        def selected(logits: Tensor, ids: Tensor) -> Tensor:
            """按行提取指定编号的对数概率，去掉索引产生的单列维度。"""
            return logits.log_softmax(-1).gather(1, ids[:, None]).squeeze(1)

        return selected(self.macro_logits, self.macro) + selected(self.delay_logits, delay)


class Policy(nn.Module):
    """一次编码供策略、价值及可选辅助任务共享，先选宏动作再预测延迟。"""

    def __init__(
        self,
        encoder: StateEncoder,
        *,
        macro_head: nn.Module | None = None,
        delay_head: nn.Module | None = None,
        value_head: nn.Module | None = None,
        aux_heads: dict[str, nn.Module] | None = None,
    ):
        """用编码器隐藏宽度构造默认输出头，也可单独替换各头并注册具名辅助任务。"""
        super().__init__()
        self.encoder = encoder
        h = encoder.hidden_dim
        self.macro_head = macro_head or MacroActionHead(h)
        self.delay_head = delay_head or DelayHead(h)
        self.value_head = value_head or ValueHead(h)
        self.aux_heads = nn.ModuleDict(aux_heads or {})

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
    ) -> PolicyOutput:
        """指定 macro 可重放标签，否则按 sample 采样或取最高分动作。

        macro_mask 标记可选动作，delay_mask 中每个动作的位集标记可选延迟。
        输出包含延迟分数，具体档位由调用方选择。
        """
        x, h = self.encoder(dense, tokens, hidden, round_start=round_start, forced=forced)
        logits: Tensor = self.macro_head(x)
        if macro_mask is not None:
            logits = logits.masked_fill(~macro_mask.bool(), -torch.inf)
        if macro is None:
            macro = (
                torch.multinomial(logits.softmax(-1), 1).squeeze(1) if sample else logits.argmax(-1)
            )
        delay: Tensor = self.delay_head(x, macro)
        if delay_mask is not None:
            bits = delay_mask.gather(1, macro[:, None])
            delay = delay.masked_fill(
                (bits & (1 << torch.arange(DELAYS, device=bits.device))) == 0, -torch.inf
            )
        aux = {k: head(x) for k, head in self.aux_heads.items()} if auxiliary else {}
        return PolicyOutput(logits, delay, macro, self.value_head(x).squeeze(-1), h, aux)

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
        )
