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
    def __init__(self, width: int):
        super().__init__(width, MACROS)


class DelayHead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.macro_emb = nn.Embedding(MACROS, 8)
        self.layers = nn.Sequential(
            nn.Linear(width + 8, width), nn.GELU(), nn.Linear(width, DELAYS)
        )

    def forward(self, x: Tensor, macro: Tensor) -> Tensor:
        logits: Tensor = self.layers(torch.cat([x, self.macro_emb(macro)], dim=-1))
        return logits


class ValueHead(nn.Linear):
    def __init__(self, width: int):
        super().__init__(width, 1)


@dataclass
class PolicyOutput:
    macro_logits: Tensor
    delay_logits: Tensor
    macro: Tensor
    value: Tensor
    hidden: Tensor
    aux: dict[str, Tensor]

    def log_prob(self, delay: Tensor) -> Tensor:
        def selected(logits: Tensor, ids: Tensor) -> Tensor:
            return logits.log_softmax(-1).gather(1, ids[:, None]).squeeze(1)

        return selected(self.macro_logits, self.macro) + selected(self.delay_logits, delay)


class Policy(nn.Module):
    def __init__(
        self,
        encoder: StateEncoder,
        *,
        macro_head: nn.Module | None = None,
        delay_head: nn.Module | None = None,
        value_head: nn.Module | None = None,
        aux_heads: dict[str, nn.Module] | None = None,
    ):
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
