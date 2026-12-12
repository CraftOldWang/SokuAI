"""【ml/networks/ 共享神经网络层】
按观测契约确定输入宽度，把连续特征和离散编号编码成循环状态。
策略的各个输出头共享编码结果，采集器保存隐藏状态供下一步使用。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.backends.cudnn import rnn

from contracts import (
    RecurrentSemantics,
    compute_contract_fingerprint,
    load_observation_contract,
    load_worker_protocol_contract,
)
from contracts.schema import JsonValue


@dataclass(frozen=True)
class Layout:
    """按块顺序保存每块的数值宽度、编号数和实体槽数。槽数为零表示普通块。"""

    block_ids: tuple[str, ...]
    # dense width, token width, entity count (zero for a flat block)
    entries: tuple[tuple[int, int, int], ...]
    fingerprint: str

    @property
    def dense_dim(self) -> int:
        """将实体块按槽数展开，统计单条观测的数值列数，有效位另计。"""
        return sum(d * (n or 1) for d, _, n in self.entries)

    @property
    def token_dim(self) -> int:
        """统计展开后每条观测需要查询嵌入表的编号数。"""
        return sum(t * (n or 1) for _, t, n in self.entries)

    @property
    def capacity(self) -> int:
        """汇总所有实体槽数，也是数值输入末尾需要追加的有效位数。"""
        return sum(n for _, _, n in self.entries)


def create_layout(block_ids: tuple[str, ...]) -> Layout:
    """按 block_ids 顺序展开契约并计算布局指纹，拒绝空列表、重复块和未知块。"""
    contract = load_observation_contract()
    if (
        not block_ids
        or len(set(block_ids)) != len(block_ids)
        or not set(block_ids) <= contract.blocks.keys()
    ):
        raise ValueError("Unknown or duplicate observation block")
    entries = []
    for key in block_ids:
        spec = contract.blocks[key]
        if spec["kind"] == "entities":
            entries.append(
                (spec["dense"]["width"], len(spec["tokens"]["tokens"]), spec["capacity"])
            )
        else:
            entries.append(
                (spec["width"] if spec["kind"] == "dense" else 0, len(spec.get("tokens", [])), 0)
            )
    doc = {
        "schemaVersion": contract.schemaVersion,
        "layout": contract.layout,
        "blocks": [{"id": key, "spec": contract.blocks[key]} for key in block_ids],
    }
    return Layout(block_ids, tuple(entries), compute_contract_fingerprint(cast(JsonValue, doc)))


@contextmanager
def _gru_precision(cuda: bool) -> Iterator[None]:
    """仅在 CUDA 展开时禁用循环层的 TF32，保持与单步 GRUCell 的精度一致。"""
    if not cuda:
        yield
        return
    previous = getattr(rnn, "fp32_precision")
    try:
        setattr(rnn, "fp32_precision", "ieee")
        yield
    finally:
        setattr(rnn, "fp32_precision", previous)


class StateEncoder(nn.Module):
    """将每行观测与上一决策的记忆送入 GRU，分别提供给输出头和下一次决策。"""

    def __init__(
        self,
        block_ids: tuple[str, ...],
        hidden_dim: int = 64,
        semantics: RecurrentSemantics | None = None,
        vocab_size: int = 1024,
        embedding_dim: int = 8,
    ):
        """按布局和嵌入维度确定输入宽度，未指定循环规则时采用工作进程协议的约定。"""
        super().__init__()
        self.layout = create_layout(block_ids)
        self.hidden_dim = hidden_dim
        self.semantics = (
            load_worker_protocol_contract().recurrentSemantics
            if semantics is None
            else semantics.copy()
        )
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        width = self.layout.dense_dim + self.layout.capacity + self.layout.token_dim * embedding_dim
        self.enc = nn.Sequential(nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.gru = nn.GRU(hidden_dim, hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)

    def initial(self, count: int) -> Tensor:
        """为 count 个环境建立 [count, hidden_dim] 全零记忆，设备和精度跟随嵌入表。"""
        return self.embedding.weight.new_zeros((count, self.hidden_dim))

    def project(self, dense: Tensor, tokens: Tensor) -> Tensor:
        """一次投影全部时间步和环境，保留输入的前导维度。"""
        ids = tokens.masked_fill((tokens < 0) | (tokens >= self.embedding.num_embeddings), 0)
        inputs = torch.cat((dense, self.embedding(ids).flatten(-2)), dim=-1)
        projected: Tensor = self.enc(inputs)
        return projected

    def sequence(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor,
        reset: Tensor,
        forced: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """按 [时间, 环境] 展开，先重置再跳过强制帧，返回各步特征和末步记忆。

        只在重置时拆段。各列把可观察步移到前部，按累计步数取回强制帧之前的记忆。
        """
        inputs = self.project(dense, tokens)
        skip = forced if not self.semantics["observeForcedSpan"] else None
        cuts = [0, *(reset[1:].any(1).nonzero().flatten() + 1).tolist(), len(inputs)]
        states = []
        with _gru_precision(inputs.is_cuda):
            for start, end in zip(cuts, cuts[1:]):
                hidden = hidden.masked_fill(reset[start, :, None], 0)
                segment = inputs[start:end]
                if skip is None:
                    span, _ = self.gru(segment, hidden.unsqueeze(0))
                else:
                    paused = skip[start:end, :, None]
                    position = (~paused).long().cumsum(0)
                    # 强制帧排在末尾，每个输入有唯一写入位置。
                    dest = torch.where(paused, len(segment) - paused.long().cumsum(0), position - 1)
                    compact = torch.empty_like(segment).scatter_(
                        0, dest.expand_as(segment), segment
                    )
                    observed, _ = self.gru(compact, hidden.unsqueeze(0))
                    span = torch.cat((hidden[None], observed)).gather(
                        0, position.expand_as(segment)
                    )
                hidden = span[-1]
                states.append(span)
        return self.out_ln(torch.cat(states)), hidden

    def forward(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor | None = None,
        *,
        round_start: Tensor | None = None,
        forced: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """每行处理一条观测，dense 末尾为有效位，越界编号映射到 0。

        按 RecurrentSemantics 先清零新回合的记忆，再决定强制动作行是否沿用旧状态。
        两个 [批量, hidden_dim] 输出依次为归一化特征和供下一步使用的原始状态。
        """
        if hidden is None:
            hidden = self.initial(len(dense))
        if self.semantics["resetOnRound"] and round_start is not None:
            hidden = hidden.masked_fill(round_start[:, None], 0)
        state = torch.gru_cell(
            self.project(dense, tokens),
            hidden,
            self.gru.get_parameter("weight_ih_l0"),
            self.gru.get_parameter("weight_hh_l0"),
            self.gru.get_parameter("bias_ih_l0"),
            self.gru.get_parameter("bias_hh_l0"),
        )
        if not self.semantics["observeForcedSpan"] and forced is not None:
            state = torch.where(forced[:, None], hidden, state)
        return self.out_ln(state), state
