"""【ml/networks/ 共享神经网络层】
按观测契约确定输入宽度，把连续特征和离散编号编码成循环状态。
策略的各个输出头共享编码结果，采集器保存隐藏状态供下一步使用。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.backends.cudnn import rnn

from contracts import (
    RecurrentSemantics,
    compute_layout_fingerprint,
    load_observation_contract,
    load_worker_protocol_contract,
)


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
    return Layout(block_ids, tuple(entries), compute_layout_fingerprint(contract, block_ids))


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


@dataclass(frozen=True)
class EmbeddingGroup:
    """同一方的卡槽或同类实体连续查表，编号零始终留给填充。"""

    name: str
    count: int
    rows: int
    width: int


def embedding_groups(layout: Layout) -> tuple[EmbeddingGroup, ...]:
    """按实际块顺序绑定词表，避免交换配方顺序时混用双方编号。"""
    groups: list[EmbeddingGroup] = []
    for block, (_, tokens, capacity) in zip(layout.block_ids, layout.entries):
        if block == "actions":
            groups.extend(
                EmbeddingGroup(side + "_act_emb", 1, 1025, 24) for side in ("self", "opp")
            )
        elif block == "cards":
            groups.extend(
                EmbeddingGroup(side + "_card_emb", tokens // 2, 257, 8) for side in ("self", "opp")
            )
        elif block == "projectiles":
            groups.append(EmbeddingGroup("owner_emb", capacity, 3, 8))
        elif block == "move-timing":
            groups.extend(
                (
                    EmbeddingGroup("action_category_emb", 2, 18, 8),
                    EmbeddingGroup("character_action_emb", 2, 40961, 8),
                )
            )
    if sum(group.count for group in groups) != layout.token_dim:
        raise ValueError("Missing token embedding layout")
    return tuple(groups)


@dataclass(frozen=True)
class SequenceSegment:
    start: int
    end: int
    reset: Tensor
    dest: Tensor | None
    position: Tensor | None


def sequence_segments(reset: Tensor, skip: Tensor | None) -> tuple[SequenceSegment, ...]:
    """Build the reset cuts and gather/scatter indices shared by recurrent encoders."""
    cuts = [0, *(reset[1:].any(1).nonzero().flatten() + 1).tolist(), len(reset)]
    segments = []
    for start, end in zip(cuts, cuts[1:]):
        dest = position = None
        if skip is not None:
            paused = skip[start:end, :, None]
            position = (~paused).long().cumsum(0)
            # Forced observations occupy the end of each lane in reverse order.
            dest = torch.where(paused, end - start - paused.long().cumsum(0), position - 1)
        segments.append(SequenceSegment(start, end, reset[start, :, None], dest, position))
    return tuple(segments)


class StateEncoder(nn.Module):
    """将每行观测与上一决策的记忆送入 GRU，分别提供给输出头和下一次决策。"""

    denseMean: Tensor
    denseStd: Tensor

    def __init__(
        self,
        block_ids: tuple[str, ...],
        hidden_dim: int = 64,
        semantics: RecurrentSemantics | None = None,
        *,
        omit_projectile_owner_emb: bool = False,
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
        self.register_buffer("denseMean", torch.zeros(self.layout.dense_dim))
        self.register_buffer("denseStd", torch.ones(self.layout.dense_dim))
        if type(omit_projectile_owner_emb) is not bool or (
            omit_projectile_owner_emb and "projectiles" not in block_ids
        ):
            raise ValueError("Invalid omitProjectileOwnerEmb")
        self.omit_projectile_owner_emb = omit_projectile_owner_emb
        # Wire and dataset tokens retain the owner slots even when projection skips them.
        offsets: list[int] = []
        groups: list[EmbeddingGroup] = []
        offset = 0
        for group in embedding_groups(self.layout):
            if not (omit_projectile_owner_emb and group.name == "owner_emb"):
                offsets.append(offset)
                groups.append(group)
            offset += group.count
        self.groups = tuple(groups)
        self.token_offsets = tuple(offsets)
        self.embeddings = nn.ModuleDict(
            {g.name: nn.Embedding(g.rows, g.width, padding_idx=0) for g in self.groups}
        )
        width = (
            self.layout.dense_dim
            + self.layout.capacity
            + sum(g.count * g.width for g in self.groups)
        )
        self.enc = nn.Sequential(nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.gru = nn.GRU(hidden_dim, hidden_dim)
        self.gru.flatten_parameters()
        self.out_ln = nn.LayerNorm(hidden_dim)

    @torch.no_grad()
    def fit_dense(self, dense: Tensor) -> None:
        """只从训练分区估计总体标准差。尾部的实体有效位直接保留。"""
        if (
            dense.ndim != 2
            or not len(dense)
            or dense.size(1) != self.layout.dense_dim + self.layout.capacity
        ):
            raise ValueError("Invalid training dense shape")
        values = dense[:, : self.layout.dense_dim]
        if dense.dtype == torch.float16 and values.size(1):
            # Bound the temporary float32 allocation even for multi-million row datasets.
            width = max(1, 8_388_608 // len(values))
            chunks = (values[:, i : i + width] for i in range(0, values.size(1), width))
            stats = [torch.std_mean(chunk.float(), dim=0, correction=0) for chunk in chunks]
            std, mean = (torch.cat(parts) for parts in zip(*stats))
        else:
            std, mean = torch.std_mean(values, dim=0, correction=0)
        if not (mean.isfinite().all() and std.isfinite().all()):
            raise ValueError("Non-finite training data")
        self.denseMean.copy_(mean)
        self.denseStd.copy_(std.clamp_min(0.001))

    def initial(self, count: int) -> Tensor:
        """为 count 个环境建立 [count, hidden_dim] 全零记忆，设备和精度跟随嵌入表。"""
        return self.denseMean.new_zeros((count, self.hidden_dim))

    def project(self, dense: Tensor, tokens: Tensor) -> Tensor:
        """一次投影全部时间步和环境，保留输入的前导维度。"""
        d = self.layout.dense_dim
        # 训练中未出现的角色独热位在验证时可能从 0 变为 1，限幅可避免放大到 1000。
        if dense.dtype == torch.float16:
            dense = dense.float()
        normalized = (dense[..., :d] - self.denseMean) / self.denseStd
        parts = [normalized.clamp(-10, 10), dense[..., d:]]
        for start, group in zip(self.token_offsets, self.groups):
            ids = tokens[..., start : start + group.count]
            ids = ids.masked_fill((ids < 0) | (ids >= group.rows), 0)
            parts.append(self.embeddings[group.name](ids).flatten(-2))
        inputs = torch.cat(parts, dim=-1)
        projected: Tensor = self.enc(inputs)
        return projected

    def sequence(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor,
        reset: Tensor,
        forced: Tensor | None = None,
        *,
        segments: tuple[SequenceSegment, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """返回各步归一化特征和最后一步的原始记忆。"""
        if segments is None:
            states, hidden = self.sequence_states(dense, tokens, hidden, reset, forced)
        else:
            states, hidden = self.sequence_states(
                dense, tokens, hidden, reset, forced, segments=segments
            )
        return self.out_ln(states), hidden

    def sequence_states(
        self,
        dense: Tensor,
        tokens: Tensor,
        hidden: Tensor,
        reset: Tensor,
        forced: Tensor | None = None,
        *,
        segments: tuple[SequenceSegment, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """按 [时间, 环境] 展开，先重置再跳过强制帧，返回各步原始状态和末步记忆。

        只在重置时拆段。各列把可观察步移到前部，按累计步数取回强制帧之前的记忆。
        """
        inputs = self.project(dense, tokens)
        if segments is None:
            skip = forced if not self.semantics["observeForcedSpan"] else None
            segments = sequence_segments(reset, skip)
        states = []
        with _gru_precision(inputs.is_cuda):
            for s in segments:
                hidden = hidden.masked_fill(s.reset, 0)
                segment = inputs[s.start : s.end]
                dest, position = s.dest, s.position
                if dest is None or position is None:
                    span, _ = self.gru(segment, hidden.unsqueeze(0))
                else:
                    compact = torch.empty_like(segment).scatter_(
                        0, dest.expand_as(segment), segment
                    )
                    observed, _ = self.gru(compact, hidden.unsqueeze(0))
                    span = torch.cat((hidden[None], observed)).gather(
                        0, position.expand_as(segment)
                    )
                hidden = span[-1]
                states.append(span)
        return torch.cat(states), hidden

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
