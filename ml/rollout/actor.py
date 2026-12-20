"""【ml/rollout/ 策略前向】为就绪分片复用固定尺寸的 CUDA Graph。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor

from ml.networks import Policy
from ml.networks.policy import DELAYS


@dataclass
class ActorInput:
    """当批观测、记忆和分配给各环境的采样噪声。"""

    dense: Tensor
    tokens: Tensor
    hidden: Tensor
    forced: Tensor
    macro_noise: Tensor
    delay_noise: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None

    def _rows(self, rows: slice) -> ActorInput:
        return ActorInput(
            self.dense[rows],
            self.tokens[rows],
            self.hidden[rows],
            self.forced[rows],
            self.macro_noise[rows],
            self.delay_noise[rows],
            self.macro_mask[rows] if self.macro_mask is not None else None,
            self.delay_mask[rows] if self.delay_mask is not None else None,
        )


@dataclass
class ActorOutput:
    """对应当前输入行的动作、概率、估值和后续记忆。"""

    actions: Tensor
    log_prob: Tensor
    value: Tensor
    state: Tensor

    def _rows(self, rows: slice) -> ActorOutput:
        return ActorOutput(
            self.actions[rows], self.log_prob[rows], self.value[rows], self.state[rows]
        )

    def _copy_from(self, source: ActorOutput) -> None:
        torch._foreach_copy_(
            _bytes([self.actions, self.log_prob, self.value, self.state]),
            _bytes([source.actions, source.log_prob, source.value, source.state]),
        )


@dataclass
class _Bucket:
    """固定地址的输入、图输出和最近一次重放所在的流。"""

    inputs: list[Tensor]
    graph: torch.cuda.CUDAGraph
    output: ActorOutput
    stream: torch.cuda.Stream
    targets: dict[int, list[Tensor]]

    def run(self, inputs: ActorInput) -> ActorOutput:
        stream = torch.cuda.current_stream(inputs.dense.device)
        if stream != self.stream:
            stream.wait_stream(self.stream)
            self.stream = stream

        count = len(inputs.dense)
        targets = self.targets.get(count)
        if targets is None:
            targets = self.targets[count] = _bytes([x[:count] for x in self.inputs])
        columns = _columns(inputs)
        if all(src.dtype == dst.dtype for src, dst in zip(columns, self.inputs, strict=True)):
            torch._foreach_copy_(targets, _bytes(columns))
        else:
            # 非标准整数类型仍按旧接口转换，不能直接重解释字节。
            for dst, src in zip(self.inputs, columns, strict=True):
                dst[:count].copy_(src)
        self.graph.replay()
        return self.output if count == len(self.output.actions) else self.output._rows(slice(count))


def _columns(inputs: ActorInput) -> list[Tensor]:
    columns = [
        inputs.dense,
        inputs.tokens,
        inputs.hidden,
        inputs.forced,
        inputs.macro_noise,
        inputs.delay_noise,
    ]
    if inputs.macro_mask is not None:
        columns.append(inputs.macro_mask)
    if inputs.delay_mask is not None:
        columns.append(inputs.delay_mask)
    return columns


def _bytes(columns: list[Tensor]) -> list[Tensor]:
    # 同一 dtype 才能让 foreach 在一个 CUDA kernel 中逐字节复制异构列。
    return [x.contiguous().view(torch.uint8) for x in columns]


_MAX_WIDTH = 128


def frozen_actor(model: Policy) -> Policy:
    """Independent inference weights. Keep the separate critic off the rollout stream."""
    actor = deepcopy(model).eval().requires_grad_(False)
    actor.encoder.gru.flatten_parameters()
    return actor


class ReadyActor:
    """按就绪行数惰性捕获 FP32 图，所有图读取同一份模型权重。"""

    def __init__(self, model: Policy, width: int):
        self.model = model
        self.width = width
        self.allow_capture = True
        self.critic = model.critic_encoder is None
        self._buckets: dict[tuple[int, bool, bool], _Bucket] = {}
        self._cpu_inputs: ActorInput | None = None
        self._readback: Tensor | None = None

    def _forward(self, inputs: ActorInput) -> ActorOutput:
        """按已分配的指数噪声采宏和条件延迟，保留实际动作的联合对数概率。"""
        out = self.model.infer(
            inputs.dense,
            inputs.tokens,
            inputs.hidden,
            forced=inputs.forced,
            macro_mask=inputs.macro_mask,
            delay_mask=inputs.delay_mask,
            critic=self.critic,
            macro_noise=inputs.macro_noise,
        )
        delay = (out.delay_logits.softmax(-1) / inputs.delay_noise).argmax(-1)
        return ActorOutput(
            torch.stack((out.macro, delay), -1), out.log_prob(delay), out.value, out.hidden
        )

    def _padded_inputs(self, inputs: ActorInput, width: int) -> ActorInput:
        """分配固定宽度的输入，空行使用有效掩码。"""

        def padded(tensor: Tensor | None, fill: int = 0) -> Tensor | None:
            return None if tensor is None else tensor.new_full((width, *tensor.shape[1:]), fill)

        return ActorInput(
            inputs.dense.new_zeros((width, *inputs.dense.shape[1:])),
            inputs.tokens.new_zeros((width, *inputs.tokens.shape[1:])),
            inputs.hidden.new_zeros((width, *inputs.hidden.shape[1:])),
            inputs.forced.new_zeros(width),
            inputs.macro_noise.new_ones((width, *inputs.macro_noise.shape[1:])),
            inputs.delay_noise.new_ones((width, *inputs.delay_noise.shape[1:])),
            padded(inputs.macro_mask, 1),
            padded(inputs.delay_mask, (1 << DELAYS) - 1),
        )

    def _capture(self, static: ActorInput) -> _Bucket:
        """在独立流预热并捕获，重放不产生新的采样噪声。"""
        current = torch.cuda.current_stream(static.dense.device)
        side = torch.cuda.Stream(device=static.dense.device)  # type: ignore[no-untyped-call]
        side.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        precision = torch.get_float32_matmul_precision()
        try:
            if precision != "highest":
                torch.set_float32_matmul_precision("highest")
            with torch.autocast("cuda", enabled=False):
                with torch.cuda.stream(side):
                    self._forward(static)
                current.wait_stream(side)
                with torch.cuda.graph(graph, stream=side):
                    output = self._forward(static)
        finally:
            if precision != "highest":
                torch.set_float32_matmul_precision(precision)
        return _Bucket(_columns(static), graph, output, current, {})

    def _cpu_forward(self, inputs: ActorInput) -> ActorOutput:
        # 分片到达顺序会改变实际行数。沿用固定宽度，避免 CPU GEMM 改变舍入。
        count = len(inputs.dense)
        if count > self.width:
            parts = [
                self._cpu_forward(inputs._rows(slice(i, i + self.width)))
                for i in range(0, count, self.width)
            ]
            return ActorOutput(
                torch.cat([part.actions for part in parts]),
                torch.cat([part.log_prob for part in parts]),
                torch.cat([part.value for part in parts]),
                torch.cat([part.state for part in parts]),
            )
        if count == self.width:
            return self._forward(inputs)
        static = self._cpu_inputs
        if (
            static is None
            or (static.macro_mask is None) != (inputs.macro_mask is None)
            or (static.delay_mask is None) != (inputs.delay_mask is None)
        ):
            static = self._cpu_inputs = self._padded_inputs(inputs, self.width)
        for dst, src in zip(_columns(static), _columns(inputs), strict=True):
            dst[:count].copy_(src)
        return self._forward(static)._rows(slice(count))

    def _run(self, inputs: ActorInput, *, borrow: bool) -> ActorOutput:
        count = len(inputs.dense)
        if (
            inputs.dense.dtype != torch.float32
            or inputs.hidden.dtype != torch.float32
            or inputs.macro_noise.dtype != torch.float32
            or inputs.delay_noise.dtype != torch.float32
        ):
            raise TypeError("ReadyActor requires FP32 observations, hidden state and noise")
        if not inputs.dense.is_cuda:
            with torch.autocast("cpu", enabled=False):
                return self._cpu_forward(inputs)
        # 显式设置的窄微批次保持固定宽度，避免就绪顺序改变小矩阵的舍入。
        limit = self.width if self.width < 32 else _MAX_WIDTH
        if borrow and count <= limit:
            return self._replay(inputs)
        # 两个 int64 动作占四个 float32 的空间，放在最前面保证对齐。
        end = count * (6 if self.critic else 5)
        slab = inputs.hidden.new_empty(end + inputs.hidden.numel(), dtype=torch.float32)
        result = ActorOutput(
            slab[: count * 4].view(torch.long).view(count, 2),
            slab[count * 4 : count * 5],
            slab[count * 5 : end],
            slab[end:].view_as(inputs.hidden),
        )
        if count <= limit:
            result._copy_from(self._replay(inputs))
        else:
            for start in range(0, count, limit):
                rows = slice(start, start + limit)
                result._rows(rows)._copy_from(self._replay(inputs._rows(rows)))
        return result

    def _replay(self, inputs: ActorInput) -> ActorOutput:
        count = len(inputs.dense)
        width = min(self.width, 32)
        if count > width:
            width = (count + 31) // 32 * 32
        key = (width, inputs.macro_mask is not None, inputs.delay_mask is not None)
        bucket = self._buckets.get(key)
        if bucket is None:
            # CUDA capture is process-wide. Late bucket misses during PPO run eager.
            if not self.allow_capture:
                return self._forward(inputs)
            bucket = self._capture(self._padded_inputs(inputs, width))
            self._buckets[key] = bucket
        return bucket.run(inputs)

    def replay(self, inputs: ActorInput) -> ActorOutput:
        """借用图输出，须在同一流的下次调用前用完。长期保存结果请用 actor(inputs)。"""
        return self._run(inputs, borrow=True)

    def __call__(self, inputs: ActorInput) -> ActorOutput:
        """历史记忆的切片可能跨多次重放存活，所有列一起复制到一块独立存储。"""
        return self._run(inputs, borrow=False)

    def read_actions(self, actions: Tensor) -> list[list[int]]:
        """复用锁页缓冲区，直到提交动作时才同步当前流一次。"""
        if not actions.is_cuda:
            return actions.tolist()
        count = len(actions)
        if self._readback is None or len(self._readback) < count:
            self._readback = torch.empty(
                (max(count, _MAX_WIDTH), 2), dtype=torch.long, pin_memory=True
            )
        host = self._readback[:count]
        host.copy_(actions)
        return host.tolist()
