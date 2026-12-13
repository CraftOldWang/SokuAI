"""【ml/rollout/ 策略前向】为就绪分片复用固定尺寸的 CUDA Graph。"""

from __future__ import annotations

from dataclasses import dataclass, fields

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


@dataclass
class ActorOutput:
    """对应当前输入行的动作、概率、估值和后续记忆。"""

    actions: Tensor
    log_prob: Tensor
    value: Tensor
    state: Tensor


class ReadyActor:
    """在固定宽度上捕获前向并用就绪环境更新输入，读取模型现有权重存储。"""

    def __init__(self, model: Policy, width: int):
        self.model = model
        self.width = width
        self.critic = model.critic_encoder is None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._inputs: ActorInput | None = None
        self._output: ActorOutput | None = None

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

    def _padded_inputs(self, inputs: ActorInput) -> ActorInput:
        """分配固定宽度的输入，空行使用有效掩码。"""

        def padded(tensor: Tensor | None, fill: int = 0) -> Tensor | None:
            return (
                None if tensor is None else tensor.new_full((self.width, *tensor.shape[1:]), fill)
            )

        return ActorInput(
            inputs.dense.new_zeros((self.width, *inputs.dense.shape[1:])),
            inputs.tokens.new_zeros((self.width, *inputs.tokens.shape[1:])),
            inputs.hidden.new_zeros((self.width, *inputs.hidden.shape[1:])),
            inputs.forced.new_zeros(self.width),
            inputs.macro_noise.new_ones((self.width, *inputs.macro_noise.shape[1:])),
            inputs.delay_noise.new_ones((self.width, *inputs.delay_noise.shape[1:])),
            padded(inputs.macro_mask, 1),
            padded(inputs.delay_mask, (1 << DELAYS) - 1),
        )

    def _capture(self, static: ActorInput) -> None:
        """在独立流预热策略，再捕获固定宽度的前向。"""
        current = torch.cuda.current_stream(static.dense.device)
        side = torch.cuda.Stream(device=static.dense.device)  # type: ignore[no-untyped-call]
        side.wait_stream(current)
        with torch.cuda.stream(side):
            self._forward(static)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            output = self._forward(static)
        self._graph, self._output = graph, output

    def __call__(self, inputs: ActorInput) -> ActorOutput:
        """执行一次微批次，保留实际行的输出供后续轨迹和训练使用。"""
        count = len(inputs.dense)
        cuda = inputs.dense.is_cuda
        if not cuda and count == self.width:
            return self._forward(inputs)
        static = self._inputs
        if (
            static is None
            or (static.macro_mask is None) != (inputs.macro_mask is None)
            or (static.delay_mask is None) != (inputs.delay_mask is None)
        ):
            static = self._padded_inputs(inputs)
            self._inputs = static
            if cuda:
                self._capture(static)
        for fld in fields(inputs):
            value = getattr(inputs, fld.name)
            if value is not None:
                getattr(static, fld.name)[:count].copy_(value)
        if not cuda:
            result = self._forward(static)
            return ActorOutput(
                result.actions[:count],
                result.log_prob[:count],
                result.value[:count],
                result.state[:count],
            )
        assert self._graph is not None and self._output is not None
        self._graph.replay()
        out = self._output
        return ActorOutput(
            out.actions[:count].clone(),
            out.log_prob[:count].clone(),
            out.value[:count].clone() if self.critic else out.value,
            out.state[:count].clone(),
        )
