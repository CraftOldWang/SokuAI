from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class Observation:
    dense: tuple[float, ...]
    tokens: tuple[int, ...] = ()
    validity: tuple[int, ...] = ()
    macro_mask: tuple[int, ...] = ()
    delay_mask: tuple[int, ...] = ()
    round_start: bool = False


@dataclass(frozen=True)
class Transition:
    env_id: int
    observation: Observation
    reward: float
    duration_frames: int
    discount: float
    terminated: bool = False
    truncated: bool = False
    final_obs: Observation | None = None

    def validate(self, gamma: float | None = None) -> None:
        if (
            self.duration_frames < 1
            or not math.isfinite(self.reward)
            or not 0 <= self.discount <= 1
        ):
            raise ValueError("Invalid semi-MDP transition")
        if self.terminated and (self.truncated or self.discount != 0):
            raise ValueError("Invalid terminal discount or flags")
        if (self.terminated or self.truncated) and self.final_obs is None:
            raise ValueError("Missing final observation")
        if (
            gamma is not None
            and not self.terminated
            and not math.isclose(
                self.discount, gamma**self.duration_frames, rel_tol=1e-6, abs_tol=1e-8
            )
        ):
            raise ValueError("Discount mismatch")


@dataclass
class TransitionBatch:
    """Scalar tensors use [time, environment]. Observations are in row-major order."""

    reward: Tensor
    duration_frames: Tensor
    discount: Tensor
    terminated: Tensor
    truncated: Tensor
    final_obs: list[Observation | None]
    dense: Tensor
    tokens: Tensor
    hidden: Tensor
    macro: Tensor
    delay: Tensor
    log_prob: Tensor
    value: Tensor
    next_value: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None
