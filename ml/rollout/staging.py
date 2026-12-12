from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .transitions import Observation


@dataclass
class Staged:
    dense: Tensor
    tokens: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None


def stage(
    observations: Sequence[Observation], device: torch.device, *, include_masks: bool = True
) -> Staged:
    def tensor(rows: list[tuple[float, ...]], dtype: torch.dtype) -> Tensor:
        return torch.tensor(rows, dtype=dtype, pin_memory=device.type == "cuda").to(
            device, non_blocking=True
        )

    if not observations:
        raise ValueError("Missing observations")
    if include_masks and len({(len(o.macro_mask), len(o.delay_mask)) for o in observations}) > 1:
        raise ValueError("Inconsistent action masks")
    return Staged(
        tensor([o.dense + o.validity for o in observations], torch.float32),
        tensor([o.tokens for o in observations], torch.long),
        tensor([o.macro_mask for o in observations], torch.bool)
        if include_masks and observations[0].macro_mask
        else None,
        tensor([o.delay_mask for o in observations], torch.long)
        if include_masks and observations[0].delay_mask
        else None,
    )
