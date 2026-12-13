"""生成包含乱序观测块、无效编号和合法动作掩码的逐帧推理基准。"""

import json
from pathlib import Path

import torch

from ml.networks import Policy, StateEncoder, export_weights
from ml.networks.policy import DELAYS, MACROS


@torch.no_grad()
def reference(folder: Path, policy: Policy, dense: torch.Tensor, tokens: torch.Tensor) -> None:
    """用同一策略在 CPU 上逐帧推理，按掩码选择宏及其条件延迟。"""
    rows = []
    hidden = None
    for i, (features, ids) in enumerate(zip(dense, tokens)):
        if i % 47 == 0:
            hidden = None
        allowed = (torch.arange(MACROS) + i) % 3 == 0
        legal = (torch.arange(DELAYS) + i) % 2 == 0
        out = policy.infer(features[None], ids[None], hidden, macro_mask=allowed[None])
        hidden = out.hidden
        raw = policy.macro_head(policy.encoder.out_ln(hidden))
        delay = out.delay_logits[0]
        rows.append(
            dict(
                dense=features.tolist(),
                tokens=ids.tolist(),
                reset=i % 47 == 0,
                allowed=allowed.tolist(),
                bits=int((legal * (1 << torch.arange(DELAYS))).sum()),
                macro=raw[0].tolist(),
                action=int(out.macro[0]),
                delay=delay.tolist(),
                bucket=int(delay.masked_fill(~legal, -torch.inf).argmax()),
            )
        )
    (folder / "reference.json").write_text(json.dumps(rows), encoding="utf8")


def fixture(
    folder: Path, block_ids: tuple[str, ...] = ("cards", "projectiles", "actions", "self")
) -> None:
    """固定种子生成含全部词表的跨语言基准，覆盖标准差下限。"""
    torch.manual_seed(91)
    model = Policy(StateEncoder(block_ids, 64))
    enc = model.encoder
    dense = torch.randn(128, enc.layout.dense_dim + enc.layout.capacity) * 0.3 + 0.7
    dense[:, enc.layout.dense_dim :] = torch.randint(0, 2, (128, enc.layout.capacity))
    dense[:, 1] = 0.8
    dense[64:, 1] = 0
    tokens = torch.cat([torch.randint(-1, g.rows + 1, (128, g.count)) for g in enc.groups], dim=1)
    if "move-timing" in block_ids:
        offset = 0
        for group in enc.groups:
            if group.name in ("action_category_emb", "character_action_emb"):
                # Exercise padding, both ends of each vocabulary, and both invalid boundaries.
                tokens[:4, offset : offset + 2] = torch.tensor(
                    [[0, group.rows - 1], [group.rows, -1], [1, 0], [group.rows - 1, 1]]
                )
            offset += group.count
    enc.fit_dense(dense[:64])
    export_weights(model, folder / "actor.json")
    reference(folder, model, dense, tokens)
