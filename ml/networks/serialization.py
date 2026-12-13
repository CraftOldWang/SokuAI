"""【ml/networks/ 模型持久化层】
把权重与网络尺寸、观测布局和契约指纹一起保存。
训练器写出检查点，加载端据此重建策略，JavaScript 推理端使用精简的 JSON 权重。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from contracts import (
    RecurrentSemantics,
    compute_contract_fingerprint,
    load_action_contract,
    load_observation_contract,
)

from .encoder import StateEncoder, create_layout
from .policy import Policy


# Track 2 extends the global contract while preserving the audited P7 layout exactly.
_HISTORICAL_OBSERVATION_LAYOUTS = {
    "7a938aa2babd9da72de6d7cd2c7bd2452a5b11ee92b6c5f333b47c2072ef8b80": (
        "aff8232eba94fdbdb1e358719cc3d8921651697383aeef3d6c2fd2a279cc454e"
    ),
}


def fingerprints() -> dict[str, str]:
    """分别计算动作和观测契约的 SHA-256 指纹。"""
    return {
        "actionsFingerprint": compute_contract_fingerprint(load_action_contract()),
        "observationFingerprint": compute_contract_fingerprint(load_observation_contract()),
    }


def metadata(model: Policy) -> dict[str, Any]:
    """保存按块顺序排列的专用嵌入表、循环规则和契约指纹。"""
    return _metadata(model, fingerprints())


def _metadata(model: Policy, contracts: dict[str, str]) -> dict[str, Any]:
    enc = model.encoder
    identity = compute_contract_fingerprint(
        {
            "arch": "gru_macro",
            "hiddenDim": enc.hidden_dim,
            "macroMode": "youmu",
            "layoutFingerprint": enc.layout.fingerprint,
            **contracts,
        }
    )
    return {
        "schemaVersion": 2,
        "arch": "gru_macro",
        "hiddenDim": enc.hidden_dim,
        "fingerprints": contracts,
        "modelFingerprint": identity,
        "recipe": {
            "blockIds": list(enc.layout.block_ids),
            "layoutFingerprint": enc.layout.fingerprint,
            "macroMode": "youmu",
            "recurrentSemantics": enc.semantics,
            "embeddings": [
                {"table": group.name + ".weight"}
                for group in enc.groups
                for _ in range(group.count)
            ],
        },
    }


def normalization(model: Policy) -> dict[str, list[float]]:
    """两种导出格式共享同一份训练分区统计量。"""
    return {key: model.encoder.get_buffer(key).cpu().tolist() for key in ("denseMean", "denseStd")}


def save_checkpoint(model: Policy, path: Path, **training: object) -> None:
    """原子写入完整参数、模型元数据和可选的续训状态。"""
    temp = path.with_suffix(".pt.tmp")
    torch.save(
        {**training, **metadata(model), **normalization(model), "weights": model.state_dict()}, temp
    )
    temp.replace(path)


def load_checkpoint(
    path: Path, model: Policy | None = None, *, semantics: RecurrentSemantics | None = None
) -> Policy:
    """在 CPU 上读取检查点，核对契约、可选循环约定和模型元数据后严格加载权重。

    传入 model 时就地更新该实例，否则按保存的配方构建默认策略。
    """
    return restore_model(torch.load(path, map_location="cpu", weights_only=True), model, semantics)


def restore_model(
    data: dict[str, Any], model: Policy | None = None, semantics: RecurrentSemantics | None = None
) -> Policy:
    """校验并恢复已经读入内存的模型，续训时复用同一份检查点。"""
    # Older checkpoints also carried a transport digest. Ignore only that legacy field.
    saved = data.get("fingerprints")
    if isinstance(saved, dict) and "workerProtocolFingerprint" in saved:
        data = {
            **data,
            "fingerprints": {k: v for k, v in saved.items() if k != "workerProtocolFingerprint"},
        }
    expected_fingerprints = fingerprints()
    saved = data.get("fingerprints")
    if (
        not isinstance(saved, dict)
        or saved.get("actionsFingerprint") != expected_fingerprints["actionsFingerprint"]
    ):
        raise ValueError("Contract fingerprint mismatch")
    recipe = data["recipe"]
    observation = saved.get("observationFingerprint")
    if (
        isinstance(observation, str)
        and observation != expected_fingerprints["observationFingerprint"]
    ):
        layout = _HISTORICAL_OBSERVATION_LAYOUTS.get(observation)
        if (
            data.get("schemaVersion") == 2
            and layout is not None
            and recipe["layoutFingerprint"] == layout
            and create_layout(tuple(recipe["blockIds"])).fingerprint == layout
        ):
            expected_fingerprints["observationFingerprint"] = observation
    if saved != expected_fingerprints:
        raise ValueError("Contract fingerprint mismatch")
    if semantics is not None and recipe["recurrentSemantics"] != semantics:
        raise ValueError("Recurrent semantics mismatch")
    if model is None:
        model = Policy(
            StateEncoder(
                tuple(recipe["blockIds"]),
                data["hiddenDim"],
                recipe["recurrentSemantics"],
            )
        )
    expected = _metadata(model, expected_fingerprints)
    if "modelFingerprint" not in data:
        # Pre-v3 checkpoints are still fully checked field by field.
        del expected["modelFingerprint"]
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint metadata mismatch")
    load_weights(model, data["weights"])
    if any(data.get(key) != value for key, value in normalization(model).items()):
        raise ValueError("Checkpoint normalization mismatch")
    return model


def load_weights(model: Policy, weights: dict[str, torch.Tensor]) -> None:
    """旧检查点使用 GRUCell 的参数名，加载时补上单层 GRU 的层号。"""
    state = weights.copy()
    for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
        key = "encoder.gru." + name
        if key in state and key + "_l0" not in state:
            state[key + "_l0"] = state.pop(key)
    model.load_state_dict(state, strict=True)
    model.encoder.gru.flatten_parameters()
    for group in model.encoder.groups:
        if state[f"encoder.embeddings.{group.name}.weight"][0].count_nonzero():
            raise ValueError("Invalid embedding padding")
    if not (
        model.encoder.denseMean.isfinite().all()
        and model.encoder.denseStd.isfinite().all()
        and (model.encoder.denseStd >= 0.001).all()
    ):
        raise ValueError("Invalid normalization")


def export_weights(model: Policy, path: Path) -> None:
    """按 JsMacroBackend 的命名导出 JSON，省去价值头和辅助头。"""
    weights = {}
    for key, tensor in model.state_dict().items():
        if key.startswith(("value_head.", "aux_heads.", "encoder.dense")):
            continue
        name = (
            key.removeprefix("encoder.")
            .removeprefix("embeddings.")
            .replace("delay_head.layers.", "delay_head.")
            .replace("delay_head.macro_emb.", "macro_emb.")
        )
        weights[name] = tensor.detach().cpu().tolist()
    path.write_text(
        json.dumps(
            {**metadata(model), **normalization(model), "weights": weights}, allow_nan=False
        ),
        encoding="utf8",
    )
