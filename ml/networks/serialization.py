"""【ml/networks/ 模型持久化层】
把权重与网络尺寸、观测布局和契约指纹一起保存。
训练器写出检查点，加载端据此重建策略，JavaScript 推理端使用精简的 JSON 权重。
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch

from contracts import (
    RecurrentSemantics,
    action_fingerprint,
    compute_contract_fingerprint,
)
from ml.atomic import atomic_output

from .encoder import StateEncoder, create_layout
from .policy import Policy


def fingerprints() -> dict[str, str]:
    """计算模型兼容性所需的动作契约指纹。观测指纹随模型布局保存。"""
    return {"actionsFingerprint": action_fingerprint()}


def metadata(model: Policy) -> dict[str, Any]:
    """保存按块顺序排列的专用嵌入表、循环规则和契约指纹。"""
    return _metadata(model, fingerprints())


def _metadata(model: Policy, contracts: dict[str, str]) -> dict[str, Any]:
    enc = model.encoder
    cadence = model.basic_hold_cadence
    options = {"basicHoldCadence": cadence} if cadence != 1 else {}
    if model.obs_delay_frames:
        options["obsDelayFrames"] = model.obs_delay_frames
    if enc.omit_projectile_owner_emb:
        options["omitProjectileOwnerEmb"] = True
    if model.macro_mode == "generic":
        options["charId"] = model.char_id
        if model.hold_cadence != 4:
            options["holdCadence"] = model.hold_cadence
    identity = compute_contract_fingerprint(
        {
            "arch": "gru_macro",
            "hiddenDim": enc.hidden_dim,
            "macroMode": model.macro_mode,
            **options,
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
            "macroMode": model.macro_mode,
            **options,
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
    with atomic_output(path) as temp:
        torch.save(
            {
                **training,
                **metadata(model),
                **normalization(model),
                "critic_mode": model.critic_mode,
                "weights": model.state_dict(),
            },
            temp,
        )


def load_checkpoint(
    path: Path, model: Policy | None = None, *, semantics: RecurrentSemantics | None = None
) -> Policy:
    """在 CPU 上读取检查点，核对契约、可选循环约定和模型元数据后严格加载权重。

    传入 model 时就地更新该实例，否则按保存的配方构建默认策略。
    """
    return restore_model(torch.load(path, map_location="cpu", weights_only=True), model, semantics)


def restore_model(
    data: dict[str, Any],
    model: Policy | None = None,
    semantics: RecurrentSemantics | None = None,
    *,
    initialize_critic: bool = False,
) -> Policy:
    """校验并恢复已经读入内存的模型，续训时复用同一份检查点。"""
    if data.get("schemaVersion") != 2:
        raise ValueError("Unsupported checkpoint schema version")
    saved = data.get("fingerprints")
    expected_fingerprints = fingerprints()
    if (
        not isinstance(saved, dict)
        or saved.get("actionsFingerprint") != expected_fingerprints["actionsFingerprint"]
    ):
        raise ValueError("Contract fingerprint mismatch")
    recipe = data["recipe"]
    if recipe.get("macroMode") == "generic" and type(recipe.get("charId")) is not int:
        raise ValueError("Generic model metadata requires charId")
    delay = recipe.get("obsDelayFrames", 0)
    if type(delay) is not int or not 0 <= delay <= 30:
        raise ValueError("Invalid obsDelayFrames")
    cadence = recipe.get("basicHoldCadence", 1)
    hold = recipe.get("holdCadence", 4)
    if type(hold) is not int or hold not in (1, 4):
        raise ValueError("Invalid holdCadence")
    if type(cadence) is not int or cadence < 1:
        raise ValueError("Invalid basicHoldCadence")
    layout = create_layout(tuple(recipe["blockIds"]))
    if recipe["layoutFingerprint"] != layout.fingerprint:
        raise ValueError("Observation layout fingerprint mismatch")
    if "observationFingerprint" in saved:
        # Older exports included their registry digest in the model checksum.
        observation = saved["observationFingerprint"]
        if not isinstance(observation, str) or re.fullmatch(r"[a-f0-9]{64}", observation) is None:
            raise ValueError("Invalid saved observation fingerprint")
        expected_fingerprints["observationFingerprint"] = observation
    # Pre-v3 checkpoints also carried a transport digest, which was independent of the model.
    saved = {key: value for key, value in saved.items() if key != "workerProtocolFingerprint"}
    data = {**data, "fingerprints": saved}
    if semantics is not None and recipe["recurrentSemantics"] != semantics:
        raise ValueError("Recurrent semantics mismatch")
    critic_mode: Literal["shared", "separate"] = data.get("critic_mode", "shared")
    if critic_mode not in ("shared", "separate"):
        raise ValueError(f"Invalid checkpoint critic mode: {critic_mode}")
    if initialize_critic and (data.get("algorithm") != "bc" or critic_mode != "shared"):
        raise ValueError("Critic initialization requires a shared BC checkpoint")
    if model is None:
        model = Policy(
            StateEncoder(
                tuple(recipe["blockIds"]),
                data["hiddenDim"],
                recipe["recurrentSemantics"],
                omit_projectile_owner_emb=recipe.get("omitProjectileOwnerEmb", False),
            ),
            critic_mode=critic_mode,
            char_id=recipe.get("charId", 5),
            macro_mode=recipe["macroMode"],
        )
    if not initialize_critic and model.critic_mode != critic_mode:
        raise ValueError(
            f"Checkpoint critic mode mismatch: saved {critic_mode}, requested {model.critic_mode}"
        )
    model.obs_delay_frames = delay
    model.basic_hold_cadence = cadence
    model.hold_cadence = hold
    expected = _metadata(model, expected_fingerprints)
    if "obsDelayFrames" in recipe:
        expected["recipe"]["obsDelayFrames"] = delay
    if "basicHoldCadence" in recipe:
        expected["recipe"]["basicHoldCadence"] = cadence
    if "modelFingerprint" not in data:
        # Pre-v3 checkpoints are still fully checked field by field.
        del expected["modelFingerprint"]
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint metadata mismatch")
    load_weights(model, data["weights"], initialize_critic=initialize_critic)
    if any(data.get(key) != value for key, value in normalization(model).items()):
        raise ValueError("Checkpoint normalization mismatch")
    if initialize_critic:
        if model.critic_encoder is not None:
            critic = deepcopy(model.encoder)
            critic.gru.flatten_parameters()
            assert _storage_ids(model.encoder).isdisjoint(_storage_ids(critic))
            model.critic_encoder = critic
        with torch.no_grad():
            for parameter in model.value_head.parameters():
                parameter.zero_()
    return model


def _storage_ids(encoder: StateEncoder) -> set[int]:
    return {
        tensor.untyped_storage().data_ptr()
        for tensor in (*encoder.parameters(), *encoder.buffers())
        if tensor.numel()
    }


def load_weights(
    model: Policy, weights: dict[str, torch.Tensor], *, initialize_critic: bool = False
) -> None:
    """旧检查点使用 GRUCell 的参数名，加载时补上单层 GRU 的层号。"""
    state = weights.copy()
    for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
        key = "encoder.gru." + name
        if key in state and key + "_l0" not in state:
            state[key + "_l0"] = state.pop(key)
    if initialize_critic and model.critic_encoder is not None:
        # A BC checkpoint has actor weights and an unused value head.
        state = {key: value for key, value in state.items() if not key.startswith("value_head.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        expected_missing = {
            key for key in model.state_dict() if key.startswith(("critic_encoder.", "value_head."))
        }
        if set(missing) != expected_missing or unexpected:
            raise ValueError(f"BC checkpoint weights mismatch: {missing=}, {unexpected=}")
    else:
        model.load_state_dict(state, strict=True)
    _validate_encoder(model.encoder, state, "encoder.")
    if not initialize_critic and model.critic_encoder is not None:
        _validate_encoder(model.critic_encoder, state, "critic_encoder.")


def _validate_encoder(encoder: StateEncoder, state: dict[str, torch.Tensor], prefix: str) -> None:
    encoder.gru.flatten_parameters()
    for group in encoder.groups:
        if state[f"{prefix}embeddings.{group.name}.weight"][0].count_nonzero():
            raise ValueError("Invalid embedding padding")
    if not (
        encoder.denseMean.isfinite().all()
        and encoder.denseStd.isfinite().all()
        and (encoder.denseStd >= 0.001).all()
    ):
        raise ValueError("Invalid normalization")


def export_weights(model: Policy, path: Path) -> None:
    """按 JsMacroBackend 的命名导出 JSON，省去价值头和辅助头。"""
    weights = {}
    for key, tensor in model.state_dict().items():
        if not key.startswith(("encoder.", "macro_head.", "delay_head.")) or key.startswith(
            "encoder.dense"
        ):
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
            {
                **metadata(model),
                "obsDelayFrames": model.obs_delay_frames,
                **normalization(model),
                "weights": weights,
            },
            allow_nan=False,
        ),
        encoding="utf8",
    )
