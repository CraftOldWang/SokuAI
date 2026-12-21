"""【ml/train/recipes/ 配方层】
读取并校验训练配置，统一三个算法对字段和数值范围的要求。
通过网络布局、工作进程协议和采样池检查配置，再交给课程和训练器使用。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Literal

from contracts import RecurrentSemantics, load_action_contract, load_worker_protocol_contract
from ml.datasets.demo_windows import POOLS
from ml.networks import create_layout
from ml.sampling import OpponentPool, lua_difficulties
from ml.sampling.league import LeagueMember, parse_roster

Algorithm = Literal["bc", "ppo", "grpo"]
AdamWBackend = Literal["scalar", "foreach", "fused"]
TERMS = {"winLoss", "damage", "spiritGuard", "combat"}


@dataclass(frozen=True)
class DemoMacroClassWeights:
    """An empty recipe object enables these weights. Omission keeps uniform CE."""

    wait_cycle_only: float = 0.05
    wait_other: float = 0.25
    movement: float = 1.0
    attack_cancel: float = 2.0
    finisher: float = 3.0


@dataclass(frozen=True)
class Recipe:
    """一次训练的配置，包含算法、观测块顺序、循环规则、奖励项、抽样权重与优化参数。"""

    schemaVersion: int
    algorithm: Algorithm
    blockIds: tuple[str, ...]
    rewardTerms: tuple[str, ...]
    recurrentSemantics: RecurrentSemantics
    opponentMix: dict[str, float]
    luaDifficulties: dict[str, float]
    sourceType: str
    hiddenDim: int
    learningRate: float
    gamma: float
    seed: int
    batchSize: int
    groupSize: int
    clip: float
    gaeLambda: float
    optimizer: Literal["adamw", "sgd"] = "adamw"
    updates: int = 1
    stepsPerUpdate: int = 64
    workers: int = 2
    envsPerWorker: int = 2
    epochs: int = 2
    device: Literal["auto", "cpu", "cuda"] = "auto"
    datasetPath: str = ""
    snapshotPoolPath: str = ""
    snapshotPoolSha256: str = ""
    deckPolicy: Literal["default", "mainstream", "modern", "god"] = "mainstream"
    initWeights: str = ""
    allowFailedBcGate: bool = False
    frozenOpponents: tuple[str, ...] = ()
    horizonFrames: int = 3600
    entropyCoef: float = 0.01
    valueCoef: float = 0.5
    klCoef: float = 0.0
    saveEvery: int = 10
    quietCooldownMs: int = 0
    bcLanes: int = 64
    bcWindowSteps: int = 64
    weightDecay: float = 1e-4
    delayLossWeight: float = 0.5
    waitWeight: float = 1.0
    classWeights: tuple[float, ...] = ()
    freshStartRatio: float = 0.2
    snapshotCategory: str = ""
    opponentTemperature: float = 0.55
    opponentPlannerMode: Literal["forecast", "static"] = "forecast"
    youmuPlannerMode: Literal["forecast", "static"] = "forecast"
    minibatchSize: int = 1024
    gaeMode: Literal["frame", "decision"] = "frame"
    criticMode: Literal["shared", "separate"] = "shared"
    lookaheadBlockSize: int = 0
    adamwBackend: AdamWBackend = "scalar"
    snapshotSamplingMode: Literal["with_replacement", "quota_bag"] = "with_replacement"
    snapshotCategoryQuotas: dict[str, float] | None = None
    snapshotCharacterQuotas: dict[str, float] | None = None
    snapshotMaxFrames: int | None = None
    snapshotLuaFallback: bool = False
    resumeWithNewMix: bool = False
    demoPath: str = ""
    demoCoef: float = 0.0
    demoBatchSize: int = 32
    demoDelayWeight: float = 1.0
    demoSeed: int = 221
    demoPoolWeights: dict[str, float] | None = None
    criticLr: float | None = None
    criticMaxGradNorm: float = 1.0
    demoMacroClassWeights: DemoMacroClassWeights | None = None
    demoBurnInSteps: int = 10
    obsDelayFrames: int = 0
    basicHoldCadence: int = 1
    holdCadence: int = 4
    damageTakenWeight: float = 1.0
    charId: int = 5
    macroMode: Literal["youmu", "generic"] = "youmu"
    leagueMembers: dict[str, LeagueMember] | None = None
    pfsp: bool = False
    omitProjectileOwnerEmb: bool = False
    bcStatefulWindows: bool = False
    bcRepeatWeight: float = 1.0
    ampDtype: Literal["none", "bf16"] = "none"
    immediateRefill: bool = False
    asyncRolloutOverlap: bool = False

    @property
    def carry_bc_state(self) -> bool:
        """Preserve continuous match memory for legacy recipes."""
        return self.bcStatefulWindows or not self.recurrentSemantics["resetOnRound"]


def parse_recipe(data: object) -> Recipe:
    """将配置对象校验为 Recipe，schemaVersion 必须是整数 1，缺省训练选项沿用默认值。

    核对观测布局、奖励项、循环规则、抽样权重和超参数范围，未知字段也会报错。
    """
    if isinstance(data, dict):
        defaults = {f.name: f.default for f in fields(Recipe) if f.default is not MISSING}
        data = {**defaults, "frozenOpponents": [], "classWeights": [], **data}
    if not isinstance(data, dict) or data.keys() != {f.name for f in fields(Recipe)}:
        raise ValueError("Missing or unknown recipe fields")
    if type(data["schemaVersion"]) is not int or data["schemaVersion"] != 1:
        raise ValueError("Unsupported schemaVersion")
    if data["optimizer"] not in ("adamw", "sgd"):
        raise ValueError("Unknown optimizer")
    if data["adamwBackend"] not in ("scalar", "foreach", "fused"):
        raise ValueError("Unknown AdamW backend")
    if data["ampDtype"] not in ("none", "bf16"):
        raise ValueError("Invalid ampDtype")
    for key in ("immediateRefill", "asyncRolloutOverlap"):
        if type(data[key]) is not bool:
            raise ValueError("Invalid " + key)
    if data["algorithm"] != "ppo" and (
        data["ampDtype"] != "none" or data["immediateRefill"] or data["asyncRolloutOverlap"]
    ):
        raise ValueError("AMP and rollout speedups require PPO")
    if data["gaeMode"] not in ("frame", "decision"):
        raise ValueError("Invalid gaeMode")
    for key in ("opponentPlannerMode", "youmuPlannerMode"):
        if data[key] not in ("forecast", "static"):
            raise ValueError("Invalid " + key)
    if data["algorithm"] not in ("bc", "ppo", "grpo"):
        raise ValueError("Unknown algorithm")
    if type(data["obsDelayFrames"]) is not int or not 0 <= data["obsDelayFrames"] <= 30:
        raise ValueError("Invalid obsDelayFrames")
    if type(data["charId"]) is not int or not 0 <= data["charId"] < 20:
        raise ValueError("Invalid charId")
    if data["macroMode"] not in ("youmu", "generic") or (
        data["macroMode"] == "youmu" and data["charId"] != 5
    ):
        raise ValueError("Incompatible macroMode and charId")
    if data["criticMode"] not in ("shared", "separate"):
        raise ValueError("Invalid criticMode")
    if data["criticMode"] == "separate" and data["algorithm"] != "ppo":
        raise ValueError("criticMode 'separate' requires PPO")
    for key in ("criticLr", "criticMaxGradNorm"):
        value = data[key]
        if key == "criticLr" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid " + key)
        if key == "criticLr" and value > 1:
            raise ValueError("Invalid criticLr")
        if data["criticMode"] != "separate" and (key == "criticLr" or value != 1):
            raise ValueError(f"{key} requires criticMode 'separate'")
    for key in (
        "bcStatefulWindows",
        "allowFailedBcGate",
        "snapshotLuaFallback",
        "resumeWithNewMix",
    ):
        if type(data[key]) is not bool:
            raise ValueError("Invalid " + key)
    repeat = data["bcRepeatWeight"]
    if type(repeat) not in (float, int) or not 0 <= repeat <= 1:
        raise ValueError("Invalid bcRepeatWeight")
    if data["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("Invalid device")
    if data["deckPolicy"] not in ("default", "mainstream", "modern", "god"):
        raise ValueError("Invalid deckPolicy")
    for key in (
        "datasetPath",
        "demoPath",
        "snapshotPoolPath",
        "snapshotPoolSha256",
        "initWeights",
        "snapshotCategory",
    ):
        if type(data[key]) is not str:
            raise ValueError("Invalid " + key)
    if data["snapshotPoolSha256"] and (
        not data["snapshotPoolPath"] or not re.fullmatch("[a-f0-9]{64}", data["snapshotPoolSha256"])
    ):
        raise ValueError("Invalid snapshotPoolSha256")
    if data["snapshotSamplingMode"] not in ("with_replacement", "quota_bag"):
        raise ValueError("Invalid snapshotSamplingMode")
    for key in ("snapshotCategoryQuotas", "snapshotCharacterQuotas"):
        quotas = data[key]
        if quotas is not None and (
            data["snapshotSamplingMode"] != "quota_bag"
            or not isinstance(quotas, dict)
            or any(
                not isinstance(name, str)
                or not name
                or (key == "snapshotCharacterQuotas" and name not in map(str, range(20)))
                or type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight <= 0
                for name, weight in quotas.items()
            )
        ):
            raise ValueError("Invalid " + key)
    weight = data["damageTakenWeight"]
    if type(weight) not in (float, int) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("Invalid damageTakenWeight")
    cap = data["snapshotMaxFrames"]
    if cap is not None and (type(cap) is not int or not 1 <= cap < 2**53):
        raise ValueError("Invalid snapshotMaxFrames")
    for key in ("blockIds", "rewardTerms", "frozenOpponents"):
        seq = data[key]
        if (
            not isinstance(seq, list)
            or not all(isinstance(x, str) for x in seq)
            or len(set(seq)) != len(seq)
        ):
            raise ValueError("Invalid " + key)
    if any(not name.endswith(".json") for name in data["frozenOpponents"]):
        raise ValueError("Expected .json frozen opponents")
    create_layout(tuple(data["blockIds"]))
    if type(data["omitProjectileOwnerEmb"]) is not bool or (
        data["omitProjectileOwnerEmb"] and "projectiles" not in data["blockIds"]
    ):
        raise ValueError("Invalid omitProjectileOwnerEmb")
    if set(data["rewardTerms"]) - TERMS or (data["algorithm"] != "bc" and not data["rewardTerms"]):
        raise ValueError("Invalid reward terms")
    semantics = data["recurrentSemantics"]
    if (
        not isinstance(semantics, dict)
        or semantics.keys() != load_worker_protocol_contract().recurrentSemantics.keys()
        or not all(type(x) is bool for x in semantics.values())
    ):
        raise ValueError("Incompatible RecurrentSemantics")
    if data["sourceType"] not in ("human_replay", "synthetic_drill", "self_play"):
        raise ValueError("Unknown sourceType")
    for k in ("opponentMix", "luaDifficulties"):
        mix = data[k]
        if not isinstance(mix, dict) or not all(
            isinstance(n, str) and type(w) in (int, float) for n, w in mix.items()
        ):
            raise ValueError("Invalid " + k)
    OpponentPool(data["opponentMix"])
    if type(data["pfsp"]) is not bool or (data["pfsp"] and data["leagueMembers"] is None):
        raise ValueError("PFSP requires leagueMembers")
    if data["leagueMembers"] is not None:
        if (
            data["algorithm"] != "ppo"
            or data["snapshotPoolPath"]
            or data["snapshotSamplingMode"] != "with_replacement"
        ):
            raise ValueError("League members require fresh-match PPO with replacement")
        data["leagueMembers"] = parse_roster(data["leagueMembers"], data["opponentMix"])
    lua_difficulties(data["luaDifficulties"])
    weights = data["classWeights"]
    if not isinstance(weights, list) or (
        weights
        and (
            len(weights) != len(load_action_contract().macroNames)
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in weights)
        )
    ):
        raise ValueError("Invalid classWeights")
    data["classWeights"] = tuple(weights)
    for k in (
        "entropyCoef",
        "valueCoef",
        "klCoef",
        "weightDecay",
        "delayLossWeight",
        "demoCoef",
        "demoDelayWeight",
        "waitWeight",
        "opponentTemperature",
    ):
        v = data[k]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("Invalid " + k)
    for k in (
        "seed",
        "demoSeed",
        "basicHoldCadence",
        "holdCadence",
        "demoBatchSize",
        "demoBurnInSteps",
        "batchSize",
        "minibatchSize",
        "bcLanes",
        "bcWindowSteps",
        "hiddenDim",
        "groupSize",
        "updates",
        "stepsPerUpdate",
        "workers",
        "envsPerWorker",
        "epochs",
        "horizonFrames",
        "saveEvery",
        "quietCooldownMs",
        "lookaheadBlockSize",
    ):
        if type(data[k]) is not int or data[k] < (
            0
            if k in ("seed", "demoSeed", "demoBurnInSteps", "quietCooldownMs", "lookaheadBlockSize")
            else 2
            if k == "groupSize"
            else 1
        ):
            raise ValueError("Invalid " + k)
    if data["demoCoef"] > 0 and (data["algorithm"] != "ppo" or not data["demoPath"].strip()):
        raise ValueError("Positive demoCoef requires PPO and demoPath")
    if type(data["holdCadence"]) is not int or data["holdCadence"] not in (
        (1, 4) if data["macroMode"] == "generic" else (4,)
    ):
        raise ValueError("Invalid holdCadence")
    if data["macroMode"] == "generic" and data["demoCoef"]:
        raise ValueError("Youmu combo demos require youmu macroMode")
    classes = data["demoMacroClassWeights"]
    if classes is not None:
        if (
            not isinstance(classes, dict)
            or classes.keys() - {f.name for f in fields(DemoMacroClassWeights)}
            or any(
                type(w) not in (int, float) or not math.isfinite(w) or w < 0
                for w in classes.values()
            )
        ):
            raise ValueError("Invalid demoMacroClassWeights")
        data["demoMacroClassWeights"] = DemoMacroClassWeights(**classes)
    pools = data["demoPoolWeights"]
    if pools is not None and (
        not isinstance(pools, dict)
        or any(
            name not in POOLS
            or type(weight) not in (int, float)
            or not math.isfinite(weight)
            or weight < 0
            for name, weight in pools.items()
        )
        or not any(pools.get(name, 1) > 0 for name in POOLS)
    ):
        raise ValueError("Invalid demoPoolWeights")
    if data["adamwBackend"] != "scalar" and (
        data["optimizer"] != "adamw"
        or data["algorithm"] != "ppo"
        or data["device"] == "cpu"
        or not data["lookaheadBlockSize"]
    ):
        raise ValueError("CUDA AdamW backends require PPO with lookahead enabled")
    for k in ("learningRate", "clip", "gamma", "gaeLambda", "freshStartRatio"):
        v = data[k]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not 0 <= v <= 1
            or (k in ("clip", "learningRate") and not v)
        ):
            raise ValueError("Invalid " + k)
    data["frozenOpponents"] = tuple(data["frozenOpponents"])
    return Recipe(
        **{**data, "blockIds": tuple(data["blockIds"]), "rewardTerms": tuple(data["rewardTerms"])}
    )


def load_recipe(path: Path) -> Recipe:
    """从 path 读取 UTF-8 JSON 并执行完整配方校验，便于在启动训练前发现配置错误。"""
    return parse_recipe(json.loads(path.read_text(encoding="utf8")))


def starter(algorithm: Algorithm) -> Recipe:
    """按算法名读取本包随附的 youmu_<算法>_v1.json，并执行与外部配方相同的校验。"""
    return load_recipe(Path(__file__).with_name(f"youmu_{algorithm}_v1.json"))
