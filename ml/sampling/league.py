"""冻结对手的采样和计分。每局按名字结算，截断不进入胜率。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal

from .opponents import OpponentPool


@dataclass(frozen=True)
class LeagueMember:
    """同一权重可有多组独立温度和卡组。名称是记分单位。"""

    path: str
    charId: int
    role: Literal["anchor", "history", "exploiter", "style"]
    temperature: float = 0.55
    delayTemperature: float | None = None
    deck: list[int] | None = None
    plannerMode: Literal["static", "forecast"] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, str)
            or not self.path.endswith(".json")
            or type(self.charId) is not int
            or not 0 <= self.charId < 20
        ):
            raise ValueError("Invalid league member path or charId")
        if self.role not in ("anchor", "history", "exploiter", "style") or self.plannerMode not in (
            None,
            "static",
            "forecast",
        ):
            raise ValueError("Invalid league role or plannerMode")
        if self.path.endswith(".tactic.json") and (
            self.role != "exploiter"
            or self.temperature != 0
            or self.delayTemperature is not None
            or self.deck is not None
            or self.plannerMode is not None
        ):
            raise ValueError("Frozen tactics cannot be overridden")
        for value in (
            self.temperature,
            self.temperature if self.delayTemperature is None else self.delayTemperature,
        ):
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError("Invalid league temperature")
        if self.deck is not None and (
            not isinstance(self.deck, list)
            or len(self.deck) != 20
            or any(
                type(c) is not int or not 0 <= c < 256 or self.deck.count(c) > 4 for c in self.deck
            )
        ):
            raise ValueError("Invalid league deck")


def parse_roster(raw: object, mix: Mapping[str, float]) -> dict[str, LeagueMember]:
    if not isinstance(raw, dict) or not raw or raw.keys() != mix.keys():
        raise ValueError("League roster must match opponentMix")
    output = {}
    for name, entry in raw.items():
        if not re.fullmatch(
            r"(?:anchor|history|exploiter|style)-[a-zA-Z0-9_-]+", name
        ) or not isinstance(entry, dict):
            raise ValueError("Invalid league member")
        try:
            member = LeagueMember(**entry)
        except TypeError as error:
            raise ValueError("Malformed league member") from error
        if not name.startswith(member.role + "-"):
            raise ValueError("League role mismatch")
        output[name] = member
    return output


@dataclass
class Results:
    win: int = 0
    loss: int = 0
    draw: int = 0
    truncated: int = 0

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("Invalid league counts")

    @property
    def estimate(self) -> float:
        # 加一胜一负，避免只打了一局就把权重推到极端。平局按半胜。
        return (self.win + 0.5 * self.draw + 1) / (self.win + self.loss + self.draw + 2)


class League:
    """各组的基础权重由组内人数均分。每次更新只改变后续新开的比赛。"""

    def __init__(
        self,
        members: dict[str, LeagueMember],
        base: dict[str, float],
        pfsp: bool,
        state: dict[str, Any] | None = None,
    ):
        if not members or members.keys() != base.keys():
            raise ValueError("League roster mismatch")
        self.members = members
        self.base = base.copy()
        self.pfsp = pfsp
        self.results = {k: Results() for k in members}
        if state is not None:
            if (
                state.get("members") != self.roster()
                or state.get("base") != self.base
                or state.get("pfsp") != pfsp
                or state["results"].keys() != members.keys()
            ):
                raise ValueError("Incompatible league checkpoint")
            self.results = {k: Results(**v) for k, v in state["results"].items()}

    def roster(self) -> dict[str, dict[str, Any]]:
        return {k: asdict(m) for k, m in self.members.items()}

    def record(self, name: str, outcome: str) -> None:
        row = self.results[name]
        if outcome == "win":
            row.win += 1
        elif outcome == "loss":
            row.loss += 1
        elif outcome == "draw":
            row.draw += 1
        elif outcome == "truncated":
            row.truncated += 1
        else:
            raise ValueError("Unknown match outcome")

    def weights(self) -> dict[str, float]:
        raw = {
            k: w * (0.1 + (1 - self.results[k].estimate) ** 2 if self.pfsp else 1)
            for k, w in self.base.items()
        }
        total = sum(raw.values())
        return {k: w / total for k, w in raw.items()}

    def pool(self) -> OpponentPool:
        return OpponentPool(self.weights())

    def state_dict(self) -> dict[str, Any]:
        return {
            "members": self.roster(),
            "base": self.base,
            "pfsp": self.pfsp,
            "results": {k: asdict(r) for k, r in self.results.items()},
            "probabilities": self.weights(),
        }
