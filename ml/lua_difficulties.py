# 链路 4 · Lua 对手难度抽样配置。parse_mix 将逗号分隔的“难度:权重”解析为有序列表，要求名称唯一且权重为有限正数。
import argparse
import math


DIFFICULTIES = ("normal", "hard", "super", "human", "easy")
# 默认抽样覆盖四档，easy 可通过显式配置加入。
DEFAULT_MIX = "normal:0.35,hard:0.30,super:0.20,human:0.15"


def parse_mix(text):
    try:
        items = [
            (name, float(weight))
            for name, weight in (entry.split(":") for entry in text.split(","))
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated difficulty:weight pairs") from exc
    if (
        not items
        or len({name for name, _ in items}) != len(items)
        or any(
            name not in DIFFICULTIES or not math.isfinite(weight) or weight <= 0
            for name, weight in items
        )
    ):
        raise argparse.ArgumentTypeError(
            "Each Lua difficulty must appear at most once, with positive finite weight"
        )
    return items
