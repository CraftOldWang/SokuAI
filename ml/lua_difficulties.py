import argparse
import math


DIFFICULTIES = ("normal", "hard", "super", "human", "easy")
DEFAULT_MIX = "normal:0.35,hard:0.30,super:0.20,human:0.15"


def parse_mix(text):
    try:
        items = [(name, float(weight)) for name, weight in (entry.split(":") for entry in text.split(","))]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated difficulty:weight pairs") from exc
    if not items or len({name for name, _ in items}) != len(items) or any(
            name not in DIFFICULTIES or not math.isfinite(weight) or weight <= 0 for name, weight in items):
        raise argparse.ArgumentTypeError("Each Lua difficulty must appear at most once, with positive finite weight")
    return items
