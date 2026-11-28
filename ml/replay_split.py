"""Assign complete replay sets to the same train/validation fold."""

import json
import random
import sys


def grouped_split(groups, seed):
    groups = sorted(set(groups))
    if len(groups) < 2:
        raise ValueError("At least two distinct sets are required")
    random.Random(seed).shuffle(groups)
    n = max(1, round(len(groups) * 0.2))
    return {"seed": seed, "trainSets": sorted(groups[n:]), "valSets": sorted(groups[:n])}


if __name__ == "__main__":
    print(json.dumps(grouped_split(json.load(sys.stdin), 7)))
