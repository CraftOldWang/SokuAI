# 链路 2｜将录像按 set 分入训练集或验证集，同组的回合和视角共享分区。
# 先排序去重再按种子打乱；验证集取约五分之一，至少保留一组。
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
