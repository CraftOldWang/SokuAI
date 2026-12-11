# 链路 3 旧版 2C 跳跃控制器的拟合脚本：从妖梦进入 2C 时的状态估计跳跃方向和时机。
# 拟合结果供逐帧策略的专用控制器使用。
"""Fit a local conditional distribution of jump direction and timing at Youmu 2C entry."""

import json
from pathlib import Path

import numpy as np

DATA = Path("output/ml-data/youmu-mirror-v2")
MODELS = Path("output/ml-models")
BASE = "youmu_bc_gru_v2"


def read_bouts():
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf8"))
    moves = np.memmap(DATA / "acts.i16", dtype="<i2", mode="r").reshape(-1, 2)[:, 0]
    own = np.memmap(DATA / "self.f32", dtype="<f4", mode="r").reshape(-1, meta["selfDim"])
    env = np.memmap(DATA / "env.f32", dtype="<f4", mode="r").reshape(-1, meta["envDim"])
    rows = []
    censored = 0
    for ep in meta["episodes"]:
        lo = ep["start"]
        hi = lo + ep["length"]
        for start in (
            lo + 1 + np.flatnonzero((moves[lo + 1 : hi] == 412) & (moves[lo : hi - 1] != 412))
        ):
            end = start + 1
            while end < hi and moves[end] == 412:
                end += 1
            # Hits interrupt the demonstration before the intended exit is observable.
            if end == hi or 50 <= moves[end] < 200:
                censored += 1
                continue
            dest = int(moves[end])
            jump = dest if dest in (208, 209, 210) else 0
            context = [own[start, 5], *env[start, :4]]
            rows.append((context, jump, int(end - start), ep["replayId"], ep["group"]))
    return rows, censored


def weights(distance, bandwidth):
    energy = -0.5 * distance / bandwidth**2
    w = np.exp(energy - energy.max())
    return 0.95 * w / w.sum() + 0.05 / len(w)


def main():
    split = json.loads((MODELS / f"{BASE}_metrics.json").read_text(encoding="utf8"))
    rows, censored = read_bouts()
    train = [r for r in rows if r[4] not in split["valGroups"]]
    val = [r for r in rows if r[4] in split["valGroups"]]
    x = np.asarray([r[0] for r in train], dtype=float)
    scale = np.maximum(x.std(axis=0), 0.05)
    labels = np.array([r[1] for r in train])
    ages = np.array([r[2] for r in train])
    ids = np.array([r[3] for r in train])

    def distance(context):
        return np.square((context - x) / scale).sum(axis=1)

    def cv_loss(bw):
        losses = []
        for context, label, age, replay_id, _ in train:
            keep = ids != replay_id
            w = weights(distance(context)[keep], bw)
            same = labels[keep] == label
            # Select bandwidth on human exits, giving credit to nearby jump times.
            credit = np.exp(-np.abs(ages[keep] - age) / 4) if label else 1
            losses.append(-np.log(max(1e-8, np.sum(w * same * credit))))
        return np.mean(losses)

    bw = min([0.35, 0.7, 1.4, 2.8, 5.6], key=cv_loss)
    choices = [0, 208, 209, 210]
    hits = majority_hits = 0
    delay_errors = []
    for context, label, age, _, _ in val:
        w = weights(distance(context), bw)
        prediction = max(choices, key=lambda c: w[labels == c].sum())
        hits += int(prediction == label)
        majority_hits += int(max(choices, key=lambda c: np.sum(labels == c)) == label)
        if label and np.any(labels == label):
            mask = labels == label
            order = np.argsort(ages[mask])
            cum = w[mask][order].cumsum()
            median = ages[mask][order][np.searchsorted(cum, cum[-1] / 2)]
            delay_errors.append(abs(age - median))
    tag = "youmu_bc_v2_2c_jump"
    policy = dict(
        arch="youmu-2c-jump",
        base=BASE + ".json",
        version=tag,
        scale=scale.tolist(),
        bandwidth=bw,
        examples=[[list(map(float, r[0])), r[1], r[2]] for r in train],
    )
    report = dict(
        train=len(train),
        heldOut=len(val),
        interruptedOrTruncated=censored,
        valGroups=split["valGroups"],
        bandwidth=bw,
        correct=hits,
        majorityCorrect=majority_hits,
        timingMAEGivenHumanDirection=float(np.mean(delay_errors)),
        heldOutJumps=len(delay_errors),
        trainExitCounts={c: int(sum(labels == c)) for c in choices},
    )
    (MODELS / f"{tag}.json").write_text(json.dumps(policy), encoding="utf8")
    (MODELS / f"{tag}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
