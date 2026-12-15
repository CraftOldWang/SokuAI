"""用模拟器确认的切卡时机拟合 WAIT 的二元分类器，保留其他参数及真实训练局面的原策略分布。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from ml.datasets.replay_split import grouped_split
from ml.networks import Policy, export_weights, load_checkpoint, save_checkpoint
from ml.networks.policy import CYCLE_HAND, MACROS


@torch.no_grad()
def encode(model: Policy, dense: Tensor, tokens: Tensor) -> Tensor:
    """样本为一局的独立前缀，批次尾部的填充不参与监督。"""
    batch, steps = dense.shape[:2]
    reset = torch.zeros(steps, batch, dtype=torch.bool)
    x, _ = model.encoder.sequence(
        dense.transpose(0, 1), tokens.transpose(0, 1), model.encoder.initial(batch), reset
    )
    return x.transpose(0, 1)


@torch.no_grad()
def examples(model: Policy, folder: Path, split: str) -> tuple[Tensor, Tensor, float]:
    parts = []
    targets = []
    errors = []
    assert model.cycle_head is not None
    with (folder / "examples.jsonl").open(encoding="utf8") as source:
        rows = [e["obs"] for line in source if (e := json.loads(line))["split"] == split]
    for i in range(0, len(rows), 64):
        batch = rows[i : i + 64]
        width = max(map(len, batch))
        pad = [s + [s[-1]] * (width - len(s)) for s in batch]
        x = encode(
            model,
            torch.tensor([[item["dense"] for item in s] for s in pad], dtype=torch.float32),
            torch.tensor([[item["tokens"] for item in s] for s in pad], dtype=torch.long),
        )
        labels = torch.tensor([[o["label"] for o in s] + [-1] * (width - len(s)) for s in batch])
        score = torch.tensor([[o["score"] for o in s] for s in pad], dtype=torch.float32)
        keep = labels >= 0
        if not keep.any():
            continue
        h = x[keep]
        errors.append(float((model.cycle_head(h)[:, 0] - score[keep]).abs().max()))
        parts.append(h)
        targets.append(labels[keep].float())
    if not parts or max(errors) > 2e-4:
        raise ValueError("No samples or inference drift")
    return torch.cat(parts), torch.cat(targets), max(errors)


@torch.no_grad()
def duel_examples(
    model: Policy, folder: Path, split: str, expected: str
) -> tuple[Tensor, Tensor, float]:
    """从每小局开头重放全部决策，保留成功取消的局面，核对采集时的 JS 分数。"""
    info = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    if info["sourceSha256"] != expected or info.get("teacher") is not True:
        raise ValueError("Duel examples require the same policy and teaching run")
    if (
        model.cycle_head is None
        or not model.encoder.semantics["resetOnRound"]
        or model.encoder.semantics["observeForcedSpan"]
    ):
        raise ValueError("Expected a round-resetting cycle policy")
    layout = model.encoder.layout
    rows = info["rows"]

    def column(name: str, dtype: str, width: int) -> npt.NDArray[np.generic]:
        path = folder / name
        if rows <= 0 or path.stat().st_size != rows * width * 4:
            raise ValueError("Invalid duel column length")
        return np.memmap(path, mode="r", dtype=dtype, shape=(rows, width))

    dense = column("dense.f32", "<f4", layout.dense_dim + layout.capacity)
    tokens = column("tokens.i32", "<i4", layout.token_dim)
    actors = [r["sha256"] for r in info["rivals"]]
    if len(set(actors)) != len(actors):
        raise ValueError("Overlapping training and validation opponents")
    parts: list[Tensor] = []
    labels: list[float] = []
    scores: list[float] = []
    offset = 0
    for episode in info["episodes"]:
        first, length = episode["start"], episode["length"]
        offset += length
        if first + length != offset or length < 1 or offset > rows:
            raise ValueError("Discontinuous duel prefix")
        rival, pair = divmod(episode["randomSeed"] - info["seed"], 1000)
        if not (
            0 <= rival < len(actors)
            and pair < info["games"] // 2
            and info["rivals"][rival]["split"] == episode["split"]
        ):
            raise ValueError("Duel partition mismatch")
        if episode["split"] != split:
            continue
        examples = episode["labels"]
        indices = [x["row"] for x in examples]
        if (
            not indices
            or sorted(set(indices)) != indices
            or indices[0] < 0
            or indices[-1] != length - 1
        ):
            raise ValueError("Invalid duel supervision indices")
        hidden = model.encoder.initial(1)
        for start in range(0, length, 512):
            stop = min(length, start + 512)
            source = slice(first + start, first + stop)
            h, hidden = model.encoder.sequence(
                torch.tensor(dense[source])[:, None, :],
                torch.tensor(tokens[source], dtype=torch.long)[:, None, :],
                hidden,
                torch.zeros(stop - start, 1, dtype=torch.bool),
            )
            keep = [x for x in examples if start <= x["row"] < stop]
            for item in keep:
                if item["label"] != int(item["slot"] > 0) or not 0 <= item["slot"] < 5:
                    raise ValueError("Invalid duel label")
                labels.append(item["label"])
                scores.append(item["score"])
            if keep:
                parts.append(h[[x["row"] - start for x in keep], 0])
    if offset != rows or not parts:
        raise ValueError("Missing duel prefixes")
    x = torch.cat(parts)
    error = float((model.cycle_head(x)[:, 0] - torch.tensor(scores)).abs().max())
    if not 0 <= error < 2e-4:
        raise ValueError(f"Duel inference mismatch: {error}")
    return x, torch.tensor(labels, dtype=torch.float32), error


@torch.no_grad()
def train_context(model: Policy, dataset: Path) -> Tensor:
    """只抽 BC 训练组。排除 623C，普通局面用原模型概率做保留项。"""
    meta = json.loads((dataset / "meta.json").read_text(encoding="utf8"))
    if not meta.get("cycleHead") or meta["layoutFingerprint"] != model.encoder.layout.fingerprint:
        raise ValueError("Expected same cycle BC layout")
    groups = [e["group"] for e in meta["episodes"]]
    split = json.loads((dataset / "split.json").read_text(encoding="utf8"))
    if split != grouped_split(groups, split["seed"]):
        raise ValueError("BC split mismatch")
    train = set(split["trainSets"])
    lengths = meta["totalMacroSteps"]
    rng = random.Random(634)
    starts = []
    for e in meta["episodes"]:
        if e["group"] in train and e["length"] >= 96:
            starts.append(e["start"] + rng.randint(0, e["length"] - 96))
    rng.shuffle(starts)
    ix = np.asarray(starts[:256])[:, None] + np.arange(96)[None, :]

    def select(file: str, dtype: str, width: int) -> Tensor:
        return torch.from_numpy(
            np.memmap(dataset / file, mode="r", dtype=dtype, shape=(lengths, width))[ix]
        )

    layout = model.encoder.layout
    dense = select("dense.f32", "<f4", layout.dense_dim + layout.capacity)
    tokens = select("tokens.i32", "<i4", layout.token_dim).long()
    mask = select("macro_masks.u8", "u1", MACROS)[:, :, CYCLE_HAND].bool()
    flags = select("flags.u8", "u1", 1).squeeze(-1)
    action = select("acts.i16", "<i2", 2)[:, :, 0]
    mask &= (flags & 8 == 0) & (action != 521)
    mask[:, :24] = False
    hidden = []
    for j in range(0, len(ix), 32):
        sl = slice(j, j + 32)
        x, _ = model.encoder.sequence(
            dense[sl].transpose(0, 1),
            tokens[sl].transpose(0, 1),
            model.encoder.initial(len(dense[sl])),
            torch.zeros(96, len(dense[sl]), dtype=torch.bool),
            (flags[sl] & 8 != 0).T,
        )
        hidden.append(x.transpose(0, 1)[mask[sl]])
    return torch.cat(hidden)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "examples", "dataset", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument(
        "--duels", type=Path, help="Additional 623C examples from complete round prefixes"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.out
    if root.exists():
        raise ValueError("Use a fresh output folder")
    meta = json.loads((args.examples / "meta.json").read_text(encoding="utf8"))
    if (
        hashlib.sha256((args.source / "actor.json").read_bytes()).hexdigest()
        != meta["sourceSha256"]
    ):
        raise ValueError("Examples are tied to a different source policy")
    model = load_checkpoint(args.source / "checkpoint.pt").eval().requires_grad_(False)
    if model.cycle_head is None:
        raise ValueError("Missing conditional head")
    x, y, err = examples(model, args.examples, "train")
    val, t, errv = examples(model, args.examples, "validation")
    guard = train_context(model, args.dataset)

    def design(h: Tensor) -> Tensor:
        return torch.cat([h, torch.ones(len(h), 1)], 1).double()

    x, val, guard = map(design, [x, val, guard])
    duel_train = duel_val = None
    if args.duels:
        a, b, e = duel_examples(model, args.duels, "train", meta["sourceSha256"])
        c, d, f = duel_examples(model, args.duels, "validation", meta["sourceSha256"])
        if not 0 < float(b.sum()) < len(b):
            raise ValueError("Duel training needs both switching and stopping examples")
        duel_train = (design(a), b.double())
        duel_val = (design(c), d.double())
        err = max(err, e, f)
    old = torch.cat([model.cycle_head.weight[0], model.cycle_head.bias[:1]]).clone().double()
    delta = torch.zeros_like(old, requires_grad=True)
    optimizer = torch.optim.LBFGS([delta], max_iter=120, line_search_fn="strong_wolfe")
    original = guard @ old

    def objective() -> Tensor:
        optimizer.zero_grad()
        w = old + delta
        target = bce(x @ w, y.double())
        if duel_train is not None:
            real, truth = duel_train
            target = target + bce(real @ w, truth)
        stay = bce(guard @ w, original.sigmoid())
        loss = target + 20 * stay + 0.002 * delta.square().sum()
        torch.autograd.backward(loss)
        return loss

    # PyTorch 2.11 的 LBFGS.step 未标注 closure 的类型。
    optimizer.step(objective)  # type: ignore[no-untyped-call]

    def report(w: Tensor, features: Tensor = val, truth: Tensor = t) -> dict[str, float]:
        tp = ((features @ w > 0) & (truth > 0)).sum()
        return {
            "loss": float(bce(features @ w, truth.double())),
            "positives": int(truth.sum()),
            "predicted": int((features @ w > 0).sum()),
            "true_positive": int(tp),
            "context_presses": int((guard @ w > 0).sum()),
            "context_probability": float((guard @ w).sigmoid().mean()),
        }

    new = old + delta.detach()
    stats = {
        "train": len(y),
        "validation": len(t),
        "context": len(guard),
        "maxLogitError": max(err, errv),
        "before": report(old),
        "after": report(new),
        "source": meta["sourceSha256"],
    }
    if duel_train is not None and duel_val is not None:
        stats["duels"] = {
            "train": len(duel_train[1]),
            "validation": len(duel_val[1]),
            "before": report(old, *duel_val),
            "after": report(new, *duel_val),
            "manifest": hashlib.sha256((args.duels / "meta.json").read_bytes()).hexdigest(),
        }
    if not torch.isfinite(new).all():
        raise ValueError("Non-finite policy")
    model.cycle_head.weight[0].copy_(new[:-1])
    model.cycle_head.bias[0].copy_(new[-1])
    root.mkdir(parents=True)
    save_checkpoint(
        model, root / "checkpoint.pt", algorithm="ppo", source_sha256=meta["sourceSha256"]
    )
    export_weights(model, root / "actor.json")
    (root / "recipe.snapshot.json").write_bytes((args.source / "recipe.snapshot.json").read_bytes())
    (root / "report.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
