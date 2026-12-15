"""在相同验证录像上比较网络原始选择和加上主动作掩码的选择，按真实回合重放 GRU。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from ml.datasets import BCDataset
from ml.networks import Policy, load_checkpoint
from ml.networks.policy import ACTIVATE, CYCLE_HAND


def state_counts(
    counts: dict[str, Counter[str]],
    model: Policy,
    batch: BCDataset,
    states: torch.Tensor,
    real: torch.Tensor,
) -> None:
    """强制段只取导出时的首帧，假设此时额外询问一次。该步记忆不写回对局。"""
    layout = model.encoder.layout
    token = sum(w * (n or 1) for _, w, n in layout.entries[: layout.block_ids.index("actions")])
    action = batch.tokens[..., token] - 1
    hit = (50 <= action) & (action <= 96)
    guard = (150 <= action) & (action <= 166)
    neutral = (0 <= action) & (action <= 4)
    assert batch.macro_mask is not None
    forced = real & batch.forced_rows
    observed = real & batch.supervised
    # sequence_states 在被跳过的帧保存重置后的前一步隐状态。
    for kind, selected in (
        ("hitstunSkipped", forced & hit),
        ("hitstunDecision", observed & hit),
        ("guardDecision", observed & guard),
        ("neutralDecision", observed & neutral),
    ):
        if not selected.any():
            continue
        hidden = states[selected]
        if kind == "hitstunSkipped":
            x, _ = model.encoder(batch.dense[selected], batch.tokens[selected], hidden)
        else:
            x = model.encoder.out_ln(hidden)
        logits = model.macro_head(x)
        logits[:, CYCLE_HAND] = -torch.inf
        top = logits.argmax(1)
        allowed = batch.macro_mask[selected].bool()
        allowed[:, CYCLE_HAND] = False
        outside = ~allowed.gather(1, top[:, None]).squeeze(1)
        attack = (top >= 28) & (top <= ACTIVATE)
        counts.setdefault(kind, Counter()).update(
            rows=len(top),
            onlyWait=int((allowed.sum(1) == 1).sum()),
            rawWait=int((top == 0).sum()),
            rawAttack=int(attack.sum()),
            rawOutside=int(outside.sum()),
            rawAttackOutside=int((attack & outside).sum()),
        )


@torch.no_grad()
def audit(
    model: Policy,
    dataset: BCDataset,
    *,
    by_state: dict[str, Counter[str]] | None = None,
) -> dict[str, int | float]:
    if (
        not model.cycle_head
        or model.macro_mode != "youmu"
        or not model.encoder.semantics["resetOnRound"]
    ):
        raise ValueError("Expected round-resetting conditional Youmu policy")
    if by_state is not None and (
        model.encoder.semantics["observeForcedSpan"]
        or "actions" not in model.encoder.layout.block_ids
    ):
        raise ValueError("State probe requires action tokens and skipped forced spans")
    data, begin, end = dataset.sequence_bounds(True)
    order = (end - begin).argsort(descending=True)
    total = wrong = multi = multi_wrong = raw_correct = gated_correct = 0
    mass_55 = mass_1 = 0.0
    for base in range(0, len(order), 32):
        lanes = order[base : base + 32]
        first, last = begin[lanes], end[lanes]
        length = int((last - first).max())
        hidden = model.encoder.initial(len(first))
        for offset in range(0, length, 96):
            batch = data.pack_window(
                first + offset, last, min(96, length - offset), torch.device("cpu")
            )
            assert batch.episode_start is not None and batch.macro_mask is not None
            states, hidden = model.encoder.sequence_states(
                batch.dense.transpose(0, 1),
                batch.tokens.transpose(0, 1),
                hidden,
                batch.episode_start.T,
                batch.forced_rows.T,
            )
            if by_state is not None:
                real = first[:, None] + offset + torch.arange(batch.macro.shape[1]) < last[:, None]
                state_counts(by_state, model, batch, states.transpose(0, 1), real)
            x = model.encoder.out_ln(states)
            take = batch.supervised
            truth = batch.macro[take]
            logits = model.macro_head(x.transpose(0, 1)[take])
            logits[:, CYCLE_HAND] = -torch.inf
            allowed = batch.macro_mask[take].bool()
            allowed[:, CYCLE_HAND] = False
            original = logits.argmax(1)
            filtered = logits.masked_fill(~allowed, -torch.inf).argmax(1)
            blocked = original != filtered
            more = allowed.sum(1) > 1
            total += len(truth)
            wrong += int(blocked.sum())
            multi += int(more.sum())
            multi_wrong += int((blocked & more).sum())
            raw_correct += int((original == truth).sum())
            gated_correct += int((filtered == truth).sum())
            mass_55 += float((logits / 0.55).softmax(1)[~allowed].sum())
            mass_1 += float(logits.softmax(1)[~allowed].sum())
    if not total:
        raise ValueError("Empty evaluation")
    return {
        "decisions": total,
        "outside": wrong,
        "outsideRate": wrong / total,
        "multiple": multi,
        "multipleOutside": multi_wrong,
        "multipleOutsideRate": multi_wrong / max(1, multi),
        "rawAccuracy": raw_correct / total,
        "maskedAccuracy": gated_correct / total,
        "outsideMass55": mass_55 / total,
        "outsideMass1": mass_1 / total,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--by-state", action="store_true", help="Probe skipped and actual decision rows")
    p.add_argument("checkpoints", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    first = load_checkpoint(args.checkpoints[0])
    dataset = BCDataset.load(
        args.dataset,
        basic_hold_cadence=first.basic_hold_cadence,
        cycle_head=True,
        block_ids=first.encoder.layout.block_ids,
        split="val",
        seed=args.seed,
    )
    results = {}
    for path in args.checkpoints:
        model = load_checkpoint(path).eval()
        if (
            model.encoder.layout != first.encoder.layout
            or model.basic_hold_cadence != first.basic_hold_cadence
        ):
            raise ValueError("Model inputs differ")
        counts: dict[str, Counter[str]] = {}
        value = audit(model, dataset, by_state=counts if args.by_state else None)
        results[str(path)] = {**value, **({"byState": counts} if args.by_state else {})}
        print(str(path), json.dumps(results[str(path)]), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
