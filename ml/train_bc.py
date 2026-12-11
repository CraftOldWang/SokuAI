# 链路 3 旧版逐帧行为克隆：用历史观测预测方向与按键。
# 宏训练入口 ml/train_bc_macro.py 仍导入 build_vocab 和 map_actions 来构建词表并映射动作 ID。
"""Train Youmu Behavioral Cloning policy with configurable delay and history."""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BUTTON_NAMES = ["A", "B", "C", "D", "AB", "BC"]
ATTACK_MASK = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 9)  # A, B, C, AB, BC


class YoumuBCNet(nn.Module):
    def __init__(
        self,
        self_dim: int,
        env_dim: int,
        num_offsets: int,
        self_vocab_size: int,
        opp_vocab_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_act_emb = nn.Embedding(self_vocab_size, 16)
        self.opp_act_emb = nn.Embedding(opp_vocab_size, 16)
        in_dim = num_offsets * (self_dim + env_dim + 16 + 16)
        self.fc1 = nn.Linear(in_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 192)
        self.ln2 = nn.LayerNorm(192)
        self.fc3 = nn.Linear(192, 128)
        self.drop = nn.Dropout(dropout)
        self.dir_head = nn.Linear(128, 9)
        self.btn_head = nn.Linear(128, 6)

    def forward(self, self_x, env_x, self_act, opp_act):
        b = self_x.shape[0]
        s_emb = self.self_act_emb(self_act).reshape(b, -1)
        o_emb = self.opp_act_emb(opp_act).reshape(b, -1)
        x = torch.cat([self_x.reshape(b, -1), env_x.reshape(b, -1), s_emb, o_emb], dim=-1)
        h = self.drop(F.silu(self.ln1(self.fc1(x))))
        h = self.drop(F.silu(self.ln2(self.fc2(h))))
        h = F.silu(self.fc3(h))
        return self.dir_head(h), self.btn_head(h)


def build_vocab(values: np.ndarray, max_size: int = 256) -> dict[int, int]:
    counts = Counter(int(v) for v in values)
    real_vocab = {}
    for idx, (act_id, _) in enumerate(counts.most_common(max_size - 1), start=1):
        real_vocab[act_id] = idx
    return real_vocab


def map_actions(arr: np.ndarray, vocab: dict[int, int]) -> np.ndarray:
    max_id = max(int(arr.max()), max(vocab.keys(), default=0), 0)
    lut = np.zeros(max_id + 1, dtype=np.int64)
    for k, v in vocab.items():
        if 0 <= k <= max_id:
            lut[k] = v
    clipped = np.where((arr >= 0) & (arr <= max_id), arr, 0)
    mapped = lut[clipped]
    neg_mask = arr < 0
    if np.any(neg_mask):
        for i in np.flatnonzero(neg_mask):
            mapped[i] = vocab.get(int(arr[i]), 0)
    return mapped


def gather_batch(
    indices, ep_starts, self_norm, env_norm, self_act_tok, opp_act_tok, targets, delay, offsets_arr
):
    ep_s = ep_starts[indices][:, None]
    s_idx = np.maximum(ep_s, indices[:, None] - offsets_arr[None, :])
    o_idx = np.maximum(ep_s, indices[:, None] - delay - offsets_arr[None, :])
    bx = torch.from_numpy(self_norm[s_idx])
    be = torch.from_numpy(env_norm[o_idx])
    bsa = torch.from_numpy(self_act_tok[s_idx])
    boa = torch.from_numpy(opp_act_tok[o_idx])
    tgt = targets[indices]
    dir_y = torch.from_numpy((tgt & 0xF).astype(np.int64))
    btn_bits = ((tgt[:, None] >> np.arange(4, 10)) & 1).astype(np.float32)
    btn_y = torch.from_numpy(btn_bits)
    return bx, be, bsa, boa, dir_y, btn_y


def evaluate(
    model,
    val_indices,
    ep_starts,
    self_norm,
    env_norm,
    self_act_tok,
    opp_act_tok,
    targets,
    is_transition,
    delay,
    offsets_arr,
    device,
):
    model.eval()
    total = len(val_indices)
    dir_correct = 0
    trans_total = 0
    trans_dir_correct = 0
    exact_correct = 0
    non_idle_total = 0
    non_idle_correct = 0
    tp = np.zeros(6, dtype=np.int64)
    fp = np.zeros(6, dtype=np.int64)
    fn = np.zeros(6, dtype=np.int64)

    batch_size = 4096
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_idx = val_indices[start : start + batch_size]
            bx, be, bsa, boa, dir_y, btn_y = gather_batch(
                batch_idx,
                ep_starts,
                self_norm,
                env_norm,
                self_act_tok,
                opp_act_tok,
                targets,
                delay,
                offsets_arr,
            )
            dir_logits, btn_logits = model(
                bx.to(device), be.to(device), bsa.to(device), boa.to(device)
            )
            dir_pred = dir_logits.argmax(dim=-1).cpu()
            btn_pred = (torch.sigmoid(btn_logits) >= 0.5).cpu()
            btn_true = btn_y >= 0.5

            dir_match = dir_pred == dir_y
            btn_match = (btn_pred == btn_true).all(dim=-1)
            both_match = dir_match & btn_match

            dir_correct += int(dir_match.sum())
            exact_correct += int(both_match.sum())

            trans_mask = is_transition[batch_idx]
            if np.any(trans_mask):
                trans_total += int(trans_mask.sum())
                trans_dir_correct += int(dir_match.numpy()[trans_mask].sum())

            non_idle = targets[batch_idx] != 0
            if np.any(non_idle):
                non_idle_total += int(non_idle.sum())
                non_idle_correct += int(both_match.numpy()[non_idle].sum())

            p_np = btn_pred.numpy()
            t_np = btn_true.numpy()
            tp += np.logical_and(p_np, t_np).sum(axis=0)
            fp += np.logical_and(p_np, ~t_np).sum(axis=0)
            fn += np.logical_and(~p_np, t_np).sum(axis=0)

    btn_f1 = {}
    f1_vals = []
    for i, name in enumerate(BUTTON_NAMES):
        denom = 2 * tp[i] + fp[i] + fn[i]
        f1 = (2 * tp[i] / denom) if denom > 0 else 0.0
        btn_f1[name] = round(float(f1), 4)
        f1_vals.append(f1)

    return {
        "dir9_acc": round(dir_correct / total, 4),
        "trans_dir9_acc": round(trans_dir_correct / max(1, trans_total), 4),
        "exact_word_acc": round(exact_correct / total, 4),
        "non_idle_acc": round(non_idle_correct / max(1, non_idle_total), 4),
        "btn_macro_f1": round(float(np.mean(f1_vals)), 4),
        "btn_f1": btn_f1,
    }


def export_json_weights(model, path: Path, meta_payload: dict):
    state = model.state_dict()
    weights = {k: v.detach().cpu().numpy().tolist() for k, v in state.items()}
    payload = {**meta_payload, "weights": weights}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("output/ml-data/youmu-mirror"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/ml-models"))
    parser.add_argument("--tag", type=str, default="v01")
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--offsets", type=str, default="0,1,3,7,15")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--pos-weight-cap", type=float, default=1.5)
    parser.add_argument("--transition-weight", type=float, default=2.5)
    parser.add_argument("--attack-onset-weight", type=float, default=5.0)
    parser.add_argument("--mask-prev-input", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    offsets = [int(x.strip()) for x in args.offsets.split(",") if x.strip()]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    n_frames = meta["totalFrames"]
    self_dim = meta["selfDim"]
    env_dim = meta["envDim"]
    episodes = meta["episodes"]

    print(f"Loading dataset from {args.data}: {n_frames} frames, {len(episodes)} episodes...")
    self_arr = np.fromfile(args.data / "self.f32", dtype="<f4").reshape(n_frames, self_dim).copy()
    env_arr = np.fromfile(args.data / "env.f32", dtype="<f4").reshape(n_frames, env_dim)
    acts_arr = np.fromfile(args.data / "acts.i16", dtype="<i2").reshape(n_frames, 2)
    targets = np.fromfile(args.data / "targets.u16", dtype="<u2")

    ep_starts = np.zeros(n_frames, dtype=np.int64)
    groups = sorted({ep["group"] for ep in episodes})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    val_count = max(1, round(len(groups) * 0.2))
    val_groups = set(groups[:val_count])

    train_parts = []
    val_parts = []
    for ep in episodes:
        s, length = ep["start"], ep["length"]
        ep_starts[s : s + length] = s
        idx_range = np.arange(s, s + length, dtype=np.int64)
        if ep["group"] in val_groups:
            val_parts.append(idx_range)
        else:
            train_parts.append(idx_range)

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    print(
        f"Split by opponent group ({len(groups)} groups -> {len(val_groups)} val): train={len(train_idx)} frames, val={len(val_idx)} frames"
    )

    # Compute transition & attack-onset masks and per-sample training weights
    all_idx = np.arange(n_frames, dtype=np.int64)
    prev_idx = np.maximum(ep_starts, all_idx - 1)
    prev_targets = targets[prev_idx]
    is_transition = (all_idx > ep_starts) & (targets != prev_targets)
    is_attack_onset = (all_idx > ep_starts) & (((targets & ~prev_targets) & ATTACK_MASK) != 0)
    sample_weights = np.ones(n_frames, dtype=np.float32)
    sample_weights[is_transition] = args.transition_weight
    sample_weights[is_attack_onset] = args.attack_onset_weight
    print(
        f"Sample weights: transition={int(is_transition.sum())} ({is_transition.mean() * 100:.1f}%), "
        f"attack_onset={int(is_attack_onset.sum())} ({is_attack_onset.mean() * 100:.1f}%), mask_prev={args.mask_prev_input}",
    )

    # Compute baselines on val set
    val_targets = targets[val_idx]
    val_dir = val_targets & 0xF
    train_dir = targets[train_idx] & 0xF
    maj_dir = int(Counter(train_dir.tolist()).most_common(1)[0][0])
    maj_dir_acc = float(np.mean(val_dir == maj_dir))
    repeat_dir_acc = float(np.mean((prev_targets[val_idx] & 0xF) == val_dir))
    repeat_exact_acc = float(np.mean(prev_targets[val_idx] == val_targets))
    print(
        f"Baselines (val): majority_dir9={maj_dir_acc:.4f} (dir={maj_dir}), repeat_last_dir9={repeat_dir_acc:.4f}, repeat_exact={repeat_exact_acc:.4f}"
    )

    # Build action vocabularies from training set only
    self_vocab = build_vocab(acts_arr[train_idx, 0], max_size=256)
    opp_vocab = build_vocab(acts_arr[train_idx, 1], max_size=256)
    self_act_tok = map_actions(acts_arr[:, 0], self_vocab)
    opp_act_tok = map_actions(acts_arr[:, 1], opp_vocab)

    if args.mask_prev_input:
        self_arr[:, 19:29] = 0.0

    # Standardize continuous features using training set statistics
    self_mean = self_arr[train_idx].mean(axis=0)
    self_std = np.maximum(self_arr[train_idx].std(axis=0), 1e-3)
    env_mean = env_arr[train_idx].mean(axis=0)
    env_std = np.maximum(env_arr[train_idx].std(axis=0), 1e-3)

    if args.mask_prev_input:
        self_mean[19:29] = 0.0
        self_std[19:29] = 1.0

    self_norm = ((self_arr - self_mean) / self_std).astype(np.float32)
    env_norm = ((env_arr - env_mean) / env_std).astype(np.float32)

    # Button positive weights (kept modest when calibrated sampling is used)
    train_btns = ((targets[train_idx, None] >> np.arange(4, 10)) & 1).astype(np.float32)
    pos_counts = np.maximum(train_btns.sum(axis=0), 1.0)
    neg_counts = len(train_idx) - pos_counts
    pos_weight = np.clip(neg_counts / pos_counts, 1.0, args.pos_weight_cap).astype(np.float32)
    print(
        f"Button pos_weight (cap<={args.pos_weight_cap}): {dict(zip(BUTTON_NAMES, [round(float(x), 2) for x in pos_weight]))}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training YoumuBCNet ({args.tag}) on {device} (delay={args.delay}f, offsets={offsets}, epochs={args.epochs})..."
    )

    model = YoumuBCNet(
        self_dim=self_dim,
        env_dim=env_dim,
        num_offsets=len(offsets),
        self_vocab_size=len(self_vocab) + 1,
        opp_vocab_size=len(opp_vocab) + 1,
    ).to(device)

    pos_weight_t = torch.from_numpy(pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    offsets_arr = np.array(offsets, dtype=np.int64)

    history = []
    best_score = -1.0
    best_state = None
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = np.random.permutation(train_idx)
        loss_sum = 0.0
        batches = 0

        for start in range(0, len(perm), args.batch_size):
            batch_idx = perm[start : start + args.batch_size]
            bx, be, bsa, boa, dir_y, btn_y = gather_batch(
                batch_idx,
                ep_starts,
                self_norm,
                env_norm,
                self_act_tok,
                opp_act_tok,
                targets,
                args.delay,
                offsets_arr,
            )
            w_t = torch.from_numpy(sample_weights[batch_idx]).to(device)
            dir_logits, btn_logits = model(
                bx.to(device), be.to(device), bsa.to(device), boa.to(device)
            )
            loss_dir = F.cross_entropy(dir_logits, dir_y.to(device), reduction="none")
            loss_btn = F.binary_cross_entropy_with_logits(
                btn_logits,
                btn_y.to(device),
                pos_weight=pos_weight_t,
                reduction="none",
            ).mean(dim=-1)
            loss = ((loss_dir + loss_btn) * w_t).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batches += 1

        scheduler.step()
        val_metrics = evaluate(
            model,
            val_idx,
            ep_starts,
            self_norm,
            env_norm,
            self_act_tok,
            opp_act_tok,
            targets,
            is_transition,
            args.delay,
            offsets_arr,
            device,
        )
        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(1, batches)
        score = val_metrics["trans_dir9_acc"] + val_metrics["btn_macro_f1"]
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = val_metrics
        history.append(
            {"epoch": epoch, "train_loss": round(avg_loss, 4), "sec": round(dt, 1), **val_metrics}
        )
        print(
            f"Epoch {epoch}/{args.epochs} ({dt:.1f}s) | loss={avg_loss:.4f} | "
            f"dir9={val_metrics['dir9_acc']:.4f} | trans_dir9={val_metrics['trans_dir9_acc']:.4f} | "
            f"btn_f1={val_metrics['btn_macro_f1']:.4f} | "
            f"A={val_metrics['btn_f1']['A']:.3f} B={val_metrics['btn_f1']['B']:.3f} C={val_metrics['btn_f1']['C']:.3f} D={val_metrics['btn_f1']['D']:.3f}",
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"youmu_bc_{args.tag}"
    pt_path = args.out_dir / f"{stem}.pt"
    json_path = args.out_dir / f"{stem}.json"
    metrics_path = args.out_dir / f"{stem}_metrics.json"

    torch.save(
        {
            "model_state": model.state_dict(),
            "self_dim": self_dim,
            "env_dim": env_dim,
            "delay": args.delay,
            "history_offsets": offsets,
            "mask_prev_input": args.mask_prev_input,
            "self_vocab": self_vocab,
            "opp_vocab": opp_vocab,
            "self_mean": self_mean,
            "self_std": self_std,
            "env_mean": env_mean,
            "env_std": env_std,
        },
        pt_path,
    )

    export_json_weights(
        model,
        json_path,
        {
            "version": stem,
            "delay": args.delay,
            "historyOffsets": offsets,
            "maskPrevInput": args.mask_prev_input,
            "selfDim": self_dim,
            "envDim": env_dim,
            "selfVocab": {str(k): v for k, v in self_vocab.items()},
            "oppVocab": {str(k): v for k, v in opp_vocab.items()},
            "selfMean": self_mean.tolist(),
            "selfStd": self_std.tolist(),
            "envMean": env_mean.tolist(),
            "envStd": env_std.tolist(),
        },
    )

    report = {
        "tag": args.tag,
        "trainFrames": int(len(train_idx)),
        "valFrames": int(len(val_idx)),
        "valGroups": sorted(val_groups),
        "delayFrames": args.delay,
        "historyOffsets": offsets,
        "maskPrevInput": args.mask_prev_input,
        "baselines": {
            "majority_dir9_acc": round(maj_dir_acc, 4),
            "repeat_last_dir9_acc": round(repeat_dir_acc, 4),
            "repeat_last_exact_acc": round(repeat_exact_acc, 4),
        },
        "bestValMetrics": best_metrics,
        "epochs": history,
    }
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {pt_path}, {json_path}, {metrics_path}")


if __name__ == "__main__":
    main()
