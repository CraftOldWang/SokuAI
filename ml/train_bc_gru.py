# 链路 3 旧版逐帧 GRU：按回合切序列，训练方向与按键预测头。
# ml/train_bc_macro.py 仍导入 RecurrentEncoder、episode_windows、gru_json_metadata 等，用于编码、切窗和导出。
"""Train a recurrent frame policy on sequences from character-specific replay episodes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_bc import ATTACK_MASK, BUTTON_NAMES, build_vocab, export_json_weights, map_actions
from training_throttle import add_limits, apply_limits, idle, nonnegative
from replay_split import grouped_split

AMBIGUOUS_BUTTON_WEIGHT = 0.25
HITSTUN_DIRECTION_WEIGHT = 0.2


def configure_gru_precision(device):
    if device.type == "cuda":
        # Stepwise and fused cuDNN kernels can round differently in TF32.
        rnn = getattr(torch.backends.cudnn, "rnn", None)
        if hasattr(rnn, "fp32_precision"):
            rnn.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False


class RecurrentEncoder(nn.Module):
    def __init__(self, self_dim, env_dim, self_vocab_size, opp_vocab_size, hidden_dim=256):
        super().__init__()
        self.self_act_emb = nn.Embedding(self_vocab_size, 24)
        self.opp_act_emb = nn.Embedding(opp_vocab_size, 24)
        self.enc = nn.Sequential(
            nn.Linear(self_dim + env_dim + 48, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.gru = nn.GRU(192, hidden_dim, batch_first=True)
        self.out_ln = nn.LayerNorm(hidden_dim)

    def encode_inputs(self, self_x, env_x, self_act, opp_act):
        return self.enc(
            torch.cat(
                (
                    self_x,
                    env_x,
                    self.self_act_emb(self_act),
                    self.opp_act_emb(opp_act),
                ),
                dim=-1,
            )
        )

    def encode(self, self_x, env_x, self_act, opp_act, h, done_mask):
        return self.encode_recurrent(
            self.encode_inputs(self_x, env_x, self_act, opp_act), h, done_mask
        )

    def encode_recurrent(self, z, h, done_mask):
        reset_steps = (
            []
            if done_mask is None
            else done_mask.any(dim=0).nonzero(as_tuple=False).squeeze(-1).tolist()
        )
        if not reset_steps:
            out, h = self.gru(z, h)
        else:
            if h is None:
                h = z.new_zeros(1, z.size(0), self.gru.hidden_size)
            segments = []
            start = 0
            for t in reset_steps:
                if t > start:
                    segment, h = self.gru(z[:, start:t], h)
                    segments.append(segment)
                h = h.masked_fill(done_mask[:, t].view(1, -1, 1), 0)
                start = t
            segment, h = self.gru(z[:, start:], h)
            out = torch.cat([*segments, segment], dim=1) if segments else segment
        return self.out_ln(out), h


class YoumuGRUNet(RecurrentEncoder):
    def __init__(self, self_dim, env_dim, self_vocab_size, opp_vocab_size, hidden_dim=256):
        super().__init__(self_dim, env_dim, self_vocab_size, opp_vocab_size, hidden_dim)
        self.dir_head = nn.Linear(hidden_dim, 9)
        self.btn_head = nn.Linear(hidden_dim, 6)

    def forward(self, self_x, env_x, self_act, opp_act, h=None, done_mask=None):
        out, h_next = self.encode(self_x, env_x, self_act, opp_act, h, done_mask)
        return self.dir_head(out), self.btn_head(out), h_next


def model_dimensions(checkpoint):
    return (
        checkpoint["self_dim"],
        checkpoint["env_dim"],
        len(checkpoint["self_vocab"]) + 1,
        len(checkpoint["opp_vocab"]) + 1,
        checkpoint["hidden_dim"],
    )


def gru_json_metadata(checkpoint, version):
    metadata = {
        "version": version,
        "arch": "gru",
        "hiddenDim": checkpoint["hidden_dim"],
        "delay": checkpoint["delay"],
        "maskPrevInput": checkpoint["mask_prev_input"],
        "selfDim": checkpoint["self_dim"],
        "envDim": checkpoint["env_dim"],
        "selfVocab": checkpoint["self_vocab"],
        "oppVocab": checkpoint["opp_vocab"],
        "featureVersion": checkpoint.get("feature_version", 1),
        "useActionMask": checkpoint.get("use_action_mask", False),
    }
    if "macro_schema" in checkpoint:
        metadata.update(
            macroSchema=checkpoint["macro_schema"], oppActLayout=checkpoint["opp_act_layout"]
        )
    if "char_id" in checkpoint:
        metadata["charId"] = checkpoint["char_id"]
    if "macro_mode" in checkpoint:
        metadata["macroMode"] = checkpoint["macro_mode"]
    if "myon_delivery_gate" in checkpoint:
        metadata["myonDeliveryGate"] = checkpoint["myon_delivery_gate"]
    for name, key in (
        ("selfMean", "self_mean"),
        ("selfStd", "self_std"),
        ("envMean", "env_mean"),
        ("envStd", "env_std"),
    ):
        metadata[name] = np.asarray(checkpoint[key]).tolist()
    return metadata


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("output/ml-data/youmu-mirror"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/ml-models"))
    parser.add_argument("--tag")
    parser.add_argument(
        "--out-stem", help="Exact output filename stem for the checkpoint, JSON and metrics"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    add_limits(parser, positive_int)
    parser.add_argument(
        "--batch-sleep-ms",
        type=nonnegative,
        default=0.0,
        help="Idle milliseconds after each training and validation minibatch",
    )
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--seq-len", type=positive_int, default=64)
    parser.add_argument("--stride", type=positive_int, default=32)
    parser.add_argument("--epochs", type=positive_int, default=12)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--pos-weight-cap", type=float, default=1.5)
    parser.add_argument("--transition-weight", type=float, default=2.5)
    parser.add_argument("--attack-onset-weight", type=float, default=5.0)
    parser.add_argument("--mask-prev-input", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--split-from-report",
        type=Path,
        help="Use the held-out opponent groups in a metrics report",
    )
    parser.add_argument(
        "--max-chunks", type=positive_int, help="Cap chunks per split for a smoke run"
    )
    args = parser.parse_args()
    if args.out_stem and Path(args.out_stem).name != args.out_stem:
        parser.error("--out-stem must be a filename stem")
    if args.delay < 0:
        parser.error("--delay must be nonnegative")
    if args.stride > args.seq_len:
        parser.error("--stride must be at most --seq-len to cover every frame")
    return args


def episode_windows(episodes, seq_len, stride):
    windows = []
    for episode in episodes:
        start, length = episode["start"], episode["length"]
        for offset in range(0, length, stride):
            valid = min(seq_len, length - offset)
            windows.append((start + offset, valid))
            if offset + valid == length:
                break
    return np.asarray(windows, dtype=np.int64).reshape(-1, 2)


class ReplaySequences:
    def __init__(self, args):
        meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
        feature_version = int(meta.get("featureVersion", 1))
        has_masks = bool(meta.get("hasMasks", False))
        if feature_version not in (1, 2) or has_masks != (feature_version == 2):
            raise ValueError("dataset feature version and action masks disagree")
        if has_masks and meta.get("maskSchema") != "runtime-and-supervision-v2":
            raise ValueError("re-export the V2 dataset to generate button supervision masks")
        mask_prev_input = feature_version == 1 and args.mask_prev_input
        if "charId" in meta and (args.delay != meta["delay"] or not args.mask_prev_input):
            raise ValueError("Character V2 datasets require delay=0 and masked previous input")
        episodes = [episode for episode in meta["episodes"] if episode["length"]]
        frames, self_dim, env_dim = meta["totalFrames"], meta["selfDim"], meta["envDim"]
        print(f"Loading {args.data}: {frames} frames, {len(episodes)} episodes", flush=True)
        self_x = np.fromfile(args.data / "self.f32", dtype="<f4").reshape(frames, self_dim)
        env_x = np.fromfile(args.data / "env.f32", dtype="<f4").reshape(frames, env_dim)
        actions = np.fromfile(args.data / "acts.i16", dtype="<i2").reshape(frames, 2)
        targets = np.fromfile(args.data / "targets.u16", dtype="<u2")
        self.btn_mask = self.btn_weight = self.pure_hitstun = None
        if has_masks:
            masks = np.fromfile(args.data / "masks.u8", dtype=np.uint8).reshape(frames)
            supervision = np.fromfile(args.data / "supervision.u8", dtype=np.uint8).reshape(frames)
            shifts = np.arange(6, dtype=np.uint8)
            self.btn_mask = ((masks[:, None] >> shifts) & 1).astype(bool)
            self.btn_weight = np.where(
                (supervision[:, None] >> shifts) & 1,
                1.0,
                AMBIGUOUS_BUTTON_WEIGHT,
            ).astype(np.float32)
            self.pure_hitstun = (masks & 0x40) != 0

        groups = sorted({episode["group"] for episode in episodes})
        if len(groups) < 2:
            raise ValueError("at least two opponent groups are required")
        split_report = getattr(args, "split_from_report", None)
        folds_path = args.data / "split.json"
        if split_report is not None:
            split = json.loads(split_report.read_text(encoding="utf-8"))
            requested = set(split["valGroups"])
            if not requested or not requested < set(groups):
                raise ValueError(
                    "split report must specify a nonempty subset of dataset opponent groups"
                )
            self.val_groups = sorted(requested)
        elif "charId" in meta and folds_path.exists():
            folds = json.loads(folds_path.read_bytes())
            train_sets, val_sets = set(folds["trainSets"]), set(folds["valSets"])
            if (
                not train_sets
                or not val_sets
                or train_sets & val_sets
                or train_sets | val_sets != set(groups)
                or set(groups) & set(meta["heldSets"])
            ):
                raise ValueError("Dataset folds disagree with replay sets or benchmark exclusion")
            self.val_groups = sorted(val_sets)
        else:
            self.val_groups = grouped_split(groups, args.seed)["valSets"]
        train, val = [], []
        starts = np.zeros(frames, dtype=np.int64)
        for episode in episodes:
            start, length = episode["start"], episode["length"]
            starts[start : start + length] = start
            (val if episode["group"] in self.val_groups else train).append(episode)
        train_indices = np.concatenate(
            [np.arange(ep["start"], ep["start"] + ep["length"]) for ep in train]
        )
        self.train_frames = len(train_indices)
        self.val_frames = sum(ep["length"] for ep in val)
        self.train_windows = episode_windows(train, args.seq_len, args.stride)
        self.val_windows = episode_windows(val, args.seq_len, args.seq_len)

        self_vocab = build_vocab(actions[train_indices, 0])
        opp_vocab = build_vocab(actions[train_indices, 1])
        if mask_prev_input:
            self_x[:, 19:29] = 0
        self_mean, self_std = self.standardize(self_x, train_indices, masked=mask_prev_input)
        env_mean, env_std = self.standardize(env_x, train_indices)
        self.inputs = (
            self_x,
            env_x,
            map_actions(actions[:, 0], self_vocab),
            map_actions(actions[:, 1], opp_vocab),
        )
        all_indices = np.arange(frames)
        self.delayed = np.maximum(starts, all_indices - args.delay)
        if len(targets) != frames:
            raise ValueError("dataset target count does not match its feature count")
        # Changes in state masks alone should never create a press or release.
        prev = targets[np.maximum(starts, all_indices - 1)]
        self.transition = (all_indices > starts) & (targets != prev)
        onset_bits = targets & ~prev & ATTACK_MASK
        onset = (all_indices > starts) & (onset_bits != 0)
        self.weights = np.ones(frames, dtype=np.float32)
        self.weights[self.transition] = args.transition_weight
        self.weights[onset] = args.attack_onset_weight
        if has_masks:
            # Use only unambiguous button changes to boost the loss on the entire frame.
            changed = targets ^ prev
            dir_change = (changed & 0xF) != 0
            prev_sup = supervision[np.maximum(starts, all_indices - 1)]
            known_changed = changed & ((supervision & prev_sup).astype(np.uint16) << 4)
            known_onset = onset_bits & (supervision.astype(np.uint16) << 4)
            self.weights.fill(1)
            self.weights[self.transition & (dir_change | (known_changed != 0))] = (
                args.transition_weight
            )
            self.weights[onset & (known_onset != 0)] = args.attack_onset_weight
        self.dirs = (targets & 0xF).astype(np.int64)
        self.buttons = ((targets[:, None] >> np.arange(4, 10)) & 1).astype(np.float32)
        train_buttons = self.buttons[train_indices]
        if has_masks:
            train_weight = self.btn_weight[train_indices]
            positives = (train_buttons * train_weight).sum(axis=0)
            opportunities = train_weight.sum(axis=0)
        else:
            positives = train_buttons.sum(axis=0)
            opportunities = self.train_frames
        self.pos_weight = np.clip(
            (opportunities - positives) / np.maximum(positives, 1),
            1,
            args.pos_weight_cap,
        ).astype(np.float32)
        self.metadata = {
            "arch": "gru",
            "hidden_dim": 256,
            "self_dim": self_dim,
            "env_dim": env_dim,
            "delay": args.delay,
            "mask_prev_input": meta.get("maskPrevInput", mask_prev_input),
            "char_id": meta.get("charId", 5),
            "feature_version": feature_version,
            "use_action_mask": has_masks,
            "self_vocab": self_vocab,
            "opp_vocab": opp_vocab,
            "self_mean": self_mean,
            "self_std": self_std,
            "env_mean": env_mean,
            "env_std": env_std,
        }

    @staticmethod
    def standardize(features, train_indices, masked=False):
        training = features[train_indices]
        mean, std = training.mean(axis=0), np.maximum(training.std(axis=0), 1e-3)
        if masked:
            std[19:29] = 1
        features -= mean
        features /= std
        return mean, std

    def batches(self, windows, args, device):
        positions = np.arange(args.seq_len)
        for start in range(0, len(windows), args.batch_size):
            batch = windows[start : start + args.batch_size]
            lengths = batch[:, 1, None]
            valid = positions < lengths
            index = batch[:, 0, None] + np.minimum(positions, lengths - 1)
            delay_index = self.delayed[index]
            self_x, env_x, self_act, opp_act = self.inputs
            arrays = (
                self_x[index],
                env_x[delay_index],
                self_act[index],
                opp_act[delay_index],
                self.dirs[index],
                self.buttons[index],
                self.weights[index],
                self.transition[index],
                valid,
            )
            masks = (
                (None, None, None)
                if self.btn_mask is None
                else (
                    self.btn_mask[index],
                    self.btn_weight[index],
                    self.pure_hitstun[index],
                )
            )
            yield tuple(
                torch.from_numpy(array).to(device) if array is not None else None
                for array in (*arrays, *masks)
            )


@torch.no_grad()
def evaluate(model, data, windows, args, device):
    model.eval()
    counts = torch.zeros(6, dtype=torch.int64, device=device)
    button_counts = torch.zeros(3, 6, dtype=torch.int64, device=device)
    runtime_counts = torch.zeros_like(button_counts)
    for (
        self_x,
        env_x,
        self_act,
        opp_act,
        dirs,
        buttons,
        _,
        transition,
        valid,
        btn_mask,
        _,
        _,
    ) in data.batches(windows, args, device):
        dir_logits, btn_logits, _ = model(self_x, env_x, self_act, opp_act)
        correct = dir_logits.argmax(dim=-1) == dirs
        transition = transition & valid
        predicted, actual = btn_logits >= 0, buttons.bool()
        deployed = predicted
        if btn_mask is not None:
            deployed = predicted & btn_mask
        eligible = valid.unsqueeze(-1)
        exact_words = correct & valid & (predicted == actual).all(dim=-1)
        runtime_exact = correct & valid & (deployed == actual).all(dim=-1)
        counts += torch.stack(
            (
                (correct & valid).sum(),
                valid.sum(),
                (correct & transition).sum(),
                transition.sum(),
                exact_words.sum(),
                runtime_exact.sum(),
            )
        )
        button_counts += torch.stack(
            (
                (predicted & actual & eligible).sum(dim=(0, 1)),
                (predicted & ~actual & eligible).sum(dim=(0, 1)),
                (~predicted & actual & eligible).sum(dim=(0, 1)),
            )
        )
        if btn_mask is not None:
            runtime_counts += torch.stack(
                (
                    (deployed & actual & eligible).sum(dim=(0, 1)),
                    (deployed & ~actual & eligible).sum(dim=(0, 1)),
                    (~deployed & actual & eligible).sum(dim=(0, 1)),
                )
            )
        idle(args.batch_sleep_ms / 1000, device)
    correct, total, trans_correct, trans_total, exact_correct, runtime_exact = counts.tolist()
    tp, fp, fn = button_counts.cpu().numpy()
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    metrics = {
        "dir9_acc": correct / total,
        "trans_dir9_acc": trans_correct / max(1, trans_total),
        "btn_macro_f1": float(f1.mean()),
        "btn_f1": dict(zip(BUTTON_NAMES, f1.tolist())),
        "exact_word_acc": exact_correct / total,
    }
    if data.btn_mask is not None:
        tp, fp, fn = runtime_counts.cpu().numpy()
        runtime_f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        metrics.update(
            runtime_btn_macro_f1=float(runtime_f1.mean()),
            runtime_btn_f1=dict(zip(BUTTON_NAMES, runtime_f1.tolist())),
            runtime_exact_word_acc=runtime_exact / total,
        )
    return metrics


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    apply_limits(args, device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = ReplaySequences(args)
    if args.tag is None:
        args.tag = f"gru_v{data.metadata['feature_version']}"
    train, val = data.train_windows, data.val_windows
    if args.max_chunks is not None:
        train = train[rng.permutation(len(train))[: args.max_chunks]]
        val = val[rng.permutation(len(val))[: args.max_chunks]]
    print(
        f"Split by opponent group: train={data.train_frames} frames ({len(train)} chunks), "
        f"val={data.val_frames} frames ({len(val)} chunks)",
        flush=True,
    )
    print(
        f"Training YoumuGRUNet ({args.tag}) on {device} (delay={args.delay}f, seq_len={args.seq_len})",
        flush=True,
    )
    model = YoumuGRUNet(*model_dimensions(data.metadata)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    pos_weight = torch.from_numpy(data.pos_weight).to(device)
    history = []
    best_score = -1
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        frame_count = torch.zeros((), device=device)
        masked_btn_loss_sum = torch.zeros((), device=device)
        masked_btn_weight_sum = torch.zeros((), device=device)
        for (
            self_x,
            env_x,
            self_act,
            opp_act,
            dirs,
            buttons,
            weights,
            _,
            valid,
            _,
            btn_weight,
            pure_hitstun,
        ) in data.batches(rng.permutation(train), args, device):
            dir_logits, btn_logits, _ = model(self_x, env_x, self_act, opp_act)
            dir_loss = F.cross_entropy(dir_logits.transpose(1, 2), dirs, reduction="none")
            btn_loss = F.binary_cross_entropy_with_logits(
                btn_logits,
                buttons,
                pos_weight=pos_weight,
                reduction="none",
            )
            count = valid.sum()
            if btn_weight is None:
                weighted = ((dir_loss + btn_loss.mean(dim=-1)) * weights * valid).sum()
                loss = weighted / count
            else:
                frame_weights = weights * valid
                dir_weights = torch.where(
                    pure_hitstun, frame_weights * HITSTUN_DIRECTION_WEIGHT, frame_weights
                )
                weighted = (dir_loss * dir_weights).sum()
                btn_weights = btn_weight * frame_weights.unsqueeze(-1)
                btn_sum = (btn_loss * btn_weights).sum()
                btn_weight = btn_weights.sum()
                loss = weighted / count + btn_sum / btn_weight.clamp_min(1.0)
                masked_btn_loss_sum += btn_sum.detach()
                masked_btn_weight_sum += btn_weight
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += weighted.detach()
            frame_count += count
            idle(args.batch_sleep_ms / 1000, device)
        scheduler.step()
        metrics = evaluate(model, data, val, args, device)
        loss = (
            loss_sum / frame_count + masked_btn_loss_sum / masked_btn_weight_sum.clamp_min(1.0)
        ).item()
        elapsed = time.perf_counter() - start
        score = metrics["trans_dir9_acc"] + metrics["btn_macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        history.append({"epoch": epoch, "train_loss": loss, "sec": elapsed, **metrics})
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | loss={loss:.4f} | "
            f"dir9={metrics['dir9_acc']:.4f} | trans_dir9={metrics['trans_dir9_acc']:.4f} | "
            f"btn_f1={metrics['btn_macro_f1']:.4f}",
            flush=True,
        )

    stem = args.out_stem or f"youmu_bc_{args.tag}"
    pt_path, json_path, metrics_path = (
        args.out_dir / f"{stem}{suffix}" for suffix in (".pt", ".json", "_metrics.json")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({**data.metadata, "model_state": best_state}, pt_path)
    model.load_state_dict(best_state)
    export_json_weights(model, json_path, gru_json_metadata(data.metadata, stem))
    report = {
        "tag": args.tag,
        "trainFrames": data.train_frames,
        "valFrames": data.val_frames,
        "charId": data.metadata["char_id"],
        "device": str(device),
        "gpuMemFraction": args.gpu_mem_fraction,
        "torchThreads": args.torch_threads,
        "batchSleepMs": args.batch_sleep_ms,
        "batchSize": args.batch_size,
        "trainChunks": len(train),
        "valChunks": len(val),
        "valGroups": data.val_groups,
        "delayFrames": args.delay,
        "maskPrevInput": data.metadata["mask_prev_input"],
        "seqLen": args.seq_len,
        "stride": args.stride,
        "bestEpoch": best_epoch,
        "bestValMetrics": best_metrics,
        "epochs": history,
    }
    if data.btn_mask is not None:
        report.update(
            featureVersion=data.metadata["feature_version"],
            useActionMask=True,
            ambiguousButtonWeight=AMBIGUOUS_BUTTON_WEIGHT,
            hitstunDirectionWeight=HITSTUN_DIRECTION_WEIGHT,
        )
    if args.split_from_report is not None:
        report["splitFromReport"] = str(args.split_from_report)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {pt_path}, {json_path}, {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
