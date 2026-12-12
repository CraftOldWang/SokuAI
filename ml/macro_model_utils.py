"""Shared vocabulary, recurrent encoder and export metadata for macro policies."""

import argparse
from collections import Counter

import numpy as np
import torch
from torch import nn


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
