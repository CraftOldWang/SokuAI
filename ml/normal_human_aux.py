# 链路 4 · 人类决策辅助监督。校验训练清单、特征布局与窗口文件摘要，以整段观测编码上下文，只监督窗口末端的人类选择。
"""Train-time imitation on the last legal human decision of each recurrent window."""

import hashlib
import json
import re

import numpy as np
import torch
from torch.nn import functional as F


def normal_aux_feature_digest(meta):
    """Fingerprint feature scaling, raw-action token maps and the character-specific input schema."""
    digest = hashlib.sha256()
    for key in ("self_mean", "self_std", "env_mean", "env_std"):
        digest.update(np.asarray(meta[key], dtype="<f4").tobytes())
    tokens = {
        key: sorted((int(raw), int(token)) for raw, token in meta[key].items())
        for key in ("self_vocab", "opp_vocab")
    }
    digest.update(
        json.dumps(
            [meta["char_id"], meta["macro_schema"], tokens], sort_keys=True, separators=(",", ":")
        ).encode()
    )
    return digest.hexdigest()


class NormalHumanAux:
    def __init__(self, folder, expected_manifest_sha, meta, batch_size, delay_coef):
        blob = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected_manifest_sha:
            raise ValueError("Normal human auxiliary manifest digest mismatch")
        manifest = json.loads(blob)
        if (
            manifest.get("format") != "normal-human-aux/v1"
            or manifest.get("charId") != meta.get("char_id")
            or manifest.get("split") != "train"
            or manifest.get("featuresSha256") != normal_aux_feature_digest(meta)
            or not re.fullmatch("[0-9a-f]{64}", str(manifest.get("sourceBcSha256", "")))
            or any(
                manifest.get(k) != 0
                for k in (
                    "heldOutOverlap",
                    "devOverlap",
                    "ackOverlap",
                    "censusOverlap",
                    "evaluationOverlap",
                )
            )
        ):
            raise ValueError("Normal human auxiliary input provenance or feature layout mismatch")
        path = folder / "windows.npz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.get("windowsSha256"):
                raise ValueError("Normal human auxiliary windows digest mismatch")
        with np.load(path, allow_pickle=False) as saved:
            raw = {
                k: saved[k]
                for k in (
                    "own",
                    "env",
                    "selfAct",
                    "oppAct",
                    "selfCards",
                    "oppCards",
                    "macroMask",
                    "macro",
                    "delay",
                    "delayBits",
                )
            }
        n, steps, *_ = raw["own"].shape
        if min(n, steps) <= 0:
            raise ValueError("Empty human supervision")
        shapes = {
            "own": (n, steps, meta["self_dim"]),
            "env": (n, steps, meta["env_dim"]),
            "selfAct": (n, steps),
            "oppAct": (n, steps),
            "selfCards": (n, steps, meta["hand_slots"]),
            "oppCards": (n, steps, meta["hand_slots"]),
            "macroMask": (n, 55),
            "macro": (n,),
            "delay": (n,),
            "delayBits": (n,),
        }
        if any(a.shape != shapes[k] for k, a in raw.items()):
            raise ValueError("Inconsistent normal human auxiliary windows")
        for k in ("own", "env"):
            if raw[k].dtype != np.float32 or not np.isfinite(raw[k]).all():
                raise ValueError(f"Invalid normalized human observation {k}")
        for k, limit in (
            ("macro", 55),
            ("delay", 6),
            ("delayBits", 64),
            ("macroMask", 2),
            ("selfAct", max(meta["self_vocab"].values(), default=0) + 1),
            ("oppAct", max(meta["opp_vocab"].values(), default=0) + 1),
            ("selfCards", meta["card_vocab_size"]),
            ("oppCards", meta["card_vocab_size"]),
        ):
            if raw[k].dtype.kind not in "biu" or raw[k].min() < 0 or raw[k].max() >= limit:
                raise ValueError(f"Out-of-range normal human label or token {k}")
        mask, macro, delay, bits = (raw[k] for k in ("macroMask", "macro", "delay", "delayBits"))
        if (
            not np.all(mask[np.arange(n), macro])
            or not np.all((bits >> delay) & 1)
            or np.any(mask.sum(axis=-1) < 2)
        ):
            raise ValueError("Illegal or forced human auxiliary choice")
        self.obs = [
            torch.from_numpy(raw[k])
            for k in ("own", "env", "selfAct", "oppAct", "selfCards", "oppCards")
        ]
        for i in range(2, len(self.obs)):
            self.obs[i] = self.obs[i].int()
        self.mask = torch.from_numpy(mask).bool()
        self.macro, self.delay, self.bits = (
            torch.from_numpy(a).long() for a in (macro, delay, bits)
        )
        self.batch_size, self.delay_coef, self.count = batch_size, delay_coef, n
        self.manifest = manifest
        self.totals = None
        self.steps = 0

    def loss(self, actor, shifts, generator):
        indices = torch.randint(self.count, (self.batch_size,), generator=generator)
        obs = tuple(x[indices].to(shifts.device) for x in self.obs)
        encoded, _ = actor.encode_observations(obs, None)
        h = encoded[:, -1]
        macro, delay, bits = (
            x[indices].to(shifts.device) for x in (self.macro, self.delay, self.bits)
        )
        logits = actor.macro_head(h).masked_fill(~self.mask[indices].to(shifts.device), -1e9)
        macro_ce = F.cross_entropy(logits, macro)
        choices = ((bits[:, None] >> shifts) & 1).bool()
        timing = actor.delay_head(torch.cat((h, actor.macro_emb(macro)), dim=-1)).masked_fill(
            ~choices, -1e9
        )
        # 宏交叉熵覆盖整个批次；延迟交叉熵只对存在多个合法桶的样本求平均，避免必选桶稀释损失。
        multi = choices.sum(-1) > 1
        delay_sum = (F.cross_entropy(timing, delay, reduction="none") * multi).sum()
        loss = macro_ce + self.delay_coef * delay_sum / multi.sum().clamp_min(1)
        batch_stats = torch.stack(
            (
                macro_ce.detach(),
                delay_sum.detach(),
                multi.sum(),
                (logits.argmax(-1) == macro).sum(),
                loss.detach(),
            )
        )
        self.totals = batch_stats if self.totals is None else self.totals + batch_stats
        self.steps += 1
        return loss

    def update_stats(self):
        steps, self.steps = self.steps, 0
        ce, delay_sum, multi, correct, loss = self.totals.tolist()
        self.totals = None
        return {
            "loss": loss / steps,
            "macroCE": ce / steps,
            "delayCE": delay_sum / multi if multi else None,
            "accuracy": correct / (steps * self.batch_size),
            "samples": steps * self.batch_size,
            "timedChoices": int(multi),
            "minibatches": steps,
        }
