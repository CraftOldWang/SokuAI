# 链路 3｜从链路 2 的宏步列和回合索引训练行为克隆策略，导出 PyTorch 检查点及 JS 推理权重。
"""Train a masked recurrent Youmu macro policy and verify its JS export."""

import argparse
import json
import math
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from macro_model_utils import (
    build_vocab,
    map_actions,
    RecurrentEncoder,
    configure_gru_precision,
    episode_windows,
    gru_json_metadata,
    model_dimensions,
    positive_int,
)
from training_throttle import add_limits, apply_limits, idle, nonnegative

ROOT = Path(__file__).resolve().parents[1]
MACROS = 55
DELAYS = [0, 1, 2, 4, 8, 14]
SELF_DIM, ENV_DIM = 77, 71
GENERIC_MACRO_V2_SCHEMA = "generic-macro-v2"
GENERIC_MACRO_V3_SCHEMA = "generic-macro-v3"
GENERIC_MACRO_V3_SELF_DIM, GENERIC_MACRO_ENV_DIM = 115, 91
MACRO_V4_SCHEMA = "youmu-allchar-macro-v4"
MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM = 138, 190
MACRO_V5_SCHEMA = "youmu-allchar-macro-v5"
MACRO_V5_SELF_DIM, MACRO_V5_ENV_DIM = 142, 215
YOUMU_CARD_SCHEMAS = {
    MACRO_V4_SCHEMA: (4, MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM),
    MACRO_V5_SCHEMA: (5, MACRO_V5_SELF_DIM, MACRO_V5_ENV_DIM),
}
CARD_EMBED_VOCAB, HAND_SLOTS, CARD_EMBED_DIM = 257, 5, 8
MAX_GPU_PRELOAD_BYTES = 1_000_000_000


def has_card_tokens(metadata):
    return metadata.get("macro_schema") in (
        GENERIC_MACRO_V3_SCHEMA,
        *YOUMU_CARD_SCHEMAS,
    ) or metadata.get("feature_version") in (4, 5)


# 沿用逐帧模型的循环编码器。带牌槽的布局先将双方各五个 8 维卡牌嵌入依次拼到环境特征末尾。
class MacroEncoder(RecurrentEncoder):
    def __init__(self, self_dim, env_dim, *dimensions, feature_version=2, macro_schema=None):
        self.has_card_embeddings = has_card_tokens(
            dict(macro_schema=macro_schema, feature_version=feature_version)
        )
        card_width = 2 * HAND_SLOTS * CARD_EMBED_DIM if self.has_card_embeddings else 0
        super().__init__(self_dim, env_dim + card_width, *dimensions)
        if self.has_card_embeddings:
            self.self_card_emb = nn.Embedding(CARD_EMBED_VOCAB, CARD_EMBED_DIM, padding_idx=0)
            self.opp_card_emb = nn.Embedding(CARD_EMBED_VOCAB, CARD_EMBED_DIM, padding_idx=0)

    def encode_inputs(self, self_x, env_x, self_act, opp_act, self_cards=None, opp_cards=None):
        if self.has_card_embeddings:
            if self_cards is None or opp_cards is None:
                raise ValueError("Card embedding models require both hands of card tokens")
            env_x = torch.cat(
                (
                    env_x,
                    self.self_card_emb(self_cards).flatten(-2),
                    self.opp_card_emb(opp_cards).flatten(-2),
                ),
                dim=-1,
            )
        return super().encode_inputs(self_x, env_x, self_act, opp_act)

    def encode_observations(self, obs, hidden, resets=None):
        return self.encode(*obs[:4], hidden, resets, *obs[4:])

    def encode(
        self, self_x, env_x, self_act, opp_act, h, done_mask, self_cards=None, opp_cards=None
    ):
        z = self.encode_inputs(self_x, env_x, self_act, opp_act, self_cards, opp_cards)
        return self.encode_recurrent(z, h, done_mask)


# 共享 GRU 输出预测 55 个宏；延迟头另拼指定宏的 32 维嵌入。训练用标签宏，部署时用选中的宏。
class MacroGRU(MacroEncoder):
    def __init__(self, *dimensions, **schema):
        super().__init__(*dimensions, **schema)
        hidden_dim = self.gru.hidden_size
        self.macro_head = nn.Linear(hidden_dim, MACROS)
        self.macro_emb = nn.Embedding(MACROS, 32)
        self.delay_head = nn.Sequential(
            nn.Linear(hidden_dim + 32, 64), nn.GELU(), nn.Linear(64, len(DELAYS))
        )

    def forward(self, self_x, env_x, self_act, opp_act, macro_ids, self_cards=None, opp_cards=None):
        output, hidden = self.encode(
            self_x, env_x, self_act, opp_act, None, None, self_cards, opp_cards
        )
        return (
            self.macro_head(output),
            self.delay_head(torch.cat((output, self.macro_emb(macro_ids)), dim=-1)),
            hidden,
        )


def macro_json_metadata(checkpoint, version):
    metadata = {
        **gru_json_metadata(checkpoint, version),
        "arch": "gru_macro",
        "actionRepeat": 1,
        "macroCount": MACROS,
        "delayBuckets": DELAYS,
        "holdCadence": checkpoint.get("hold_cadence", 4),
        "actionableDecisions": checkpoint.get("actionable_decisions", False),
    }
    if checkpoint.get("feature_version") == 5 and checkpoint.get("skip_forced_observation"):
        metadata["skipForcedObservation"] = True
    if has_card_tokens(checkpoint):
        metadata.update(
            cardVocabSize=checkpoint["card_vocab_size"],
            handSlots=checkpoint["hand_slots"],
            cardEmbedDim=checkpoint["card_embed_dim"],
        )
    return metadata


def pack_actor(actor, meta=None, version="rollout"):
    state = actor.state_dict()
    metadata = b""
    if meta is not None:
        model = macro_json_metadata(meta, version)
        model["tensors"] = [(key, list(tensor.shape)) for key, tensor in state.items()]
        metadata = json.dumps(model, separators=(",", ":")).encode()
    flat = torch.cat([tensor.reshape(-1) for tensor in state.values()]).cpu()
    return (
        len(metadata).to_bytes(4, "little")
        + metadata
        + flat.numpy().astype("<f4", copy=False).tobytes()
    )


def check_demo_provenance(path, meta, verified_routes_sha256=None):
    # 指定 routes 摘要时核对留出审计与逐回合身份；否则用受保护的录像 ID、set 和内容摘要检查交集。
    routes = path / "routes.json"
    if verified_routes_sha256 is not None:
        data = routes.read_bytes()
        if sha256(data).hexdigest() != verified_routes_sha256:
            raise ValueError("Verified demo routes SHA-256 mismatch")
        proof = json.loads(data)
        records = proof["routes"]
        key = lambda row: (row["replayId"], str(row["group"]), row["side"], row["round"])
        if (
            proof["audit"]["heldOutOverlap"] != 0
            or not records
            or list(map(key, records)) != list(map(key, meta["episodes"]))
            or {row["replayId"] for row in records} != set(meta["replayIds"])
        ):
            raise ValueError("Verified demo routes do not match dataset provenance")
        return
    pins = json.loads((ROOT / "benchmarks/held-out/held-out-replays.json").read_bytes())
    combo = json.loads((ROOT / "benchmarks/held-out/combo-benchmark-baseline.json").read_bytes())
    protected = [*pins, *combo["heldReplays"], *combo["snapshots"]]
    ids = {row.get("id", row.get("replay")) for row in protected}
    groups = {str(row["set"]) for row in protected} | set(map(str, combo["heldSets"]))
    hashes = {row["sha256"] for row in protected}
    records = [
        *meta["episodes"],
        *(json.loads(routes.read_bytes())["routes"] if routes.is_file() else []),
    ]
    if ids.intersection(meta["replayIds"]) or any(
        row.get("replayId") in ids or str(row.get("group")) in groups or row.get("sha256") in hashes
        for row in records
    ):
        raise ValueError("Demo data overlaps a held-out benchmark replay")


class Dataset:
    def __init__(
        self,
        args,
        init_meta=None,
        *,
        data_path=None,
        base=None,
        demo=False,
        validation_sources=(),
        train_only=False,
    ):
        self.path = args.data if data_path is None else data_path
        meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        if demo:
            check_demo_provenance(
                self.path, meta, getattr(args, "verified_demo_routes_sha256", None)
            )
        count = meta["totalMacroSteps"]
        schema = meta.get("schema", meta.get("macroSchema"))
        v3 = schema == "youmu-allchar-macro-v3"
        youmu_cards = schema in YOUMU_CARD_SCHEMAS
        generic_v3 = schema == GENERIC_MACRO_V3_SCHEMA
        card_tokens = youmu_cards or generic_v3
        generic = generic_v3 or schema == GENERIC_MACRO_V2_SCHEMA
        if generic and (
            meta.get("macroMode") != "generic"
            or type(meta.get("charId")) is not int
            or meta["charId"] not in range(20)
        ):
            raise ValueError("Invalid generic macro character metadata")
        all_chars = generic or v3 or youmu_cards or schema == "youmu-allchar-macro-v2"
        if youmu_cards:
            version, self_dim, env_dim = YOUMU_CARD_SCHEMAS[schema]
        else:
            version = 3 if v3 or generic_v3 else 2
            self_dim = GENERIC_MACRO_V3_SELF_DIM if generic_v3 else 100 if v3 else SELF_DIM
            env_dim = 102 if v3 else GENERIC_MACRO_ENV_DIM if all_chars else ENV_DIM
        layout = meta.get("oppActLayout", "frequency")
        if layout != ("fixed-1024-unk0" if all_chars else "frequency"):
            raise ValueError("Unknown opponent action layout")
        if schema not in {
            GENERIC_MACRO_V2_SCHEMA,
            GENERIC_MACRO_V3_SCHEMA,
            "youmu-mirror-macro-v1",
            "youmu-mirror-macro-v2",
            "youmu-allchar-macro-v2",
            "youmu-allchar-macro-v3",
            *YOUMU_CARD_SCHEMAS,
        } or (meta["selfDim"], meta["envDim"], meta["macroCount"], meta["delayBuckets"]) != (
            self_dim,
            env_dim,
            MACROS,
            DELAYS,
        ):
            raise ValueError("Unsupported macro dataset schema")
        if card_tokens and (
            meta.get("macroSchema", schema),
            meta.get("featureVersion"),
            meta.get("cardVocabSize"),
            meta.get("handSlots"),
            meta.get("cardEmbedDim", CARD_EMBED_DIM if schema == MACRO_V4_SCHEMA else None),
        ) != (schema, version, CARD_EMBED_VOCAB, HAND_SLOTS, CARD_EMBED_DIM):
            raise ValueError("Invalid macro card metadata")

        self.mmap_features = bool(base is not None and getattr(args, "mmap_extra_features", False))

        def read(name, dtype, *width):
            if self.mmap_features and name in ("self.f32", "env.f32"):
                return np.memmap(self.path / name, dtype=dtype, mode="r").reshape(count, *width)
            return np.fromfile(self.path / name, dtype=dtype).reshape(count, *width)

        own = read("self.f32", "<f4", self_dim)
        env = read("env.f32", "<f4", env_dim)
        actions = read("acts.i16", "<i2", 2)
        cards = (
            tuple(
                read(f"{side}_card_ids.bin", "<u2", HAND_SLOTS).astype(np.int32)
                for side in ("self", "opp")
            )
            if card_tokens
            else ()
        )
        if any(np.any(ids >= CARD_EMBED_VOCAB) for ids in cards):
            raise ValueError("Macro card tokens exceed the embedding vocabulary")
        macro_masks = read("macro_masks.u8", "u1", MACROS)
        delay_masks = read("delay_masks.u8", "u1", MACROS)
        targets = read("targets.u16", "<u2")
        flags = read("flags.u8", "u1")
        dt = read("dt.u16", "<u2")
        macro, delay = (targets & 255).astype(np.int64), (targets >> 8).astype(np.int64)
        valid = (flags & 1) != 0
        cancel = (flags & 2) != 0
        finite_features = all(
            np.isfinite(array[i : i + 16384]).all()
            for array in (own, env)
            for i in range(0, count, 16384)
        )
        if (
            not finite_features
            or not np.all(dt)
            or int(dt.sum()) != meta["totalFightingFrames"]
            or np.any(macro >= MACROS)
            or np.any(delay >= len(DELAYS))
            or np.any(macro_masks != (delay_masks != 0))
            or np.any(macro_masks[:, 0] != 1)
            or np.any((delay_masks >= 2) & ~cancel[:, None])
            or np.any(delay_masks >= (1 << len(DELAYS)))
            or np.any(flags > 7)
            or valid.sum() != meta["valid"]
            or cancel.sum() != meta["cancels"]
        ):
            raise ValueError(
                "Nonfinite features or inconsistent dimensions, time, targets, flags or masks"
            )
        chosen = delay_masks[np.arange(count), macro]
        multiple = (chosen & (chosen - 1)) != 0
        if np.any(multiple != ((flags & 4) != 0)) or np.any(((chosen >> delay) & 1) == 0):
            raise ValueError("A target is masked or has inconsistent delay supervision")

        episodes = meta["episodes"]
        replay_groups = {}
        offset = 0
        for episode in episodes:
            end = offset + episode["length"]
            if (
                episode["start"] != offset
                or end <= offset
                or int(dt[offset:end].sum()) != episode["frames"]
            ):
                raise ValueError("Episode offsets and durations disagree")
            group = replay_groups.setdefault(episode["replayId"], episode["group"])
            if group != episode["group"]:
                raise ValueError("Replay crosses opponent groups")
            offset = end
        represented = set(replay_groups)
        if all_chars:
            played = {(ep["replayId"], ep["side"]) for ep in episodes}
            empty = {(ep["replayId"], ep["side"]) for ep in meta.get("emptyPerspectives", [])}
            if empty & played or len(played | empty) != meta.get("totalPerspectives", len(played)):
                raise ValueError("Inconsistent replay perspective counts")
            represented.update(replay_id for replay_id, _ in empty)
        if offset != count or represented != set(meta["replayIds"]):
            raise ValueError("Episode ranges do not cover the dataset")

        groups = sorted(set(replay_groups.values()))
        self.groups = set(groups)
        self.replay_ids = represented
        if base is not None and self.replay_ids & base.replay_ids:
            raise ValueError("Extra dataset contains replays already present in the base dataset")
        eligible_groups = [group for group in groups if base is None or group not in base.groups]
        if not (demo or train_only) and (
            len(eligible_groups) < args.val_groups or len(groups) <= args.val_groups
        ):
            raise ValueError("Need at least one opponent group outside the validation split")
        random.Random(args.seed).shuffle(eligible_groups)
        self.val_groups = [] if demo or train_only else sorted(eligible_groups[: args.val_groups])
        excluded = set(self.val_groups) | (set(base.val_groups) if base is not None else set())
        for source in validation_sources:
            excluded.update(source.val_groups)
        held_replays = set().union(*(source.val_replays for source in validation_sources))
        train = [
            ep
            for ep in episodes
            if ep["group"] not in excluded and ep["replayId"] not in held_replays
        ]
        if not train:
            raise ValueError("No training episodes outside validation")
        val = [ep for ep in episodes if ep["group"] in self.val_groups]
        self.val_replays = {ep["replayId"] for ep in val}
        self.train_windows = episode_windows(train, args.seq_len, args.stride)
        self.val_windows = episode_windows(val, args.seq_len, args.seq_len)
        train_rows = np.concatenate(
            [np.arange(ep["start"], ep["start"] + ep["length"]) for ep in train]
        )
        self.train_steps = len(train_rows)
        self.val_steps = sum(ep["length"] for ep in val)
        self.valid = int(valid.sum())
        self.frames = int(dt.sum())
        has_choice = macro_masks.sum(axis=1) > 1
        eligible_train = train_rows[valid[train_rows] & has_choice[train_rows]]
        if not len(eligible_train) and not (
            demo and np.any(valid[train_rows] & multiple[train_rows])
        ):
            raise ValueError("No supervised decisions with multiple choices")
        self.single_option = int((~has_choice).sum())
        self.class_counts = np.bincount(macro[eligible_train], minlength=MACROS)
        nonempty = self.class_counts > 0
        weights = np.ones(MACROS, dtype=np.float32)
        weights[nonempty] = np.minimum(
            4, (self.class_counts.max() / self.class_counts[nonempty]) ** args.class_weight_pow
        )
        weights[0] *= args.wait_weight
        self.weights = (
            weights / np.average(weights, weights=self.class_counts) if nonempty.any() else weights
        )
        sample_start, sample_length = (
            self.train_windows if demo or train_only else self.val_windows
        )[0]
        sample = slice(sample_start, sample_start + sample_length)
        self.parity_sample = (
            own[sample].copy(),
            env[sample].copy(),
            actions[sample].copy(),
            macro[sample].copy(),
            *(ids[sample].copy() for ids in cards),
        )

        self_vocab = (
            init_meta["self_vocab"]
            if init_meta is not None
            else build_vocab(actions[train_rows, 0])
        )
        opp_vocab = (
            init_meta["opp_vocab"]
            if init_meta is not None
            else (
                {i: i + 1 for i in range(1024)}
                if all_chars
                else build_vocab(actions[train_rows, 1])
            )
        )
        self.metadata = {
            "arch": "gru_macro",
            "hidden_dim": 256,
            "self_dim": self_dim,
            "env_dim": env_dim,
            "macro_schema": schema,
            "opp_act_layout": layout,
            "delay": 0,
            "mask_prev_input": False,
            "myon_delivery_gate": meta.get("myonDeliveryGate", v3 or youmu_cards),
            "feature_version": version,
            "use_action_mask": True,
            "self_vocab": self_vocab,
            "opp_vocab": opp_vocab,
            "macro_count": MACROS,
            "delay_buckets": DELAYS,
            "hold_cadence": meta["holdCadence"],
            "actionable_decisions": bool(meta.get("actionable", False)),
        }
        if generic:
            self.metadata.update(
                char_id=meta["charId"],
                macro_mode="generic",
                charId=meta["charId"],
                macroMode="generic",
            )
        if card_tokens:
            self.metadata.update(
                card_vocab_size=CARD_EMBED_VOCAB,
                hand_slots=HAND_SLOTS,
                card_embed_dim=CARD_EMBED_DIM,
            )
        if init_meta is not None:
            if demo:
                self.metadata["hidden_dim"] = init_meta["hidden_dim"]
            if any(
                key not in init_meta or self.metadata[key] != init_meta[key]
                for key in self.metadata
            ):
                raise ValueError("Initialization checkpoint and dataset metadata disagree")
            self.metadata = dict(init_meta)
        for prefix, array in [("self", own), ("env", env)]:
            if init_meta is None:
                train_features = array[train_rows]
                mean = train_features.mean(axis=0)
                std = np.maximum(train_features.std(axis=0), 1e-3)
            else:
                mean, std = (init_meta[f"{prefix}_{key}"] for key in ("mean", "std"))
            self.metadata[f"{prefix}_mean"] = mean
            self.metadata[f"{prefix}_std"] = std
            if not self.mmap_features:
                array -= mean
                array /= std
        self.arrays = (
            own,
            env,
            map_actions(actions[:, 0], self_vocab),
            map_actions(actions[:, 1], opp_vocab),
            macro,
            delay,
            macro_masks,
            chosen,
            valid,
            cancel,
            multiple,
            *cards,
        )
        self.tensors = None

    def preload(self, device):
        self.tensors = tuple(torch.from_numpy(array).to(device) for array in self.arrays)

    def batches(self, windows, args, device):
        batches = self.raw_batches(windows, args, device)
        if not getattr(self, "mmap_features", False):
            yield from batches
            return
        normalizers = [
            (
                torch.as_tensor(self.metadata[f"{side}_mean"], device=device),
                torch.as_tensor(self.metadata[f"{side}_std"], device=device),
            )
            for side in ("self", "env")
        ]
        try:
            for batch in batches:
                for features, (mean, std) in zip(batch[:2], normalizers):
                    features.sub_(mean).div_(std)
                yield batch
        finally:
            batches.close()

    def raw_batches(self, windows, args, device):
        positions = np.arange(args.seq_len)
        if self.tensors is None and device.type == "cuda" and args.pin_memory:
            yield from self.pinned_batches(windows, args.batch_size, positions, device)
            return
        if self.tensors is not None:
            positions = torch.from_numpy(positions).to(device)
            windows = torch.from_numpy(windows).to(device)
        for start in range(0, len(windows), args.batch_size):
            batch = windows[start : start + args.batch_size]
            sizes = batch[:, 1, None]
            keep = positions < sizes
            if self.tensors is not None:
                indices = batch[:, :1] + positions.minimum(sizes - 1)
                yield (*(array[indices] for array in self.tensors), keep)
            else:
                indices = batch[:, :1] + np.minimum(positions, sizes - 1)
                yield tuple(
                    torch.from_numpy(array).to(device, non_blocking=device.type == "cuda")
                    for array in (*(array[indices] for array in self.arrays), keep)
                )

    def pinned_batches(self, windows, batch_size, positions, device):
        if not len(windows):
            return
        shape = (batch_size, len(positions))
        specs = [
            (
                array.shape[1:],
                torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype,
                array.itemsize,
            )
            for array in self.arrays
        ]
        specs.append(((), torch.bool, 1))
        fields = []
        capacity = 0
        for tail, dtype, itemsize in specs:
            field_shape = (*shape, *tail)
            size = math.prod(field_shape) * itemsize
            offset = (capacity + itemsize - 1) // itemsize * itemsize
            fields.append((slice(offset, offset + size), dtype, field_shape))
            capacity = offset + size

        def unpack(buffer):
            return tuple(
                buffer[region].view(dtype).view(field_shape)
                for region, dtype, field_shape in fields
            )

        # One packed transfer per batch, with aligned typed views for NumPy and PyTorch.
        host = [torch.empty(capacity, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        views = [tuple(tensor.numpy() for tensor in unpack(slot)) for slot in host]
        indices_buffer = np.empty(shape, dtype=np.intp)
        last_position_buffer = np.empty((batch_size, 1), dtype=np.intp)
        if not hasattr(self, "copy_stream") or self.copy_stream.device != device:
            self.copy_stream = torch.cuda.Stream(device=device)
        copy_stream = self.copy_stream
        h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        compute_done = [torch.cuda.Event(), torch.cuda.Event()]

        def load(start, slot):
            batch = windows[start : start + batch_size]
            size = len(batch)
            lengths = batch[:, 1, None]
            indices = indices_buffer[:size]
            last_position = last_position_buffer[:size]
            np.subtract(lengths, 1, out=last_position)
            np.minimum(positions, last_position, out=indices)
            indices += batch[:, :1]
            reused = start >= 2 * batch_size
            if reused:
                h2d_done[slot].synchronize()
            for array, dest in zip(self.arrays, views[slot][:-1]):
                # Window indices are in bounds. Clip mode avoids NumPy's buffered output.
                np.take(array, indices, axis=0, out=dest[:size], mode="clip")
            np.less(positions, lengths, out=views[slot][-1][:size])
            if reused:
                # Bound queued GPU batches even when the caller submits work faster than CUDA runs it.
                compute_done[slot].synchronize()
            with torch.cuda.device(device), torch.cuda.stream(copy_stream):
                packed = host[slot].to(device, non_blocking=True)
                h2d_done[slot].record(copy_stream)
            return packed, tuple(tensor[:size] for tensor in unpack(packed))

        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="bc-prefetch") as executor:
                pending = executor.submit(load, 0, 0)
                for i, start in enumerate(range(0, len(windows), batch_size)):
                    slot = i % 2
                    packed, tensors = pending.result()
                    compute_stream = torch.cuda.current_stream(device)
                    compute_stream.wait_event(h2d_done[slot])
                    packed.record_stream(compute_stream)
                    next_start = start + batch_size
                    if next_start < len(windows):
                        pending = executor.submit(load, next_start, 1 - slot)
                    yield tensors
                    compute_done[slot].record(compute_stream)
        finally:
            # Join the producer first, then finish any DMA still reading the pinned buffers.
            copy_stream.synchronize()


def get_losses(model, batch, shifts, class_weights=None, *, demo=False):
    (
        own,
        env,
        own_act,
        opp_act,
        macro,
        delay,
        masks,
        delay_bits,
        valid,
        cancel,
        multiple,
        *cards,
        padding,
    ) = batch
    macro_logits, delay_logits, _ = model(own, env, own_act, opp_act, macro, *cards)
    macro_logits = macro_logits.masked_fill(masks == 0, -1e9)
    delay_logits = delay_logits.masked_fill(((delay_bits.unsqueeze(-1) >> shifts) & 1) == 0, -1e9)
    # 宏损失只计有效、非填充且宏有多选的步。延迟还要求可取消且延迟桶有多选；demo 的延迟监督允许宏只有一选。
    supervised = padding & valid & ((masks != 0).sum(dim=-1) > 1)
    cancel = (padding & valid if demo else supervised) & cancel
    delay_supervised = cancel & multiple
    macro_loss = F.cross_entropy(macro_logits.transpose(1, 2), macro, reduction="none")
    delay_loss = F.cross_entropy(delay_logits.transpose(1, 2), delay, reduction="none")
    weights = supervised if class_weights is None else supervised * class_weights[macro]
    totals = torch.stack(
        (
            (macro_loss * weights).sum(),
            weights.sum(),
            (delay_loss * delay_supervised).sum(),
            delay_supervised.sum(),
        )
    )
    return totals, (macro_logits, delay_logits, macro, delay, supervised, cancel, delay_supervised)


def combined_loss(totals, weight):
    return totals[0] / totals[1].clamp_min(1) + weight * totals[2] / totals[3].clamp_min(1)


@torch.inference_mode()
def evaluate(model, data, args, device, shifts):
    model.eval()
    totals = torch.zeros(4, device=device)
    scores = torch.zeros(8, dtype=torch.long, device=device)
    free_scores = torch.zeros(4, dtype=torch.long, device=device)
    free_tokens = []
    for side in ("self", "opp"):
        vocabulary = data.metadata[f"{side}_vocab"]
        lookup = torch.zeros(max(vocabulary.values()) + 1, dtype=torch.bool, device=device)
        ids = [
            token
            for action, token in vocabulary.items()
            if 0 <= int(action) < 50 or 200 <= int(action) <= 214
        ]
        lookup[ids] = True
        free_tokens.append(lookup)
    confusion = torch.zeros((3, MACROS), dtype=torch.long, device=device)
    for batch in data.batches(data.val_windows, args, device):
        sums, (logits, delay_logits, macro, delay, valid, cancel, delay_eligible) = get_losses(
            model, batch, shifts
        )
        totals += sums
        prediction = logits.argmax(-1)
        correct = prediction == macro
        top_three = (logits.topk(3).indices == macro.unsqueeze(-1)).any(-1)
        attack = (macro >= 28) & (macro <= 51) & valid
        attack_prediction = (prediction >= 28) & (prediction <= 51) & valid
        both_free = valid & free_tokens[0][batch[2]] & free_tokens[1][batch[3]]
        free_scores += torch.stack(
            (
                both_free.sum(),
                (both_free & correct).sum(),
                (both_free & attack).sum(),
                (both_free & attack_prediction).sum(),
            )
        )
        scores += torch.stack(
            (
                (correct & valid).sum(),
                (top_three & valid).sum(),
                (correct & cancel).sum(),
                cancel.sum(),
                ((delay_logits.argmax(-1) == delay) & delay_eligible).sum(),
                (correct & attack).sum(),
                attack.sum(),
                attack_prediction.sum(),
            )
        )
        confusion[0].scatter_add_(0, macro.flatten(), valid.long().flatten())
        confusion[1].scatter_add_(0, prediction.flatten(), valid.long().flatten())
        confusion[2].scatter_add_(0, macro.flatten(), (valid & correct).long().flatten())
    true, predicted, correct_by_class = confusion.cpu().numpy()
    supported = true + predicted > 0
    f1 = 2 * correct_by_class[supported] / (true + predicted)[supported]
    one, three, cancel_one, n_cancel, delay_one, attack_one, n_attack, predicted_attack = (
        scores.tolist()
    )
    macro_loss, n_macro, delay_loss, n_delay = totals.tolist()
    free, free_correct, free_attack, free_pred_attack = free_scores.tolist()
    return {
        "val_loss": combined_loss(totals, args.delay_loss_weight).item(),
        "both_free_action_tokens": free,
        "both_free_action_top1": free_correct / max(1, free),
        "both_free_action_target_attacks": free_attack,
        "both_free_action_predicted_attacks": free_pred_attack,
        "macro_ce": macro_loss / max(1, n_macro),
        "delay_ce": delay_loss / max(1, n_delay),
        "macro_top1": one / max(1, n_macro),
        "macro_top3": three / max(1, n_macro),
        "macro_f1": float(f1.mean()) if len(f1) else 0.0,
        "attack_macro_top1": attack_one / max(1, n_attack),
        "attack_macro_f1": 2 * attack_one / max(1, n_attack + predicted_attack),
        "attack_tokens": n_attack,
        "predicted_attack_tokens": predicted_attack,
        "cancel_macro_top1": cancel_one / max(1, n_cancel),
        "cancel_delay_top1": delay_one / max(1, n_delay),
        "valid_tokens": int(n_macro),
        "cancel_tokens": n_cancel,
        "delay_tokens": int(n_delay),
    }


@torch.inference_mode()
# 同一序列在 PyTorch 与 Node 逐步传递隐藏状态，对比宏 logits 和给定同一宏的延迟 logits 的最大绝对误差。
def verify_js(model, dataset, model_path, device, packed_actor=None):
    own, env, actions, macro, *cards = dataset.parity_sample
    meta = dataset.metadata
    normalized = (
        (own - meta["self_mean"]) / meta["self_std"],
        (env - meta["env_mean"]) / meta["env_std"],
        map_actions(actions[:, 0], meta["self_vocab"]),
        map_actions(actions[:, 1], meta["opp_vocab"]),
        macro,
        *cards,
    )
    model.eval()
    expected = model(*(torch.as_tensor(array, device=device).unsqueeze(0) for array in normalized))[
        :2
    ]
    script = """
        import { readFileSync } from 'node:fs';
        import { loadFlatGRUPolicy, loadModel, readPolicyWeights } from './ml/policy-runtime.mjs';
        const input = readFileSync(0);
        const end = 4 + input.readUInt32LE(0);
        const { own, env, actions, macro, cards } = JSON.parse(input.subarray(4, end));
        let policy;
        if (end < input.length) {
          const { model, bytes } = readPolicyWeights(input.subarray(end));
          const buffer = new SharedArrayBuffer(bytes.length);
          new Uint8Array(buffer).set(bytes);
          policy = loadFlatGRUPolicy(model, buffer);
        } else {
          policy = await loadModel(process.argv[1]);
        }
        let h = new Float32Array(policy.hiddenDim);
        const main = [], delays = [];
        for (let i = 0; i < macro.length; i++) {
          const hands = cards.map(hand => Uint16Array.from(hand[i]));
          const result = policy.forward(Float32Array.from(own[i]), Float32Array.from(env[i]), ...actions[i], h, ...hands);
          h = result.hNext;
          main.push(Array.from(result.macroLogits));
          delays.push(Array.from(policy.delayLogits(result.output, macro[i])));
        }
        console.log(JSON.stringify([main, delays]));
    """
    payload = json.dumps(
        {
            "own": own.tolist(),
            "env": env.tolist(),
            "actions": actions.tolist(),
            "macro": macro.tolist(),
            "cards": [ids.tolist() for ids in cards],
        }
    ).encode()
    node = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(model_path.resolve())],
        cwd=ROOT,
        input=len(payload).to_bytes(4, "little") + payload + (packed_actor or b""),
        capture_output=True,
    )
    if node.returncode:
        raise RuntimeError(
            f"JS parity process exited {node.returncode}: {node.stderr.decode(errors='replace')}"
        )
    exported = json.loads(node.stdout)
    errors = [
        float(np.abs(torch_logits.squeeze(0).cpu().numpy() - js_logits).max())
        for torch_logits, js_logits in zip(expected, exported, strict=True)
    ]
    tolerance = 1e-5 if packed_actor or meta.get("feature_version", 2) >= 3 else 1e-4
    if not all(np.isfinite(error) and error <= tolerance for error in errors):
        raise RuntimeError(f"JS parity failed: {errors}")
    return {"steps": len(macro), "macroMaxAbsDiff": errors[0], "delayMaxAbsDiff": errors[1]}


def training_batches(
    dataset, extra, args, device, rng, demo=None, *, with_source=False, weighted=False
):
    def repeat(source, count):
        return np.concatenate([rng.permutation(source.train_windows) for _ in range(count)])

    # 各来源按各自重复次数打乱训练窗口，保持批内同源，再打乱取批顺序；来源权重与重复次数分别控制。
    sources = [(dataset, repeat(dataset, getattr(args, "primary_repeat", 1)))]
    extras = extra if isinstance(extra, list) else ([] if extra is None else [extra])
    for source in extras:
        if getattr(args, "extra_weight", 1.0):
            sources.append((source, repeat(source, args.extra_repeat)))
    if demo is not None:
        windows = np.concatenate(
            [rng.permutation(demo.train_windows) for _ in range(args.demo_repeat)]
        )
        sources.append((demo, windows))
    batches = [source.batches(windows, args, device) for source, windows in sources]
    order = np.repeat(
        np.arange(len(sources)),
        [math.ceil(len(windows) / args.batch_size) for _, windows in sources],
    )
    try:
        for source in rng.permutation(order):
            batch = next(batches[source])
            is_demo = sources[source][0] is demo
            if weighted:
                weight = args.demo_weight if is_demo else (args.extra_weight if source else 1.0)
                yield batch, is_demo, weight
            else:
                yield (batch, is_demo) if with_source else batch
    finally:
        for batch in batches:
            batch.close()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "output/ml-data/youmu-mirror-macro-v1")
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        help="Warm start with the checkpoint's weights, normalizers and vocabularies",
    )
    parser.add_argument(
        "--demo-data", type=Path, help="Supervised combo episodes mixed into training"
    )
    parser.add_argument(
        "--verified-demo-routes-sha256", help="SHA-256 from an independent training-only demo audit"
    )
    parser.add_argument("--demo-repeat", type=positive_int, default=1)
    parser.add_argument(
        "--demo-weight", type=nonnegative, default=1.0, help="Loss multiplier for demo batches"
    )
    parser.add_argument(
        "--extra-data", action="append", type=Path, help="Additional BC dataset (repeatable)"
    )
    parser.add_argument(
        "--mmap-extra-features",
        action="store_true",
        help="Read extra features from a disk-backed mapping and normalize each batch",
    )
    parser.add_argument(
        "--primary-repeat", type=positive_int, help="Primary training passes per epoch (default 1)"
    )
    parser.add_argument(
        "--extra-weight", type=nonnegative, help="Extra batch loss multiplier (default 1)"
    )
    parser.add_argument("--extra-repeat", type=positive_int, default=1)
    parser.add_argument(
        "--min-val-top1", type=float, help="Minimum base validation top-1 for checkpoint selection"
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output/ml-models")
    parser.add_argument("--tag")
    parser.add_argument("--out-tag", help="Exact output filename stem")
    parser.add_argument("--epochs", type=positive_int, default=15)
    parser.add_argument("--seq-len", type=positive_int, default=64)
    parser.add_argument("--stride", type=positive_int, default=64)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--val-groups", type=positive_int, default=2)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--delay-loss-weight", type=float, default=0.5)
    parser.add_argument("--wait-weight", type=float, default=1.0)
    parser.add_argument("--class-weight-pow", type=float, default=0.0)
    parser.add_argument(
        "--checkpoint-metric", choices=("auto", "accuracy", "balanced"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--preload-gpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preload datasets up to 1 GB on CUDA when no CUDA memory fraction is set",
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefetch CUDA batches from pinned host memory when streaming",
    )
    parser.add_argument(
        "--minibatch-sleep-ms",
        type=nonnegative,
        default=0.0,
        help="Idle milliseconds after each optimizer minibatch",
    )
    parser.add_argument(
        "--epoch-sleep", type=nonnegative, default=0.0, help="Idle seconds between epochs"
    )
    add_limits(parser, positive_int)
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.verified_demo_routes_sha256 is not None and (
        not args.demo_data
        or len(args.verified_demo_routes_sha256) != 64
        or any(char not in "0123456789abcdef" for char in args.verified_demo_routes_sha256)
    ):
        parser.error("--verified-demo-routes-sha256 requires --demo-data and a lowercase SHA-256")
    if args.out_tag is not None and (
        not args.out_tag or Path(args.out_tag).name != args.out_tag or args.out_tag in (".", "..")
    ):
        parser.error("--out-tag must be a filename stem")
    if args.stride > args.seq_len or not (
        args.lr > 0
        and args.delay_loss_weight >= 0
        and 0 < args.wait_weight <= 1
        and 0 <= args.class_weight_pow <= 1
    ):
        parser.error("Invalid stride, learning rate or delay weight")
    # Preserve checkpoint selection for existing single-extra fine-tuning commands.
    mix = (
        args.primary_repeat is not None
        or args.extra_weight is not None
        or not args.init_ckpt
        or len(args.extra_data or []) > 1
    )
    args.primary_repeat = args.primary_repeat or 1
    args.extra_weight = 1.0 if args.extra_weight is None else args.extra_weight
    if not math.isfinite(args.extra_weight) or args.extra_repeat != 1 and not args.extra_data:
        parser.error("Expected a finite extra weight and a dataset for --extra-repeat")
    if args.min_val_top1 is not None and not 0 <= args.min_val_top1 <= 1:
        parser.error("--min-val-top1 must be in [0, 1]")
    init = (
        torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if args.init_ckpt
        else None
    )
    init_meta = (
        {key: value for key, value in init.items() if key != "model_state"}
        if init is not None
        else None
    )
    dataset = Dataset(args, init_meta)
    extras = [
        Dataset(args, dataset.metadata, data_path=path, base=dataset, train_only=mix)
        for path in args.extra_data or []
    ]
    seen = set(dataset.replay_ids)
    for source in extras:
        if seen.intersection(source.replay_ids):
            raise ValueError("Replay shared between BC datasets")
        seen.update(source.replay_ids)
    extra = extras[0] if extras and not mix else None
    demo = (
        Dataset(
            args,
            dataset.metadata,
            data_path=args.demo_data,
            demo=True,
            validation_sources=(dataset, *extras),
        )
        if args.demo_data and args.demo_weight
        else None
    )
    generic = dataset.metadata.get("macro_mode") == "generic"
    if generic and args.tag is None:
        args.tag = f"char{dataset.metadata['char_id']}"
    default_tag = {
        MACRO_V5_ENV_DIM: "allchar_macro_v5",
        MACRO_V4_ENV_DIM: "allchar_macro_v4",
        102: "allchar_macro_v3",
        91: "allchar_macro_v2",
    }
    args.tag = args.tag or default_tag.get(dataset.metadata["env_dim"], "macro_v1")
    print(
        f"Verified {dataset.train_steps + dataset.val_steps} decisions ({dataset.valid} labeled), "
        f"{dataset.frames} frames; train={dataset.train_steps}, val={dataset.val_steps}, val groups={dataset.val_groups}",
        flush=True,
    )
    if args.verify_only:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run; use --device cpu for a local check")
    torch.manual_seed(args.seed)
    configure_gru_precision(device)
    apply_limits(args, device)
    rng = np.random.default_rng(args.seed)
    dataset_bytes = sum(
        array.nbytes
        for source in (dataset, *extras, demo)
        if source is not None
        for array in source.arrays
    )
    preloaded = (
        device.type == "cuda"
        and args.preload_gpu
        and args.gpu_mem_fraction is None
        and dataset_bytes <= MAX_GPU_PRELOAD_BYTES
    )
    if preloaded:
        for source in (dataset, *extras, demo):
            if source is not None:
                source.preload(device)
    weights = torch.from_numpy(dataset.weights).to(device)
    selection = args.checkpoint_metric
    if selection == "auto":
        selection = "balanced" if dataset.metadata["actionable_decisions"] else "accuracy"
    model = MacroGRU(
        *model_dimensions(dataset.metadata),
        feature_version=dataset.metadata["feature_version"],
        macro_schema=dataset.metadata["macro_schema"],
    ).to(device)
    if init is not None:
        model.load_state_dict(init["model_state"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    shifts = torch.arange(len(DELAYS), device=device)
    baseline = (
        {
            "base": evaluate(model, dataset, args, device, shifts),
            **(
                {"extra": evaluate(model, extra, args, device, shifts)} if extra is not None else {}
            ),
        }
        if init is not None
        else None
    )
    if baseline is not None:
        print(f"Initial validation: {json.dumps(baseline)}", flush=True)
    best_score = (-1, -float("inf"))
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros(4, device=device)
        for batch, is_demo, weight in training_batches(
            dataset, extras, args, device, rng, demo, weighted=True
        ):
            sums, _ = get_losses(model, batch, shifts, weights, demo=is_demo)
            optimizer.zero_grad(set_to_none=True)
            loss = combined_loss(sums, args.delay_loss_weight)
            (loss * weight).backward()
            optimizer.step()
            total += sums.detach()
            idle(args.minibatch_sleep_ms / 1000, device)
        train_loss = combined_loss(total, args.delay_loss_weight).item()
        stats = evaluate(model, dataset, args, device, shifts)
        extra_stats = evaluate(model, extra, args, device, shifts) if extra is not None else None
        record = {
            "epoch": epoch,
            "sec": time.perf_counter() - start,
            "train_loss": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
            **stats,
        }
        if extra_stats is not None:
            record["extraVal"] = extra_stats
        scheduler.step()
        history.append(record)
        primary = (
            stats["macro_top1"]
            if selection == "accuracy"
            else (stats["macro_f1"] + stats["attack_macro_f1"]) / 2
        )
        score = (
            (extra_stats["macro_top1"] if extra_stats is not None else primary),
            -stats["val_loss"],
        )
        if (
            args.min_val_top1 is None or stats["macro_top1"] >= args.min_val_top1
        ) and score > best_score:
            best_score, best_epoch, best_metrics = score, epoch, stats
            best_extra = extra_stats
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        print(
            f"Epoch {epoch}/{args.epochs} {record['sec']:.1f}s | train {train_loss:.4f} val {stats['val_loss']:.4f} | "
            f"macro {stats['macro_top1']:.4f} top3 {stats['macro_top3']:.4f} F1 {stats['macro_f1']:.4f} | "
            f"attack F1 {stats['attack_macro_f1']:.4f} cancel {stats['cancel_macro_top1']:.4f} "
            f"delay {stats['cancel_delay_top1']:.4f}"
            + (
                f" | extra macro {extra_stats['macro_top1']:.4f}" if extra_stats is not None else ""
            ),
            flush=True,
        )
        if epoch < args.epochs:
            idle(args.epoch_sleep, device)

    if best_score[0] < 0:
        raise RuntimeError("No fine-tuned epoch met the base validation threshold")

    if args.out_tag is not None:
        stem = args.out_tag
    elif dataset.metadata["macro_schema"] == GENERIC_MACRO_V3_SCHEMA:
        stem = args.tag if args.tag.endswith("_bc_macro_v3") else f"{args.tag}_bc_macro_v3"
    elif generic:
        stem = args.tag if args.tag.startswith("generic_bc_") else f"generic_bc_{args.tag}"
    else:
        stem = f"youmu_bc_{args.tag}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pt, model_path, metrics = (
        args.out_dir / f"{stem}{suffix}" for suffix in (".pt", ".json", "_metrics.json")
    )
    runtime_meta = dict(dataset.metadata)
    if init is not None and runtime_meta["feature_version"] in (4, 5):
        runtime_meta["skip_forced_observation"] = True
    # 最佳权重写入 .pt 检查点和 JS 用的 .json；v5 额外写 .bin，按元数据内张量顺序存小端 float32，单独校验推理误差。
    torch.save({**runtime_meta, "model_state": best_state}, pt)
    metadata = macro_json_metadata(runtime_meta, stem)
    with model_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                **metadata,
                "weights": {key: value.numpy().tolist() for key, value in best_state.items()},
            },
            file,
            separators=(",", ":"),
            allow_nan=False,
        )
    model.load_state_dict(best_state)
    parity = verify_js(model, dataset, model_path, device)
    if runtime_meta["feature_version"] == 5:
        packed = pack_actor(model, runtime_meta, stem)
        parity["binary"] = verify_js(model, dataset, model_path, device, packed)
        model_path.with_suffix(".bin").write_bytes(packed)
    report = {
        "arch": "gru_macro",
        "device": str(device),
        "seed": args.seed,
        "trainSteps": dataset.train_steps,
        "valSteps": dataset.val_steps,
        "valGroups": dataset.val_groups,
        "seqLen": args.seq_len,
        "stride": args.stride,
        "batchSize": args.batch_size,
        "delayLossWeight": args.delay_loss_weight,
        "datasetBytes": dataset_bytes,
        "preloadedGpu": preloaded,
        "waitWeight": args.wait_weight,
        "classWeightPow": args.class_weight_pow,
        "classWeights": dataset.weights.tolist(),
        "checkpointMetric": selection,
        "singleOptionRowsExcluded": dataset.single_option,
        "bestEpoch": best_epoch,
        "bestValMetrics": best_metrics,
        "epochs": history,
        "parity": parity,
        "elapsedSeconds": time.perf_counter() - started,
    }
    if mix and extras:
        report.update(
            primaryRepeat=args.primary_repeat,
            extraWeight=args.extra_weight,
            memoryMappedExtraFeatures=args.mmap_extra_features,
            combinedTrainSteps=dataset.train_steps * args.primary_repeat
            + (
                sum(source.train_steps for source in extras) * args.extra_repeat
                if args.extra_weight
                else 0
            ),
            extraSources=[str(source.path) for source in extras],
        )
    if demo is not None:
        report.update(
            demoTrainSteps=demo.train_steps,
            demoWindows=len(demo.train_windows),
            demoRepeat=args.demo_repeat,
            demoWeight=args.demo_weight,
        )
    if baseline is not None:
        report["initialValidation"] = baseline
    if extra is not None:
        report.update(
            extraRepeat=args.extra_repeat,
            extraValGroups=extra.val_groups,
            bestExtraValMetrics=best_extra,
            extraTrainSteps=extra.train_steps,
            extraValSteps=extra.val_steps,
        )
    if device.type == "cuda":
        report.update(
            peakCudaAllocatedBytes=torch.cuda.max_memory_allocated(device),
            peakCudaReservedBytes=torch.cuda.max_memory_reserved(device),
        )
    metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {pt}, {model_path}, {metrics}\nJS parity {json.dumps(parity)}", flush=True)


if __name__ == "__main__":
    main()
