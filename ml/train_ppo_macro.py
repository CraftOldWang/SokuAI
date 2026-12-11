# 链路 4 · 宏策略训练入口。Node 环境按决策返回变长转移，Python 对连续观测计算循环策略和价值，可另从同一快照采集成组轨迹训练 actor。
"""Semi-MDP recurrent PPO for Youmu's masked macro and conditional delay policy."""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import struct
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from behavior_telemetry import WIRE as BEHAVIOR_WIRE, masked_entropy_norm, summarize_behavior
from normal_rival_curriculum import NormalRivalCurriculum
from youmu_clean_curriculum import (
    YoumuCleanCurriculum,
    load_modern_anchors,
    SHARES as YOUMU_CLEAN_SHARES,
    STYLES,
)
from normal_human_aux import NormalHumanAux
from train_bc_gru import configure_gru_precision, model_dimensions, positive_int
from lua_difficulties import DEFAULT_MIX, parse_mix
from pipeline_telemetry import WORKER_TELEMETRY, resources, summarize
from training_throttle import add_limits, apply_limits, idle, nonnegative, subprocess_priority_flags
from train_bc_macro import (
    CARD_EMBED_DIM,
    CARD_EMBED_VOCAB,
    DELAYS,
    ENV_DIM,
    HAND_SLOTS,
    MACROS,
    GENERIC_MACRO_V2_SCHEMA,
    GENERIC_MACRO_V3_SCHEMA,
    GENERIC_MACRO_V3_SELF_DIM,
    GENERIC_MACRO_ENV_DIM,
    MACRO_V4_ENV_DIM,
    MACRO_V4_SCHEMA,
    MACRO_V4_SELF_DIM,
    MACRO_V5_ENV_DIM,
    MACRO_V5_SCHEMA,
    YOUMU_CARD_SCHEMAS,
    ROOT,
    SELF_DIM,
    Dataset,
    combined_loss,
    get_losses,
    MacroEncoder,
    MacroGRU as YoumuMacroGRUNet,
    has_card_tokens,
    macro_json_metadata,
    pack_actor,
    verify_js,
)
from train_ppo_gru import (
    BINARY_HEADER,
    BinaryWorkerGroup,
    SingleFrameBatch,
    as_chunks,
    map_actions,
    read_exact,
    snapshot,
    write_binary,
)

MODEL_DIR = ROOT / "output/ml-models"
TRAINING_RUNTIME = ContextVar("training_runtime", default=None)


class TrainingRuntime:
    def __init__(self, compute_lock=None):
        self.compute_lock = compute_lock
        self.rng = {}
        self.capture_entropy = False
        self.entropy = None

    def initialize_rng(self, args, device):
        if self.compute_lock is None:
            return
        saved = getattr(args, "resume_state", {})
        for kind, key in (("cpu", "torch_rng"), ("cuda", "cuda_rng")):
            if kind == "cuda" and device.type != kind:
                continue
            state = saved.get(key)
            if state is None:
                state = torch.get_rng_state() if kind == "cpu" else torch.cuda.get_rng_state(device)
            generator = torch.Generator(device=kind)
            generator.set_state(state)
            self.rng[kind] = generator


def training_guard():
    runtime = TRAINING_RUNTIME.get()
    return runtime.compute_lock if runtime and runtime.compute_lock is not None else nullcontext()


def training_rng(device):
    runtime = TRAINING_RUNTIME.get()
    return runtime.rng.get(device.type) if runtime else None


def opponent_chars(text):
    ids = tuple(int(i) for i in text.split(","))
    if len(set(ids)) != len(ids) or any(i not in range(20) for i in ids):
        raise argparse.ArgumentTypeError("Expected unique character IDs from 0 through 19")
    return ids


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a probability in [0, 1]")
    return value


def args_for_run(argv=None):
    resume_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    resume_parser.add_argument("--resume-ckpt", type=Path)
    resume_path = resume_parser.parse_known_args(argv)[0].resume_ckpt
    p = argparse.ArgumentParser(description=__doc__, parents=[resume_parser])
    p.add_argument(
        "--reset-best-on-resume",
        action="store_true",
        help="Start fresh checkpoint selection and rolling episode windows after changing the training mix",
    )
    p.add_argument(
        "--full-match-frames",
        type=positive_int,
        help="Use a BO3 curriculum with this total fighting-frame limit",
    )
    p.add_argument(
        "--reward-profile", choices=("legacy", "rival_normal_v3_3", "clean_v2"), default="legacy"
    )
    p.add_argument(
        "--youmu-clean-curriculum",
        action="store_true",
        help="Use the Round 2 BO3 and escape sparring mix",
    )
    p.add_argument(
        "--round3b-youmu", action="store_true", help="Use the V5.3 co-evolution curriculum"
    )
    p.add_argument(
        "--candidate-updates",
        type=positive_int,
        nargs="+",
        default=[],
        help="Keep immutable JSON, binary and native actor checkpoints at these updates",
    )
    p.add_argument(
        "--balance-lua-starts",
        action="store_true",
        help="Prioritize least-played Lua characters in Round 2",
    )
    p.add_argument(
        "--modern-grpo-indices",
        type=Path,
        help="Verified two-sided modern replay deck provenance by anchor",
    )
    p.add_argument(
        "--normal-pool",
        type=Path,
        help="Audited snapshot bank for the normal-rival matchup curriculum",
    )
    p.add_argument("--normal-pool-sha256")
    p.add_argument(
        "--round3a-rivals",
        action="store_true",
        help="Use the V3.4 normal rival and modern-deck curriculum",
    )
    p.add_argument(
        "--normal-lua-share",
        type=probability,
        default=0.20,
        help="Fraction of the normal curriculum's 25%% selfplay/Lua starts assigned to Lua",
    )
    p.add_argument(
        "--schedule-start-update",
        type=positive_int,
        default=1,
        help="First update at the initial LR and KL coefficients",
    )
    p.add_argument("--bc-ckpt", type=Path)
    p.add_argument(
        "--opp-char-dropout",
        type=probability,
        default=0.0,
        help="Per-training-episode opponent character masking probability",
    )
    p.add_argument(
        "--checkpoint-interval",
        type=int,
        default=20,
        help="Updates between resume checkpoints (0 disables periodic saves)",
    )
    p.add_argument(
        "--block-bonus",
        type=nonnegative,
        default=0.0,
        help="Reward for each of the first 30 successful melee blocks per episode",
    )
    p.add_argument(
        "--graze-bonus",
        type=nonnegative,
        default=0.0,
        help="Reward for each of the first 25 distinct enemy projectiles grazed per episode",
    )
    p.add_argument(
        "--wasted-spell-penalty",
        type=nonnegative,
        default=0.0,
        help="Cost-scaled penalty for each of the first 6 whiffed or ineffectively blocked spells per episode",
    )
    p.add_argument(
        "--counter-taken-penalty",
        type=nonnegative,
        default=0.0,
        help="Penalty for each of the first 5 counter-hits taken per episode",
    )
    p.add_argument("--raw-attack-spell-penalty", type=nonnegative, default=0.0)
    p.add_argument("--raw-charge-attempt-penalty", type=nonnegative, default=0.0)
    p.add_argument("--uncovered-charge-penalty", type=nonnegative, default=0.0)
    p.add_argument("--gapless-236b-bonus", type=nonnegative, default=0.0)
    p.add_argument("--gapped-236-penalty", type=nonnegative, default=0.0)
    p.add_argument("--grpo-pool", type=Path)
    p.add_argument("--grpo-pool-sha256", help="Digest from an independent training-only pool audit")
    p.add_argument(
        "--grpo-ratio",
        type=probability,
        default=0.0,
        help="Additional grouped macro steps relative to the ordinary rollout, rounded up to complete groups",
    )
    p.add_argument("--grpo-group-size", type=int, choices=range(4, 9), default=6)
    p.add_argument(
        "--grpo-max-groups", type=positive_int, help="Cap independent anchor draws per update"
    )
    p.add_argument("--grpo-horizon", type=positive_int, default=180)
    p.add_argument("--grpo-coef", type=nonnegative, default=1.0)
    p.add_argument("--grpo-adv-clip", type=nonnegative, default=3.0)
    p.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--out-tag")
    p.add_argument(
        "--p1-char",
        type=int,
        choices=range(20),
        help="Character in the generic macro BC checkpoint",
    )
    p.add_argument(
        "--opp-chars", type=opponent_chars, help="Comma-separated opponent character IDs"
    )
    p.add_argument(
        "--human-opp-models",
        nargs="+",
        type=Path,
        default=[],
        help="Character-tagged V2 frame GRU JSON policies",
    )
    p.add_argument(
        "--human-opp-prob",
        type=float,
        default=0.0,
        help="Probability of sampling an eligible human BC opponent on a fresh match",
    )
    p.add_argument(
        "--self-crush-penalty",
        type=nonnegative,
        default=0.0,
        help="Reward subtracted per Youmu guard crush, first 3 per episode",
    )
    p.add_argument(
        "--low-spirit-flight-penalty",
        type=nonnegative,
        default=0.0,
        help="Reward subtracted per fighting frame starting in flight (action 214) at spirit <=200, first 100 such frames per episode",
    )
    p.add_argument(
        "--p1-deck",
        help="Override Youmu's fresh-start deck with a God AI slot or 20 card IDs (CSV or JSON)",
    )
    p.add_argument(
        "--snapshot-pool",
        type=Path,
        help="Pressure training snapshot JSON produced by the extractor",
    )
    p.add_argument(
        "--snapshot-horizon",
        type=positive_int,
        default=180,
        help="Game frames per demonstration episode",
    )
    p.add_argument(
        "--snapshot-ratio",
        type=float,
        default=0.0,
        help="Probability of starting from a demonstration",
    )
    p.add_argument(
        "--combo-pool", type=Path, help="Compact training snapshots for the always-tech combo drill"
    )
    p.add_argument(
        "--combo-pool-sha256", help="Digest from an independent training-only pool audit"
    )
    p.add_argument(
        "--combo-ratio", type=float, default=0.0, help="Probability of starting a combo drill"
    )
    p.add_argument(
        "--combo-horizon",
        type=positive_int,
        default=200,
        help="Maximum game frames per combo drill",
    )
    p.add_argument(
        "--specialist-pool", type=Path, help="Tech, low-spirit guard and whiff snapshots"
    )
    p.add_argument("--specialist-ratio", type=float, default=0.0)
    p.add_argument("--specialist-horizon", type=positive_int, default=150)
    p.add_argument("--tech-catch-bonus", type=float, default=0.0)
    p.add_argument("--punish-bonus", type=float, default=0.0)
    p.add_argument(
        "--limit100-bonus",
        type=float,
        default=0.0,
        help="One-time reward for reaching 100 limit in a drill",
    )
    p.add_argument(
        "--combo-drop-penalty",
        type=float,
        default=0.0,
        help="Penalty when a defender recovers below 100 limit",
    )
    p.add_argument(
        "--sparring-ratio",
        type=float,
        default=0.0,
        help="Probability of choosing the defense specialist, independently of the reset",
    )
    p.add_argument(
        "--bc-aux-coef",
        "--bc-aux",
        type=float,
        default=0.0,
        help="Forward KL weight for the masked joint macro and delay policy",
    )
    p.add_argument(
        "--charged-guard-crush-bonus",
        type=nonnegative,
        help="Override the shared guard crush bonus for charged 3A/6A",
    )
    p.add_argument("--limit100-spirit-waste-penalty", type=nonnegative, default=0.0)
    p.add_argument("--remilia-rebound-punish-bonus", type=nonnegative, default=0.0)
    p.add_argument("--remilia-rebound-miss-penalty", type=nonnegative, default=0.0)
    p.add_argument(
        "--wakeup-mix", action="store_true", help="Mix rolls, guard and mash on sparring wakeup"
    )
    p.add_argument(
        "--whiff-punish", action="store_true", help="Chase pressure whiffs and interrupt 66A gaps"
    )
    p.add_argument("--demo-data", type=Path)
    p.add_argument(
        "--normal-aux-data", type=Path, help="Audited train-only labeled human decision windows"
    )
    p.add_argument(
        "--normal-aux-sha256", help="Independent SHA-256 of normal-aux-data/manifest.json"
    )
    p.add_argument(
        "--normal-aux-coef",
        type=nonnegative,
        default=0.0,
        help="Human action imitation loss weight",
    )
    p.add_argument("--normal-aux-batch-size", type=positive_int, default=24)
    p.add_argument("--normal-aux-delay-coef", type=nonnegative, default=0.25)
    p.add_argument(
        "--verified-demo-routes-sha256",
        help="Audited digest of the per-character Cleista routes.json",
    )
    p.add_argument("--demo-coef", type=nonnegative, default=0.0)
    p.add_argument("--demo-batch-size", type=positive_int, default=64)
    p.add_argument(
        "--guard-crush-bonus",
        type=float,
        default=0.0,
        help="Reward per opposing guard crush, up to 3 per episode",
    )
    p.add_argument(
        "--spirit-dmg-coef",
        type=float,
        default=0.0,
        help="Reward per point of blocked spirit damage, up to 1000 per episode",
    )
    p.add_argument(
        "--counter-hit-bonus",
        type=float,
        default=0.0,
        help="Reward per counter-hit, up to 5 per episode",
    )
    p.add_argument(
        "--escape-catch-bonus",
        type=float,
        default=0.0,
        help="Reward per hit during high jump or border escape, up to 3 per episode",
    )
    p.add_argument("--bc-json", type=Path)
    p.add_argument("--lua-difficulties", type=parse_mix, default=DEFAULT_MIX)
    p.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--worker-mode", choices=("threads", "processes"), default="processes")
    p.add_argument(
        "--node-v8-pool-size",
        type=int,
        help="Node V8 background pool size (default: 0, automatic, in threads mode; unset in processes mode)",
    )
    p.add_argument(
        "--infer-min-workers",
        type=int,
        default=0,
        help="Target workers per inference batch (0 auto, 1 disables waiting)",
    )
    p.add_argument(
        "--infer-coalesce-ms",
        type=nonnegative,
        default=1.5,
        help="Maximum milliseconds to wait for more step results (0 disables waiting)",
    )
    p.add_argument("--parity-data", type=Path)
    p.add_argument("--verify-parity", action="store_true")
    p.add_argument("--behavior-telemetry", action=argparse.BooleanOptionalAction, default=True)
    for name, default in {
        "num_envs": 48,
        "envs_per_worker": 3,
        "rollout_steps": 256,
        "chunk_len": 64,
        "total_updates": 160,
        "max_frames": 3600,
        "ppo_epochs": 4,
        "minibatch_chunks": 16,
        "max_snapshots": 6,
        "rolling_episodes": 100,
    }.items():
        p.add_argument("--" + name.replace("_", "-"), type=positive_int, default=default)
    p.add_argument("--snapshot-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    for name, default in {
        "gamma": 0.997,
        "gae_lambda": 0.96,
        "win_bonus": 10.0,
        "dmg_taken_weight": 1.2,
        "kl_coef": 0.025,
        "kl_coef_end": 0.008,
        "ent_coef": 0.008,
        "lr": 2.5e-4,
        "lr_end": 3e-5,
        "lua_prob": 0.80,
        "clip_eps": 0.2,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "opp_temp": 0.6,
    }.items():
        p.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument(
        "--rollout-infer-device",
        choices=("same", "cpu", "js"),
        default="same",
        help="Run the rollout actor on the training device, on PyTorch CPU, or inside JS workers",
    )
    add_limits(p, positive_int)
    p.add_argument(
        "--rollout-sleep-ms",
        type=nonnegative,
        default=0.0,
        help="Idle milliseconds before each rollout dispatch",
    )
    p.add_argument(
        "--minibatch-sleep-ms",
        type=nonnegative,
        default=0.0,
        help="Idle milliseconds after each PPO optimizer minibatch",
    )
    p.add_argument(
        "--update-sleep", type=nonnegative, default=0.0, help="Idle seconds between PPO updates"
    )
    p.add_argument("--workers", type=positive_int)
    p.add_argument("--updates", dest="total_updates", type=positive_int, default=argparse.SUPPRESS)
    p.add_argument("--kl-start", dest="kl_coef", type=float, default=argparse.SUPPRESS)
    p.add_argument("--kl-end", dest="kl_coef_end", type=float, default=argparse.SUPPRESS)
    p.add_argument("--anchor-models", nargs="+", type=Path, default=[])
    if resume_path:
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        defaults = dict(saved["args"])
        for key in ("anchor_models", "human_opp_models"):
            if key in defaults:
                defaults[key] = [Path(path) for path in defaults[key]]
        if defaults.get("opp_chars") is not None:
            defaults["opp_chars"] = tuple(defaults["opp_chars"])
        # num_envs already includes the effect of the --workers shorthand.
        defaults.pop("workers", None)
        defaults.pop("reset_best_on_resume", None)
        p.set_defaults(
            **{
                action.dest: defaults[action.dest]
                for action in p._actions
                if action.dest in defaults and action.dest != "resume_ckpt"
            }
        )
    args = p.parse_args(argv)
    if args.node_v8_pool_size is not None and args.node_v8_pool_size < 0:
        p.error("--node-v8-pool-size must be nonnegative")
    if args.reset_best_on_resume and not resume_path:
        p.error("--reset-best-on-resume requires --resume-ckpt")
    if args.infer_min_workers < 0:
        p.error("--infer-min-workers must be nonnegative")
    if resume_path:
        args.resume_state = saved
    if args.bc_ckpt is None:
        args.bc_ckpt = MODEL_DIR / (
            f"generic_bc_char{args.p1_char}.pt"
            if args.p1_char not in (None, 5)
            else "youmu_bc_macro_v2.pt"
        )
    if not 0 <= args.human_opp_prob <= 1 or (args.human_opp_prob and not args.human_opp_models):
        p.error("--human-opp-prob requires a probability in [0,1] and models when positive")
    if args.workers:
        args.num_envs = args.workers * args.envs_per_worker
    args.anchor_models = [path.resolve(strict=True) for path in args.anchor_models]
    if args.num_envs % args.envs_per_worker or args.rollout_steps % args.chunk_len:
        p.error("num-envs and rollout-steps must divide into whole workers and recurrent chunks")
    if not (0 < args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 <= args.lua_prob <= 1):
        p.error("Invalid discount, GAE lambda or Lua probability")
    if min(args.snapshot_interval, args.checkpoint_interval) < 0 or args.max_frames > 65535:
        p.error("Invalid snapshot interval or macro duration bound")
    if args.out_tag is not None and Path(args.out_tag).name != args.out_tag:
        p.error("out-tag must be a filename stem")
    if not (
        0 <= args.snapshot_ratio <= 1
        and 0 <= args.sparring_ratio <= 1
        and args.snapshot_horizon <= 65535
    ):
        p.error("Invalid sparring/snapshot probability or snapshot horizon")
    if args.snapshot_ratio and not args.snapshot_pool:
        p.error("--snapshot-ratio requires --snapshot-pool")
    if not (
        0 <= args.combo_ratio <= 1
        and 0 <= args.specialist_ratio <= 1
        and args.snapshot_ratio + args.combo_ratio + args.specialist_ratio <= 1
    ):
        p.error("snapshot-ratio, combo-ratio and specialist-ratio must sum to at most 1")
    if args.specialist_ratio and not args.specialist_pool:
        p.error("--specialist-ratio requires --specialist-pool")
    if args.specialist_horizon > 65535 or any(
        not math.isfinite(v) or v < 0 for v in (args.tech_catch_bonus, args.punish_bonus)
    ):
        p.error("Invalid specialist horizon or reward coefficients")
    if args.combo_ratio and not args.combo_pool:
        p.error("--combo-ratio requires --combo-pool")
    if args.full_match_frames and (
        args.full_match_frames > 65535
        or args.lua_prob + args.human_opp_prob > 1
        or args.snapshot_ratio + args.combo_ratio + args.specialist_ratio + args.sparring_ratio > 1
    ):
        p.error("Invalid BO3 curriculum frame limit or sampling probabilities")
    if args.schedule_start_update > 1 and (
        not resume_path or args.schedule_start_update > saved["update"] + 1
    ):
        p.error("The schedule must start by the first update of this run")
    for kind in ("combo", "grpo", "normal"):
        digest = getattr(args, f"{kind}_pool_sha256")
        if digest is not None and (
            not getattr(args, f"{kind}_pool")
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            p.error(f"--{kind}-pool-sha256 requires a pool and a lowercase SHA-256 digest")
    if args.normal_pool and (
        not args.normal_pool_sha256
        or args.reward_profile != "rival_normal_v3_3"
        or not args.full_match_frames
    ):
        p.error("--normal-pool requires its SHA-256, rival_normal_v3_3 and --full-match-frames")
    if args.round3a_rivals and (not args.normal_pool or args.p1_deck is not None):
        p.error("--round3a-rivals requires a verified normal pool and modern decks")
    if args.round3b_youmu and not args.youmu_clean_curriculum:
        p.error("--round3b-youmu requires --youmu-clean-curriculum")
    if args.normal_pool and any(
        (
            args.combo_ratio,
            args.snapshot_ratio,
            args.specialist_ratio,
            args.sparring_ratio,
            args.human_opp_prob,
        )
    ):
        p.error("--normal-pool has its own reset and opponent distribution")
    if args.reward_profile == "rival_normal_v3_3" and args.grpo_ratio:
        p.error("rival_normal_v3_3 requires GRPO off")
    if args.youmu_clean_curriculum and (
        args.reward_profile != "clean_v2"
        or not args.grpo_pool_sha256
        or not args.modern_grpo_indices
        or args.normal_pool
        or args.p1_deck is not None
        or any(
            (
                args.snapshot_ratio,
                args.combo_ratio,
                args.specialist_ratio,
                args.sparring_ratio,
                args.human_opp_prob,
            )
        )
    ):
        p.error(
            "Youmu Round 2 uses clean_v2, a verified GRPO pool, modern decks and its own opponent distribution"
        )
    digest = args.verified_demo_routes_sha256
    if digest is not None and (
        not args.demo_data or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
    ):
        p.error("--verified-demo-routes-sha256 requires --demo-data and a lowercase SHA-256 digest")
    if args.normal_aux_coef or args.normal_aux_data or args.normal_aux_sha256:
        if not (
            args.reward_profile == "rival_normal_v3_3"
            and args.normal_aux_coef > 0
            and args.normal_aux_data
            and len(args.normal_aux_sha256 or "") == 64
            and all(c in "0123456789abcdef" for c in args.normal_aux_sha256)
        ):
            p.error(
                "Normal human supervision requires rival_normal_v3_3, a positive coefficient, a dataset and its manifest SHA-256"
            )
    if args.combo_horizon > 65535 or any(
        not math.isfinite(v) or v < 0 for v in (args.limit100_bonus, args.combo_drop_penalty)
    ):
        p.error("Invalid combo horizon or reward coefficients")
    if (
        args.grpo_ratio
        and not args.grpo_pool
        or args.grpo_horizon > 65535
        or not all(math.isfinite(v) and v >= 0 for v in (args.grpo_coef, args.grpo_adv_clip))
    ):
        p.error("Invalid GRPO pool, horizon or coefficient")
    args.pressure_reward = {
        "guardCrush": args.guard_crush_bonus,
        "spiritDamage": args.spirit_dmg_coef,
        "counterHit": args.counter_hit_bonus,
        "escapeCatch": args.escape_catch_bonus,
        "graze": args.graze_bonus,
        "wastedSpell": args.wasted_spell_penalty,
    }
    if args.block_bonus:
        args.pressure_reward["block"] = args.block_bonus
    if args.counter_taken_penalty:
        args.pressure_reward["counterTaken"] = args.counter_taken_penalty
    if args.charged_guard_crush_bonus is not None:
        args.pressure_reward["chargedGuardCrush"] = args.charged_guard_crush_bonus
    if args.demo_coef and not args.demo_data:
        p.error("--demo-coef requires --demo-data")
    new_shaping = {
        "limit100SpiritWaste": args.limit100_spirit_waste_penalty,
        "remiliaReboundPunish": args.remilia_rebound_punish_bonus,
        "remiliaReboundMiss": args.remilia_rebound_miss_penalty,
        "rawAttackSpell": args.raw_attack_spell_penalty,
        "rawChargeAttempt": args.raw_charge_attempt_penalty,
        "uncoveredCharge": args.uncovered_charge_penalty,
        "gapless236b": args.gapless_236b_bonus,
        "gapped236": args.gapped_236_penalty,
    }
    args.pressure_reward.update({key: value for key, value in new_shaping.items() if value})
    if args.reward_profile != "legacy":
        flags = {part.split("=", 1)[0] for part in (argv if argv is not None else sys.argv[1:])}
        profile_owned = (
            "win_bonus",
            "dmg_taken_weight",
            "guard_crush_bonus",
            "spirit_dmg_coef",
            "counter_hit_bonus",
            "escape_catch_bonus",
            "block_bonus",
            "graze_bonus",
            "wasted_spell_penalty",
            "counter_taken_penalty",
            "self_crush_penalty",
            "low_spirit_flight_penalty",
            "charged_guard_crush_bonus",
            "limit100_bonus",
            "combo_drop_penalty",
            "tech_catch_bonus",
            "punish_bonus",
            "limit100_spirit_waste_penalty",
            "remilia_rebound_punish_bonus",
            "remilia_rebound_miss_penalty",
            "raw_attack_spell_penalty",
            "raw_charge_attempt_penalty",
            "uncovered_charge_penalty",
            "gapless_236b_bonus",
            "gapped_236_penalty",
        )
        conflicting = flags.intersection("--" + key.replace("_", "-") for key in profile_owned)
        if conflicting:
            p.error("Named reward coefficients are fixed; omit " + ", ".join(sorted(conflicting)))
        if "--ent-coef" not in flags and not resume_path:
            args.ent_coef = 0.0
        args.pressure_reward = {}
    if any(
        not math.isfinite(v) or v < 0 for v in (*args.pressure_reward.values(), args.bc_aux_coef)
    ):
        p.error("Pressure and BC auxiliary coefficients must be finite and nonnegative")
    return args


# 环境通信。线程池外层的两个小端 uint32 分别是 worker ID 和负载长度，控制消息使用保留 ID。
POOL_HEADER = struct.Struct("<II")
POOL_CONTROL = 0xFFFFFFFF
POOL_CLOSE = POOL_HEADER.pack(POOL_CONTROL, 0)
PACKET_SIZE = struct.Struct("<I")
ROLLOUT_HEADER = struct.Struct("<Id")
UPDATE_P1_WEIGHTS = 5
ROLLOUT = 6
WEIGHT_ACK = struct.Struct("<Bd")


class MacroThreadPool:
    def __init__(self, host, count):
        self.host = host
        self.write_lock = Lock()
        self.replies = [Queue() for _ in range(count)]
        self.control = Queue()
        self.steps = {}
        self.error = None
        self.workers = [MacroThreadWorker(self, index) for index in range(count)]
        self.reader = Thread(target=self.read_replies, name="macro-pool-ipc", daemon=True)
        self.reader.start()

    def read_replies(self):
        try:
            while True:
                index, size = POOL_HEADER.unpack(read_exact(self.host.stdout, POOL_HEADER.size))
                if index == POOL_CONTROL and size == WEIGHT_ACK.size:
                    self.control.put(read_exact(self.host.stdout, WEIGHT_ACK.size))
                    continue
                if index >= len(self.replies) or not size:
                    raise ValueError(f"Invalid macro thread pool response for worker {index}")
                packet = read_exact(self.host.stdout, size)
                with self.write_lock:
                    step = self.steps.pop(index, None)
                if step is None:
                    self.replies[index].put(packet)
                else:
                    complete, future = step
                    try:
                        future.set_result(complete(index, packet))
                    except Exception as error:
                        future.set_exception(error)
        except (EOFError, OSError, ValueError) as error:
            with self.write_lock:
                self.error = error
                for _, future in self.steps.values():
                    future.set_exception(error)
                self.steps.clear()
            for reply in self.replies:
                reply.put(error)
            self.control.put(error)

    def update_weights(self, payload):
        with self.write_lock:
            if self.error:
                raise RuntimeError("Macro thread pool closed its output") from self.error
            write_binary(
                self.host,
                POOL_HEADER.pack(POOL_CONTROL, 1 + len(payload))
                + bytes([UPDATE_P1_WEIGHTS])
                + payload,
            )
        reply = self.control.get()
        if isinstance(reply, Exception):
            raise RuntimeError("Macro thread pool failed to sync weights") from reply
        return reply

    def send_steps(self, group, actions, width, complete):
        packets, futures = [], []
        for i, worker in enumerate(group):
            body = actions[i * width : (i + 1) * width].tobytes()
            packets.append(POOL_HEADER.pack(worker, 1 + len(body)) + b"\x02" + body)
            futures.append(Future())
        with self.write_lock:
            if self.error:
                raise RuntimeError("Macro thread pool closed its output") from self.error
            for worker, future in zip(group, futures):
                self.steps[worker] = (complete, future)
            write_binary(self.host, b"".join(packets))
        return futures


class MacroThreadWorker:
    def __init__(self, pool, index):
        self.pool = pool
        self.index = index
        self.pid = pool.host.pid
        self.stdin = self

    def write(self, data):
        with self.pool.write_lock:
            write_binary(self.pool.host, POOL_HEADER.pack(self.index, len(data)) + data)
        return len(data)

    def receive(self):
        response = self.pool.replies[self.index].get()
        if isinstance(response, Exception):
            raise RuntimeError(
                f"Macro worker {self.index} lost its host ({self.pid})"
            ) from response
        return response


class MacroWorkers(BinaryWorkerGroup):
    def __init__(
        self,
        workers,
        envs_per_worker,
        env_dim,
        self_dim=SELF_DIM,
        behavior=False,
        *,
        macro_schema=None,
    ):
        super().__init__(workers, envs_per_worker, self_dim, env_dim)
        self.env_dim = env_dim
        generic_v3 = macro_schema == GENERIC_MACRO_V3_SCHEMA
        card_tokens = generic_v3 or env_dim in (MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM)
        self.tag = (
            b"MGV3"
            if generic_v3
            else {
                91: b"MCV2",
                102: b"MCV3",
                MACRO_V4_ENV_DIM: b"MCV4",
                MACRO_V5_ENV_DIM: b"MCV5",
            }.get(env_dim, b"")
        )
        self.thread_pool = workers[0].pool if isinstance(workers[0], MacroThreadWorker) else None
        k = envs_per_worker
        fields = [
            ("self", "<f4", (k, self_dim)),
            ("env", "<f4", (k, env_dim)),
            ("selfAct", "<i4", (k,)),
            ("oppAct", "<i4", (k,)),
            ("reward", "<f4", (k,)),
            ("dt", "<u2", (k,)),
            ("done", "u1", (k,)),
            ("isCancel", "u1", (k,)),
            ("macroMask", "u1", (k, MACROS)),
            ("delayMask", "u1", (k, MACROS)),
        ]
        n = len(workers) * k
        self.obs_keys += ("macroMask", "delayMask", "isCancel")
        self.observations += (
            np.empty((n, MACROS), np.uint8),
            np.empty((n, MACROS), np.uint8),
            np.empty(n, np.uint8),
        )
        if card_tokens:
            for key in ("selfCards", "oppCards"):
                fields.append((key, "<u2", (k, HAND_SLOTS)))
                self.obs_keys += (key,)
                self.observations += (np.empty((n, HAND_SLOTS), np.uint16),)
        self.behavior = behavior
        self.opponents = np.empty(n, np.uint16) if behavior else None
        if behavior:
            fields.append(("opponent", "<u2", (k,)))
            self.obs_keys += ("opponent",)
            self.observations += (self.opponents,)
        self.body_dtype = np.dtype(fields)
        local = {name: (dtype, shape[1:]) for name, dtype, shape in fields}
        transition_fields = ["self", "env", "selfAct", "oppAct", "macroMask", "delayMask"]
        if card_tokens:
            transition_fields += ["selfCards", "oppCards"]
        if behavior:
            transition_fields.append("opponent")
        self.transition_dtype = np.dtype(
            [(key, *local[key]) for key in transition_fields]
            + [
                ("action", "u1", (2,)),
                ("reward", "<f4"),
                ("dt", "<u2"),
                ("done", "u1"),
                ("ms", "<f8"),
            ]
        )
        self.dt = np.zeros(n, dtype=np.uint16)
        self.step_samples = None
        self.batch_sizes = []
        self.rollout_samples = []
        self.rollout_step_times = []

    @property
    def frame_observations(self):
        return self.observations[:-1] if self.behavior else self.observations

    def start_update(self):
        self.step_samples = [[] for _ in self.workers]
        self.batch_sizes.clear()
        self.rollout_samples = [[] for _ in self.workers]
        self.rollout_step_times.clear()

    def sync_actor(self, actor, readers, meta=None):
        with training_guard():
            payload = pack_actor(actor, meta)
        if self.thread_pool:
            responses = [self.thread_pool.update_weights(payload)]
        else:
            packet = struct.pack("<BI", UPDATE_P1_WEIGHTS, len(payload)) + payload

            def update(worker):
                write_binary(worker, packet)
                return read_exact(worker.stdout, WEIGHT_ACK.size)

            responses = list(readers.map(update, self.workers))
        acknowledgements = [WEIGHT_ACK.unpack(reply) for reply in responses]
        if any(
            op != UPDATE_P1_WEIGHTS or not math.isfinite(ms) or ms < 0
            for op, ms in acknowledgements
        ):
            raise ValueError("Invalid macro actor sync acknowledgement")
        return max(ms for _, ms in acknowledgements)

    def request_rollout(self, index, steps, configs, grouped=False):
        request = dict(steps=steps, configs=configs)
        if grouped:
            request["grouped"] = True
        body = json.dumps(request, separators=(",", ":")).encode()
        write_binary(self.workers[index], struct.pack("<BI", ROLLOUT, len(body)) + body)

    def receive_rollout(self, index, hidden_dim):
        # A length-prefixed reply contains metadata, timing, each env's
        # starting hidden state and transitions, then the bootstrap frames.
        worker = self.workers[index]
        if self.thread_pool:
            packet = memoryview(worker.receive())
            (length,) = PACKET_SIZE.unpack_from(packet)
            packet = packet[PACKET_SIZE.size :]
            if length != len(packet):
                raise ValueError("Invalid local rollout response length")
        else:
            (length,) = PACKET_SIZE.unpack(read_exact(worker.stdout, PACKET_SIZE.size))
            packet = read_exact(worker.stdout, length)
        metadata_size, total = ROLLOUT_HEADER.unpack_from(packet)
        end = ROLLOUT_HEADER.size + metadata_size
        metadata = json.loads(bytes(packet[ROLLOUT_HEADER.size : end]))
        sample = WORKER_TELEMETRY.unpack_from(packet, end)
        offset = end + WORKER_TELEMETRY.size
        k = self.envs_per_worker
        hidden = np.frombuffer(packet, dtype="<f4", count=k * hidden_dim, offset=offset).reshape(
            k, hidden_dim
        )
        offset += hidden.nbytes
        records = np.frombuffer(
            packet, dtype=self.transition_dtype, count=sum(metadata["counts"]), offset=offset
        )
        offset += records.nbytes
        if len(packet) != offset + self.body_dtype.itemsize:
            raise ValueError("Invalid local rollout record count")
        body = np.frombuffer(packet, dtype=self.body_dtype, count=1, offset=offset)[0]
        self.record_step(index, body, [])
        self.rollout_samples[index].append((total, *sample))
        self.rollout_step_times.append(records["ms"].copy())
        return metadata, hidden, records, total

    def drain_gc(self):
        for worker in self.workers:
            write_binary(worker, b"\x04")
        count, pause = 0, 0.0
        if self.behavior:
            self.behavior_totals = np.zeros(BEHAVIOR_WIRE.size // 8, np.float64)
        for worker in self.workers:
            if self.thread_pool:
                packet = worker.receive()
                if self.behavior:
                    tail, packet = packet[-BEHAVIOR_WIRE.size :], packet[: -BEHAVIOR_WIRE.size]
                sample = self.decode_packet(packet)[3]
            else:
                sample = self.receive_process(worker)[3]
                if self.behavior:
                    tail = read_exact(worker.stdout, BEHAVIOR_WIRE.size)
            if self.behavior:
                self.behavior_totals += np.frombuffer(tail, dtype="<f8")
            count += int(sample[-2])
            pause += sample[-1]
        return count, pause

    def receive(self, worker):
        if isinstance(worker, MacroThreadWorker):
            return self.decode_packet(worker.receive())[:3]
        return self.receive_process(worker)[:3]

    def receive_process(self, worker):
        try:
            if self.tag and read_exact(worker.stdout, len(self.tag)) != self.tag:
                raise ValueError("Worker macro schema mismatch")
            js_ms, metadata_size = BINARY_HEADER.unpack(
                read_exact(worker.stdout, BINARY_HEADER.size)
            )
            body = read_exact(worker.stdout, self.body_dtype.itemsize + WORKER_TELEMETRY.size)
            metadata = json.loads(read_exact(worker.stdout, metadata_size)) if metadata_size else []
        except EOFError as error:
            raise RuntimeError(
                f"Environment worker {worker.pid} closed its output (exit={worker.poll()})"
            ) from error
        sample = WORKER_TELEMETRY.unpack_from(body, self.body_dtype.itemsize)
        return np.frombuffer(body, dtype=self.body_dtype, count=1)[0], metadata, js_ms, sample

    def decode_packet(self, packet):
        if not packet.startswith(self.tag):
            raise ValueError("Worker macro schema mismatch")
        js_ms, metadata_size = BINARY_HEADER.unpack_from(packet, len(self.tag))
        offset = len(self.tag) + BINARY_HEADER.size
        end = offset + self.body_dtype.itemsize
        metadata_start = end + WORKER_TELEMETRY.size
        if len(packet) != metadata_start + metadata_size:
            raise ValueError("Invalid macro thread pool response size")
        body = np.frombuffer(packet, dtype=self.body_dtype, count=1, offset=offset)[0]
        return (
            body,
            json.loads(packet[metadata_start:]) if metadata_size else [],
            js_ms,
            WORKER_TELEMETRY.unpack_from(packet, end),
        )

    def record_step(self, i, body, metadata):
        k = self.envs_per_worker
        selected = slice(i * k, (i + 1) * k)
        for dest, key in zip(self.observations, self.obs_keys):
            dest[selected] = body[key]
        self.rewards[selected] = body["reward"]
        self.dones[selected] = body["done"]
        self.dt[selected] = body["dt"]
        return [(i * k + item.pop("envIndex"), item) for item in metadata]

    def receive_thread_step(self, i, packet):
        body, metadata, js_ms, sample = self.decode_packet(packet)
        self.step_samples[i].append((js_ms, *sample))
        return self.record_step(i, body, metadata), js_ms

    def recv_step(self, workers):
        episodes = []
        ms = 0.0
        for i in range(workers.start, workers.stop):
            body, metadata, js_ms, sample = self.receive_process(self.workers[i])
            self.step_samples[i].append((js_ms, *sample))
            episodes.extend(self.record_step(i, body, metadata))
            ms += js_ms
        return episodes, ms


class MacroFrameBatch(SingleFrameBatch):
    def __init__(self, checkpoint, num_envs, pin_memory=False):
        super().__init__({**checkpoint, "use_action_mask": False}, num_envs, pin_memory)
        self.hands = ()
        if has_card_tokens(checkpoint):
            cards = tuple(
                torch.empty((num_envs, HAND_SLOTS), dtype=torch.int32, pin_memory=pin_memory)
                for _ in range(2)
            )
            self.hands = tuple(hand.numpy() for hand in cards)
            self.tensors += cards

    def load(self, observations, envs=slice(None), packed=None):
        if packed is None:
            packed = envs
        own, env, self_act, opp_act = (field[envs] for field in observations[:4])
        np.subtract(own, self.self_mean, out=self.self_x[packed])
        self.self_x[packed] /= self.self_std
        np.subtract(env, self.env_mean, out=self.env_x[packed])
        self.env_x[packed] /= self.env_std
        map_actions(self_act, self.self_vocab, self.self_act[packed])
        map_actions(opp_act, self.opp_vocab, self.opp_act[packed])
        if self.mask_prev_input:
            self.self_x[packed, 19:29] = 0
        for dest, tokens in zip(self.hands, observations[-2:]):
            np.copyto(dest[packed], tokens[envs])

    def load_rollout(self, records):
        flat = records.reshape(-1)
        self.load(
            [
                flat[key]
                for key in (
                    "self",
                    "env",
                    "selfAct",
                    "oppAct",
                    *(("selfCards", "oppCards") if self.hands else ()),
                )
            ]
        )


class RolloutStaging:
    def __init__(self, meta, num_envs, device):
        self.pinned = device.type == "cuda"
        self.batch = MacroFrameBatch(meta, num_envs, pin_memory=self.pinned)
        self.masks = torch.empty((num_envs, MACROS), dtype=torch.bool, pin_memory=self.pinned)
        self.delays = torch.empty_like(self.masks, dtype=torch.uint8, pin_memory=self.pinned)
        self.indices = torch.empty((num_envs, 2), dtype=torch.long, pin_memory=self.pinned)
        self.terminals = torch.empty(num_envs, dtype=torch.bool, pin_memory=self.pinned)
        self.commands = torch.empty((num_envs, 2), dtype=torch.uint8, pin_memory=self.pinned)
        self.source = (*self.batch.tensors, self.masks, self.delays, self.indices, self.terminals)
        self.device = (
            tuple(torch.empty_like(t, device=device) for t in self.source)
            if self.pinned
            else self.source
        )
        (
            self.macro_array,
            self.delay_array,
            self.index_array,
            self.terminal_array,
            self.command_array,
        ) = (
            t.numpy()
            for t in (self.masks, self.delays, self.indices, self.terminals, self.commands)
        )

    def to_device(self, size):
        slices = tuple(t[:size] for t in self.device)
        if self.pinned:
            for target, source in zip(slices, self.source):
                target.copy_(source[:size], non_blocking=True)
        return slices


def stop_worker(worker, close_packet=b"\x03"):
    normal_exit = False
    try:
        if worker.poll() is None:
            write_binary(worker, close_packet)
        worker.stdin.close()
        normal_exit = worker.wait(timeout=5) == 0
    except (OSError, subprocess.TimeoutExpired):
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    finally:
        worker.stdout.close()
        if not worker.stdin.closed:
            worker.stdin.close()
    return normal_exit


def node_worker_command(args):
    threaded = args.worker_mode == "threads"
    size = args.node_v8_pool_size
    if size is None and threaded:
        size = 0
    flags = [] if size is None else [f"--v8-pool-size={size}"]
    entry = "rl-env-worker-pool.mjs" if threaded else "rl-env-worker-macro.mjs"
    return ["node", *flags, str(ROOT / "ml" / entry)]


class CriticMacroGRUNet(MacroEncoder):
    def __init__(self, *dims, **schema):
        super().__init__(*dims, **schema)
        self.value_head = nn.Linear(self.gru.hidden_size, 1)

    def forward(self, obs, hidden, resets=None):
        encoded, hidden = self.encode_observations(obs, hidden, resets)
        return self.value_head(encoded).squeeze(-1), hidden


def masked_log_probs(logits, mask):
    return logits.masked_fill(~mask, -1e9).log_softmax(-1)


def gather(log_probs, ids):
    return log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)


def delay_logits(model, hidden, macro):
    return model.delay_head(torch.cat((hidden, model.macro_emb(macro)), dim=-1))


def conditioned(model, hidden, macro, mask, shifts):
    bits = gather(mask, macro)
    legal = ((bits.unsqueeze(-1) >> shifts) & 1).bool()
    return masked_log_probs(delay_logits(model, hidden, macro), legal), legal.sum(-1) > 1


# 动作分两次采样：先在合法宏中选，再按该宏的位掩码选延迟。只有一种延迟时，联合对数概率只需宏项。
def sample_rollout_actions(actor, frames, hidden, macro_mask, delay_mask, shifts, generators=None):
    sequence = tuple(x.unsqueeze(1) for x in frames)
    z, h = actor.encode_observations(sequence, hidden)
    z = z[:, 0]
    macro_log = masked_log_probs(actor.macro_head(z), macro_mask)
    macro_p = macro_log.exp()
    generator = training_rng(z.device)
    rng = {"generator": generator} if generator is not None else {}
    runtime = TRAINING_RUNTIME.get()
    if runtime and runtime.capture_entropy:
        runtime.entropy = masked_entropy_norm(macro_log, macro_mask, macro_p)

    def sample(probabilities):
        if generators is None:
            return torch.multinomial(probabilities, 1, **rng).squeeze(-1)
        return torch.cat(
            [torch.multinomial(row, 1, generator=g) for row, g in zip(probabilities, generators)]
        )

    macro = sample(macro_p)
    delay_log, multi = conditioned(actor, z, macro, delay_mask, shifts)
    delay = sample(delay_log.exp())
    return (
        torch.stack((macro, delay), dim=-1),
        gather(macro_log, macro) + multi * gather(delay_log, delay),
        h,
    )


# bc_forward_kl 计算 KL(BC‖actor)：在共同掩码上求宏项，再用 BC 的宏概率加权各宏的条件延迟 KL。单选延迟贡献为零。
def bc_forward_kl(
    actor, ref, active, frozen, macro_log, ref_macro, durations, shifts, ref_delays=None, valid=None
):
    # KL(ref || actor) of the joint policy. Singleton delay supports contribute zero.
    macro_kl = (ref_macro.exp() * (ref_macro - macro_log)).sum(-1)
    batch, step, macro = (durations.bitwise_and(durations - 1) != 0).nonzero(as_tuple=True)
    legal = ((durations[batch, step, macro, None] >> shifts) & 1).bool()
    log_p = masked_log_probs(delay_logits(actor, active[batch, step], macro), legal)
    with torch.no_grad():
        log_q = (
            masked_log_probs(delay_logits(ref, frozen[batch, step], macro), legal)
            if ref_delays is None
            else ref_delays[batch, step, macro]
        )
    delay_kl = (log_q.exp() * (log_q - log_p)).sum(-1)
    if valid is not None:
        return (
            macro_kl[valid].mean()
            + (ref_macro[batch, step, macro].exp() * delay_kl).sum() / valid.sum()
        )
    return (
        macro_kl.mean() + (ref_macro[batch, step, macro].exp() * delay_kl).sum() / macro_kl.numel()
    )


def semi_mdp_gae(reward, dt, done, values, next_value, gamma, lam):
    """Rewards already include within-step discounting from the engine worker."""
    # 半马尔可夫 GAE：worker 已折扣宏内奖励；下一状态价值乘 γ^dt，下一步优势乘 (γλ)^dt。done 同时切断两项。
    discount = np.power(np.float32(gamma), dt.astype(np.float32)) * ~done
    trace = np.power(np.float32(gamma * lam), dt.astype(np.float32)) * ~done
    advantages = np.empty_like(values)
    after = next_value.copy()
    carried = np.zeros_like(after)
    for t in range(len(reward) - 1, -1, -1):
        delta = reward[t] + discount[t] * after - values[t]
        carried = delta + trace[t] * carried
        advantages[t] = carried
        after = values[t]
    return advantages


def check_gae():
    r = np.array([[2.0], [3.0]], np.float32)
    dt = np.array([[2], [4]], np.uint16)
    done = np.array([[False], [True]])
    values = np.array([[1.0], [0.5]], np.float32)
    a = semi_mdp_gae(r, dt, done, values, np.array([99.0], np.float32), 0.9, 0.8)
    np.testing.assert_allclose(
        a[:, 0], [2 + 0.9**2 * 0.5 - 1 + (0.9 * 0.8) ** 2 * 2.5, 2.5], rtol=1e-6
    )


def model_character(path):
    model = json.loads(path.read_bytes())
    if model.get("arch") == "youmu-2c-jump":
        return model_character((path.parent / model["base"]).resolve())
    return model.get("charId", 5)


def snapshot_characters(path):
    pool = json.loads(path.read_bytes())
    for row in (pool, *pool["snapshots"]):
        for key in ("targetChar", "opponent", "p1", "p2", "p1Char", "p2Char", "oppCharId"):
            char = row.get(key)
            if isinstance(char, dict):
                char = char.get("charId", char.get("characterId"))
            if char is not None:
                if type(char) is not int or char not in range(20):
                    raise ValueError(f"Invalid {key} character ID {char!r} in {path}")
                yield char
    if pool.get("format") == "pressure-training/v1" and pool.get("targetChar") is None:
        yield 5


# 开局采样。Opponents 管理可选角色、脚本、示范模型和自博弈快照，按种子与课程生成对手配置。
class Opponents:
    def __init__(self, args, bc_path):
        self.args = args
        self.names, self.weights = zip(*args.lua_difficulties)
        self.bc_path = bc_path
        self.v4 = getattr(args, "macro_v4", False)
        self.youmu_cards = self.v4 or getattr(args, "macro_v5", False)
        self.anchor_chars = {path: model_character(path) for path in args.anchor_models}
        for path, char in self.anchor_chars.items():
            if type(char) is not int or char not in range(20):
                raise ValueError(f"Invalid anchor model character ID {char!r}: {path}")
        self.snapshots = deque()
        if saved := getattr(args, "resume_state", None):
            original_stem = saved["args"].get(
                "model_stem", args.resume_ckpt.stem.removesuffix("_resume")
            )
            original_dir = (
                Path(saved["args"].get("out_dir", args.resume_ckpt.parent))
                / f"{original_stem}_pool"
            )
            for name in saved.get("pool_snapshots", [])[-args.max_snapshots :]:
                path = original_dir / name
                if not path.is_file() and not Path(name).is_absolute():
                    path = args.resume_ckpt.parent / f"{original_stem}_pool" / name
                if path.is_file():
                    self.snapshots.append(path)
        self.allowed = args.opp_chars or (
            tuple(range(20)) if args.all_chars and args.p1_char is None else (5,)
        )
        self.humans = []
        self.human_chars = set()
        for path in args.human_opp_models:
            model = json.loads(path.read_bytes())
            char = model.get("charId")
            layout = (
                model.get("arch"),
                model.get("featureVersion"),
                model.get("selfDim"),
                model.get("envDim"),
                model.get("delay"),
            )
            generic_v3 = model.get("macroSchema", model.get("schema")) == GENERIC_MACRO_V3_SCHEMA
            generic_layout = (
                "gru_macro",
                3 if generic_v3 else 2,
                GENERIC_MACRO_V3_SELF_DIM if generic_v3 else SELF_DIM,
                GENERIC_MACRO_ENV_DIM,
                0,
            )
            generic = layout == generic_layout and model.get("macroMode") == "generic"
            if (
                (not generic and layout != ("gru", 2, 61, 71, 0))
                or type(char) is not int
                or char not in range(20)
            ):
                raise ValueError(f"Invalid human BC model: {path}")
            self.human_chars.add(char)
            if char in self.allowed:
                self.humans.append((char, path.resolve()))
        if args.human_opp_prob and not self.humans:
            raise ValueError("No human BC models match --opp-chars")
        if not args.all_chars and self.allowed != (5,):
            raise ValueError("Mirror macro checkpoints support only opponent 5")
        self.snapshot_chars = ()
        self.normal = (
            NormalRivalCurriculum(args, self.anchor_chars)
            if getattr(args, "normal_pool", None)
            else None
        )
        self.youmu_clean = (
            YoumuCleanCurriculum(args, self.anchor_chars)
            if getattr(args, "youmu_clean_curriculum", False)
            else None
        )
        if args.snapshot_ratio:
            descriptors = json.loads(args.snapshot_pool.read_bytes())["snapshots"]
            present = {row["opponent"] for row in descriptors}
            self.snapshot_chars = tuple(c for c in self.allowed if c in present)
            if not self.snapshot_chars:
                raise ValueError("Snapshot pool contains no requested opponents")

    def worker_chars(self):
        chars = {
            5 if self.args.p1_char is None else self.args.p1_char,
            *self.allowed,
            *self.anchor_chars.values(),
            *self.human_chars,
        }
        for path in (self.args.snapshot_pool, self.args.combo_pool, self.args.specialist_pool):
            if path is not None:
                chars.update(snapshot_characters(path))
        if self.normal:
            chars.update(self.normal.chars)
        return tuple(sorted(chars))

    def worker_resources(self):
        args = self.args
        models = []
        if args.human_opp_prob:
            models.extend(path for _, path in self.humans)
        if args.lua_prob < 1:
            models.extend(path for path, char in self.anchor_chars.items() if char in self.allowed)
            learner = 5 if args.p1_char is None else args.p1_char
            if learner in self.allowed:
                models.extend(self.snapshots or [self.bc_path])
        resources = [("model", str(path.resolve())) for path in dict.fromkeys(models)]
        if self.youmu_clean:
            resources.append(
                (
                    "pool",
                    str(self.youmu_clean.path),
                    {"grpo": True, "verifiedSha256": self.youmu_clean.digest},
                )
            )
        if self.normal:
            resources.append(
                (
                    "pool",
                    str(self.normal.path),
                    {"normal": True, "verifiedSha256": self.normal.digest},
                )
            )
        for kind, path, ratio in (
            ("specialist", args.specialist_pool, args.specialist_ratio),
            ("combo", args.combo_pool, args.combo_ratio),
            ("pressure", args.snapshot_pool, args.snapshot_ratio),
        ):
            if ratio:
                options = {
                    "specialist": kind == "specialist",
                    "combo": kind == "combo",
                    "generic": kind == "combo" and (args.p1_char is not None or self.youmu_cards),
                }
                if kind == "combo" and args.combo_pool_sha256 is not None:
                    options["verifiedSha256"] = args.combo_pool_sha256
                resources.append(("pool", str(path.resolve()), options))
        return resources

    def choose(self, seed, demonstration=False, sparring=False):
        rng = random.Random((self.args.seed << 32) ^ seed ^ 0x123)
        chars = self.snapshot_chars if demonstration else self.allowed
        bo3 = getattr(self.args, "full_match_frames", None) and not demonstration
        if bo3 and sparring:
            return {"type": "defense-sparring", "oppCharId": rng.choice(chars)}
        draw = rng.random() if bo3 else None
        if (
            not demonstration
            and self.args.human_opp_prob
            and (draw if bo3 else rng.random()) < self.args.human_opp_prob
        ):
            char, path = rng.choice(self.humans)
            return {
                "type": "neural",
                "pool": "human-bc",
                "oppCharId": char,
                "modelPath": str(path),
                "name": path.stem,
                "temp": self.args.opp_temp,
                "btnTemp": self.args.opp_temp,
            }
        if not bo3 and self.args.sparring_ratio and rng.random() < self.args.sparring_ratio:
            return {"type": "defense-sparring", "oppCharId": rng.choice(chars)}
        own_char = getattr(self.args, "p1_char", None)
        league = list(self.snapshots) or [self.bc_path]
        if own_char is not None or self.youmu_cards:
            learner_char = 5 if self.youmu_cards else own_char
            eligible = [
                (p, self.anchor_chars[p])
                for p in self.args.anchor_models
                if self.anchor_chars[p] in chars
            ]
            if learner_char in chars:
                eligible.extend((p, learner_char) for p in league)
            use_league = (
                draw >= self.args.human_opp_prob + self.args.lua_prob
                if bo3
                else rng.random() >= self.args.lua_prob
            )
            if use_league and eligible:
                path, char = rng.choice(eligible)
                return {
                    "type": "neural",
                    "pool": "anchor" if path in self.anchor_chars else "selfplay",
                    "modelPath": str(path),
                    "oppCharId": char,
                    "name": path.stem,
                    "temp": self.args.opp_temp,
                }
            char = rng.choice(chars)
            if bo3 and char == 5:
                difficulty = rng.choices(self.names, self.weights)[0]
                return {"type": "lua", "oppCharId": char, "scriptId": f"local-youmu-{difficulty}"}
            if char == 5 and not self.youmu_cards:
                return {
                    "type": "lua",
                    "oppCharId": char,
                    "difficulty": rng.choices(self.names, self.weights)[0],
                }
            return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}
        if rng.random() < self.args.lua_prob or 5 not in chars:
            if self.args.all_chars:
                char = rng.choice(chars)
                return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}
            return {"type": "lua", "difficulty": rng.choices(self.names, self.weights)[0]}
        path = rng.choice(league + self.args.anchor_models)
        return {
            "type": "neural",
            "pool": "anchor" if path in self.args.anchor_models else "selfplay",
            "modelPath": str(path),
            "name": path.stem,
            "temp": self.args.opp_temp,
        }

    def add(self, path):
        self.snapshots.append(path)
        if len(self.snapshots) > self.args.max_snapshots:
            oldest = self.snapshots.popleft()
            if oldest.parent.resolve() == path.parent.resolve():
                oldest.unlink()


def episode_config(args, pool, seed, env_dim):
    profile = getattr(args, "reward_profile", "legacy")
    if getattr(pool, "youmu_clean", None):
        return pool.youmu_clean.episode(args, pool, seed)
    if getattr(pool, "normal", None):
        opponent, normal = pool.normal.episode(args, pool, seed)
        return {
            "oppChars": pool.allowed,
            "seed": seed,
            "gamma": args.gamma,
            "maxFrames": args.max_frames,
            "rewardProfile": profile,
            "opponent": opponent,
            **normal,
        }
    draw = random.Random(seed ^ 0x5743).random()
    options = {}
    if args.opp_char_dropout > 0:
        options["maskOppChar"] = random.Random(seed ^ 0x4F4344).random() < args.opp_char_dropout
    if draw < args.snapshot_ratio:
        opponent = pool.choose(seed, demonstration=True)
        options.update(
            snapshotPool=str(args.snapshot_pool.resolve()), snapshotHorizon=args.snapshot_horizon
        )
    elif draw < args.snapshot_ratio + args.combo_ratio:
        opponent = {"type": "always-tech"}
        options.update(
            comboPool=str(args.combo_pool.resolve()),
            comboHorizon=args.combo_horizon,
            limit100Bonus=args.limit100_bonus,
            comboDropPenalty=args.combo_drop_penalty,
        )
        if args.combo_pool_sha256 is not None:
            options["comboPoolSha256"] = args.combo_pool_sha256
    elif draw < args.snapshot_ratio + args.combo_ratio + args.specialist_ratio:
        opponent = {"type": "specialist"}
        options.update(
            specialistPool=str(args.specialist_pool.resolve()),
            specialistHorizon=args.specialist_horizon,
            techCatchBonus=args.tech_catch_bonus,
            punishBonus=args.punish_bonus,
        )
    else:
        if full_match_frames := getattr(args, "full_match_frames", None):
            sparring = (
                draw
                < args.snapshot_ratio
                + args.combo_ratio
                + args.specialist_ratio
                + args.sparring_ratio
            )
            opponent = pool.choose(seed, sparring=sparring)
            if not sparring:
                options.update(fullMatch=True, maxFrames=full_match_frames)
        else:
            opponent = pool.choose(seed)
        if args.all_chars and args.p1_char is None:
            rng = random.Random(seed)
            p1_slot = rng.randrange(4)
            if env_dim not in (102, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM):
                options["p1DeckId"] = p1_slot
            if opponent.get("pool") != "human-bc" and (
                env_dim not in (102, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM)
                or opponent["type"] != "neural"
            ):
                options["p2DeckId"] = rng.randrange(
                    5 if opponent.get("oppCharId") in (6, 18) else 4
                )
        if args.p1_deck is not None:
            options["p1Deck"] = args.p1_deck
    if args.wakeup_mix or args.whiff_punish:
        options.update(wakeupMix=args.wakeup_mix, whiffPunish=args.whiff_punish)
    if profile != "legacy":
        options["rewardProfile"] = profile
        if not any(k in options for k in ("snapshotPool", "comboPool", "specialistPool")):
            options.update(
                fullMatch=True, maxFrames=getattr(args, "full_match_frames", None) or 25000
            )
        return {
            "oppChars": pool.allowed,
            "seed": seed,
            "gamma": args.gamma,
            "maxFrames": args.max_frames,
            "opponent": opponent,
            **options,
        }
    options["pressureReward"] = args.pressure_reward
    if args.self_crush_penalty or args.low_spirit_flight_penalty:
        options.update(
            selfCrushPenalty=args.self_crush_penalty,
            lowSpiritFlightPenalty=args.low_spirit_flight_penalty,
        )
    return {
        "oppChars": pool.allowed,
        "seed": seed,
        "gamma": args.gamma,
        "maxFrames": args.max_frames,
        "winBonus": args.win_bonus,
        "dmgTakenWeight": args.dmg_taken_weight,
        "opponent": opponent,
        **options,
    }


def opponent_cost(config):
    opponent = config["opponent"]
    if opponent["type"] == "neural":
        if opponent.get("pool") == "human-bc":
            # A fresh human match can span multiple rounds. Most of these
            # rivals also forecast branches for their generic macro masks.
            return 16 if opponent.get("oppCharId") == 2 else 20
        return 4 if opponent.get("oppCharId", 5) == 5 else 6
    return 1


def balance_configs(configs, loads):
    """Assign each consecutive stratum one per worker, keeping all draws."""
    count = len(loads)
    if len(configs) % count:
        raise ValueError("Expected complete opponent strata")
    loads = list(loads)
    batches = [[] for _ in loads]
    for start in range(0, len(configs), count):
        stripe = sorted(configs[start : start + count], key=opponent_cost, reverse=True)
        rotation = (start // count) % count
        order = sorted(range(count), key=lambda w: (loads[w], (w - rotation) % count))
        for worker, config in zip(order, stripe):
            batches[worker].append(config)
            loads[worker] += opponent_cost(config)
    return batches, loads


# EpisodeQueues 先按种子生成开局，再按对手估计开销分给各 worker。更新时用尚未消费的种子按当前对手池重建配置。
class EpisodeQueues:
    def __init__(
        self, make_config, worker_count, envs_per_worker, reset_counts, next_seed, prefetch=32
    ):
        self.make_config = make_config
        self.k = envs_per_worker
        self.reset_counts = reset_counts
        self.next_seed = next_seed
        self.prefetch = prefetch
        self.queues = [deque() for _ in range(worker_count)]
        self.active_cost = np.zeros((worker_count, self.k), dtype=np.int64)
        self.curriculum_starts = {}
        self.round3a_start_details = {}
        self.lua_character_starts = {}

    def sample(self, size):
        seeds = range(self.next_seed, self.next_seed + size)
        self.next_seed += size
        return [self.make_config(seed) for seed in seeds]

    def initial(self, seeds=None):
        draws = (
            self.sample(self.active_cost.size)
            if seeds is None
            else [self.make_config(seed) for seed in seeds]
        )
        # All initial environments will run. Distribute the heaviest draws
        # globally, then recover each worker's original seed order.
        configs, _ = balance_configs(
            sorted(draws, key=opponent_cost, reverse=True), self.active_cost.sum(axis=1)
        )
        for w, batch in enumerate(configs):
            batch.sort(key=lambda config: config["seed"])
            self.consume(w, batch, range(self.k), initial=True)
        return [config for batch in configs for config in batch]

    def start_update(self):
        # Reuse undelivered seeds with the current league and snapshot pool.
        seeds = sorted(config["seed"] for queue in self.queues for config in queue)
        count = len(self.queues)
        size = max(count * self.prefetch, math.ceil(len(seeds) / count) * count)
        configs = [self.make_config(seed) for seed in seeds] + self.sample(size - len(seeds))
        batches, self.assigned_cost = balance_configs(configs, self.active_cost.sum(axis=1))
        self.queues = [deque(batch) for batch in batches]

    def pending(self, worker):
        if not self.queues[worker]:
            batches, self.assigned_cost = balance_configs(
                self.sample(len(self.queues) * self.prefetch), self.assigned_cost
            )
            for queue, batch in zip(self.queues, batches):
                queue.extend(batch)
        return list(self.queues[worker])[: self.prefetch]

    def consume(self, worker, configs, local_indices, initial=False):
        for config, index in zip(configs, local_indices):
            if not initial:
                if self.queues[worker].popleft() is not config:
                    raise RuntimeError("Unexpected reset queue order")
            self.active_cost[worker, index] = opponent_cost(config)
            self.reset_counts[worker * self.k + index] += 1
            if category := config.get("curriculumCategory"):
                self.curriculum_starts[category] = self.curriculum_starts.get(category, 0) + 1
                if config.get("round3a"):
                    opponent = config["opponent"]
                    detail = (
                        config.get("scenarioTag")
                        or opponent.get("name")
                        or opponent.get("scriptId")
                        or str(opponent["oppCharId"])
                    )
                    key = f"{category}/{detail}"
                    self.round3a_start_details[key] = self.round3a_start_details.get(key, 0) + 1
                if category == "lua" and config.get("modernDecks"):
                    char = config["opponent"]["oppCharId"]
                    self.lua_character_starts[char] = self.lua_character_starts.get(char, 0) + 1

    def restart(self, index):
        worker, local = divmod(index, self.k)
        configs = self.pending(worker)
        self.consume(worker, configs, [local])
        return configs[0]


def json_atomic(path, payload, compact=False, encoded=None):
    partial = path.with_suffix(path.suffix + ".partial")
    if encoded is None:
        with partial.open("w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                allow_nan=False,
                separators=(",", ":") if compact else None,
                indent=None if compact else 2,
            )
    else:
        partial.write_bytes(encoded)
    partial.replace(path)


class TrainingMetrics:
    disk_field_width = 24

    def __init__(self, path):
        self.path = path
        self.journal = path.with_suffix(".jsonl")
        self.report = None
        self.dirty = False
        self.disk_field_offset = None

    def initialize(self, report, resuming, continuing=False):
        self.report = report
        if continuing:
            return
        # The resume checkpoint owns the history. Discard rows from any abandoned continuation.
        self.journal.unlink(missing_ok=True)
        if resuming:
            self.sync()
        else:
            self.path.unlink(missing_ok=True)

    def append(self, stats, selected_update, elapsed):
        pipeline = stats.get("pipeline")
        if pipeline is not None:
            pipeline["resources"]["diskWrittenKb"] = None
        row = json.dumps(stats, allow_nan=False, separators=(",", ":"))
        journal_row = row
        self.disk_field_offset = None
        if pipeline is not None:
            prefix, _, suffix = row.rpartition('"diskWrittenKb":null')
            prefix += '"diskWrittenKb":'
            size = len((prefix + suffix + "\n").encode("utf-8")) + self.disk_field_width
            value = str(size / 1024)
            pipeline["resources"]["diskWrittenKb"] = size / 1024
            journal_row = prefix + value.ljust(self.disk_field_width) + suffix
            row = prefix + value + suffix
        with self.journal.open("ab") as stream:
            if pipeline is not None:
                self.disk_field_offset = stream.tell() + len(prefix.encode("utf-8"))
            stream.write((journal_row + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        self.report["updates"].append(stats)
        self.report["selectedUpdate"] = selected_update
        self.report["elapsedSeconds"] = elapsed
        self.dirty = True
        return row

    def sync(self, before_write=None):
        if self.disk_field_offset is None:
            if before_write:
                before_write()
            json_atomic(self.path, self.report)
        else:
            resource_metrics = self.report["updates"][-1]["pipeline"]["resources"]
            # Reserve a fixed-width number in the journal so a later snapshot
            # can update its byte count without appending a duplicate record.
            written = resource_metrics["diskWrittenKb"]
            resource_metrics["diskWrittenKb"] = None
            try:
                encoded = (
                    json.dumps(self.report, allow_nan=False, indent=2)
                    .replace("\n", os.linesep)
                    .encode("utf-8")
                )
            finally:
                resource_metrics["diskWrittenKb"] = written
            prefix, _, suffix = encoded.rpartition(b'"diskWrittenKb": null')
            prefix += b'"diskWrittenKb": '
            base = round(written * 1024) + self.disk_field_width + len(prefix) + len(suffix)
            # A change in the value's decimal length can prevent an unpadded
            # fixed point. JSON whitespace fills any extra bytes in that case.
            candidates = (
                (str((base + width) / 1024).encode("ascii"), width)
                for width in range(1, self.disk_field_width + 1)
            )
            value, width = min(
                ((value, width) for value, width in candidates if len(value) <= width),
                key=lambda candidate: candidate[1] - len(candidate[0]),
            )
            resource_metrics["diskWrittenKb"] = float(value)
            if before_write:
                try:
                    before_write()
                except BaseException:
                    resource_metrics["diskWrittenKb"] = written
                    raise
            with self.journal.open("r+b") as stream:
                stream.seek(self.disk_field_offset)
                stream.write(value.ljust(self.disk_field_width))
                stream.flush()
                os.fsync(stream.fileno())
            json_atomic(self.path, self.report, False, prefix + value.ljust(width) + suffix)
        self.dirty = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.dirty:
            self.sync()


def export_policy(checkpoint, state, path):
    metadata = {
        **macro_json_metadata(checkpoint, path.stem),
        "holdCadence": 4,
        "actionableDecisions": True,
        "skipForcedObservation": True,
    }
    json_atomic(
        path,
        {
            **metadata,
            "weights": {key: value.cpu().numpy().tolist() for key, value in state.items()},
        },
        True,
    )


def write_checkpoint(out, name, meta, actor, critic):
    path = out / f"{name}.pt"
    partial = path.with_suffix(".pt.partial")
    torch.save({**meta, "model_state": actor, "critic_state": critic}, partial)
    partial.replace(path)
    export_policy(meta, actor, out / f"{name}.json")


def recurrent_pass(critic, ref, obs, prev_done, critic_h, ref_h, chunk_len):
    values, frozen_outputs, initial = [], [], []
    for start in range(0, len(prev_done), chunk_len):
        sl = slice(start, start + chunk_len)
        sequence = tuple(x[sl].transpose(0, 1) for x in obs)
        resets = prev_done[sl].transpose(0, 1)
        initial.append(critic_h[0].clone())
        value, critic_h = critic(sequence, critic_h, resets)
        frozen, ref_h = ref.encode_observations(sequence, ref_h, resets)
        values.append(value.transpose(0, 1))
        frozen_outputs.append(frozen.transpose(0, 1))
    return torch.cat(values), torch.cat(frozen_outputs), torch.stack(initial), critic_h, ref_h


class RolloutSequences:
    """Pack independent episode fragments into a single GRU call per model."""

    def __init__(self, prev_done, last_done, device):
        horizon, n = prev_done.shape
        self.horizon = horizon
        starts = np.vstack((np.ones(n, bool), prev_done[1:], last_done))
        env, first = starts.T.nonzero()
        stop = np.r_[np.where(env[1:] == env[:-1], first[1:], horizon + 1), horizon + 1]
        lengths = stop - first
        order = np.argsort(-lengths, kind="stable")
        lengths, first, env = lengths[order], first[order], env[order]
        step = np.arange(lengths[0])[:, None]
        valid = step < lengths
        indices = ((step + first) * n + env)[valid]
        self.index = torch.from_numpy(indices).to(device)
        self.inverse = torch.from_numpy(np.argsort(indices)).to(device)
        self.sizes = torch.from_numpy(valid.sum(axis=1))
        self.env = torch.from_numpy(env).to(device)
        self.restart = torch.from_numpy((first != 0) | prev_done[0, env]).to(device)
        self.last_done = torch.from_numpy(last_done).to(device)
        self.n = n

    def observations(self, obs, bootstrap):
        obs = [torch.cat((frames, final.unsqueeze(0))) for frames, final in zip(obs, bootstrap)]
        return tuple(frames.flatten(0, 1).index_select(0, self.index) for frames in obs)

    def encode(self, model, inputs, hidden):
        initial = hidden.index_select(1, self.env).masked_fill(self.restart.view(1, -1, 1), 0)
        packed = nn.utils.rnn.PackedSequence(model.encode_inputs(*inputs), self.sizes)
        output, _ = model.gru(packed, initial)
        raw = output.data.index_select(0, self.inverse).reshape(self.horizon + 1, self.n, -1)
        active = model.out_ln(raw)
        carry = raw[-2:-1].masked_fill(self.last_done.view(1, -1, 1), 0)
        return active, raw, carry


# JS 只负责在线选动作。收回轨迹后用同一批观测重跑 actor、critic 和冻结 BC，得到训练所需的对数概率、价值与块首隐状态。
@torch.inference_mode()
def post_js_rollout(
    args,
    actor,
    critic,
    ref,
    obs,
    bootstrap,
    prev_done,
    last_done,
    actor_h,
    critic_h,
    ref_h,
    masks,
    delay_masks,
    actions,
    shifts,
    entropy=None,
):
    sequences = RolloutSequences(prev_done, last_done, actor_h.device)
    frames = sequences.observations(obs, bootstrap)
    active, actor_raw, _ = sequences.encode(actor, frames, actor_h)
    v, critic_raw, critic_carry = sequences.encode(critic, frames, critic_h)
    frozen, _, ref_h = sequences.encode(ref, frames, ref_h)

    def chunk_initial(raw, initial):
        hidden = torch.cat((initial, raw[args.chunk_len - 1 : -2 : args.chunk_len]))
        restart = torch.from_numpy(prev_done[:: args.chunk_len]).to(initial.device)
        return hidden.masked_fill(restart.unsqueeze(-1), 0)

    macro, delay = actions.unbind(-1)
    macro_log = masked_log_probs(actor.macro_head(active[:-1]), masks)
    if entropy is not None:
        entropy.copy_(masked_entropy_norm(macro_log, masks))
    delay_log, multi = conditioned(actor, active[:-1], macro, delay_masks, shifts)
    old_lp = gather(macro_log, macro) + multi * gather(delay_log, delay)
    frozen = frozen[:-1]
    ref_macro = masked_log_probs(ref.macro_head(frozen), masks)
    ref_delay, _ = conditioned(ref, frozen, macro, delay_masks, shifts)
    ref_all_delays = None
    if args.bc_aux_coef:
        time_id, env, macro_id = (delay_masks.bitwise_and(delay_masks - 1) != 0).nonzero(
            as_tuple=True
        )
        legal = ((delay_masks[time_id, env, macro_id, None] >> shifts) & 1).bool()
        ref_all_delays = frozen.new_zeros((*delay_masks.shape, len(shifts)))
        ref_all_delays[time_id, env, macro_id] = masked_log_probs(
            delay_logits(ref, frozen[time_id, env], macro_id), legal
        )
    values = critic.value_head(v).squeeze(-1)
    return (
        old_lp,
        values[:-1],
        values[-1],
        (ref_macro, ref_delay, ref_all_delays),
        chunk_initial(actor_raw, actor_h),
        chunk_initial(critic_raw, critic_h),
        critic_carry,
        ref_h,
    )


def explained_variance(returns, values):
    # Population variances also handle a rollout with a single transition.
    samples = torch.stack((returns.flatten(), (returns - values).flatten()))
    return_var, residual_var = samples.var(dim=1, unbiased=False).tolist()
    return None if return_var < 1e-12 else 1 - residual_var / return_var


# approxKl 监控采样时旧策略到当前策略的漂移：令 x = log π当前(a) − log π旧(a)，对 exp(x) − 1 − x 取样本均值。
def approximate_kl(log_ratio):
    return (log_ratio.expm1() - log_ratio).clamp_min(0).mean()


def group_advantages(returns, clip):
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2 or returns.var() < 1e-12:
        return np.zeros_like(returns), True
    return np.clip((returns - returns.mean()) / (returns.std() + 1e-6), -clip, clip), False


# GRPO 使用同一快照各轨迹的组内标准化回报作为优势。一条轨迹内共享该优势，裁剪策略损失只计真实步，此分支只更新 actor。
def grouped_policy_loss(args, actor, ref, trajectories, device, shifts, kl_coef):
    # Each trajectory is a fresh recurrent sequence. Only real transitions enter the loss.
    def pad(sequences, padding_value=0):
        return nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=padding_value
        ).to(device)

    frames = tuple(pad(fields) for fields in zip(*(row.frames for row in trajectories)))
    masks = pad([row.masks for row in trajectories])
    delays = pad([row.delays for row in trajectories])
    macro, delay = pad([row.actions for row in trajectories]).unbind(-1)
    old_lp = pad([row.old_lp for row in trajectories])
    valid = torch.arange(old_lp.shape[1], device=device) < torch.tensor(
        [len(row.old_lp) for row in trajectories], device=device
    ).unsqueeze(1)
    advantage = torch.tensor(
        [row.advantage for row in trajectories], device=device, dtype=old_lp.dtype
    )[:, None]
    masks[..., 0] |= ~valid
    delays[..., 0] |= (~valid).to(delays.dtype)
    hidden = old_lp.new_zeros(1, len(trajectories), actor.gru.hidden_size)
    active, _ = actor.encode_observations(frames, hidden)
    with torch.no_grad():
        frozen, _ = ref.encode_observations(frames, hidden)
        ref_macro = masked_log_probs(ref.macro_head(frozen), masks)
    macro_log = masked_log_probs(actor.macro_head(active), masks)
    delay_log, multi = conditioned(actor, active, macro, delays, shifts)
    ratio = (gather(macro_log, macro) + multi * gather(delay_log, delay) - old_lp).exp()
    policy = -torch.minimum(
        ratio * advantage, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * advantage
    )[valid].mean()
    kl = policy.new_zeros(())
    if kl_coef:
        # 组内 KL(actor‖BC) 对所有多选延迟宏求条件 KL，并用 actor 的宏概率加权；填充步不参与平均。
        policy_kl = (macro_log.exp() * (macro_log - ref_macro)).sum(-1)[valid].mean()
        batch, step, action = (delays.bitwise_and(delays - 1) != 0).nonzero(as_tuple=True)
        legal = ((delays[batch, step, action, None] >> shifts) & 1).bool()
        log_p = masked_log_probs(delay_logits(actor, active[batch, step], action), legal)
        with torch.no_grad():
            log_q = masked_log_probs(delay_logits(ref, frozen[batch, step], action), legal)
        delay_kl = (log_p.exp() * (log_p - log_q)).sum(-1)
        kl = policy_kl + (macro_log[batch, step, action].exp() * delay_kl).sum() / valid.sum()
    forward = policy.new_zeros(())
    if args.bc_aux_coef:
        forward = bc_forward_kl(
            actor, ref, active, frozen, macro_log, ref_macro, delays, shifts, valid=valid
        )
    return args.grpo_coef * (policy + kl_coef * kl + args.bc_aux_coef * forward)


# 示范辅助项。每次从训练窗口有放回抽样，复用 BC 的宏与延迟监督损失；准确率只统计有效位置的宏标签。
class DemoBatches:
    def __init__(self, args, meta):
        self.options = SimpleNamespace(
            seq_len=args.chunk_len,
            stride=args.chunk_len,
            batch_size=args.demo_batch_size,
            pin_memory=False,
            val_groups=0,
            seed=args.seed,
            class_weight_pow=0.0,
            wait_weight=1.0,
        )
        self.options.verified_demo_routes_sha256 = getattr(
            args, "verified_demo_routes_sha256", None
        )
        self.data = Dataset(self.options, meta, data_path=args.demo_data, demo=True)

    def loss(self, actor, shifts):
        windows = self.data.train_windows
        ids = torch.randint(
            len(windows), (self.options.batch_size,), generator=training_rng(torch.device("cpu"))
        )
        selected = windows[ids.numpy()]
        options = SimpleNamespace(**vars(self.options))
        options.seq_len = int(selected[:, 1].max())
        batch = next(self.data.batches(selected, options, shifts.device))
        sums, (logits, _, macro, _, valid, _, _) = get_losses(actor, batch, shifts, demo=True)
        correct = ((logits.argmax(-1) == macro) & valid).sum()
        return combined_loss(sums, 1.0), correct, valid.sum()


# PPO 优化。打乱循环序列块，保留块首隐状态与局间重置标志；普通 rollout 训练 actor 和 critic，另做可选的 GRPO 更新。
def optimize(
    args,
    actor,
    critic,
    ref,
    optimizer,
    params,
    obs,
    macro_masks,
    delay_masks,
    actions,
    old_lp,
    advantage,
    target,
    prev_done,
    actor_initial,
    critic_initial,
    ref_output,
    shifts,
    kl_coef,
    ref_log_probs=None,
    grouped=(),
    demo=None,
    normal_aux=None,
):
    def chunks(x):
        return as_chunks(x, args.chunk_len)

    obs = tuple(chunks(x) for x in obs)
    macro_masks, delay_masks, actions, old_lp, advantage, target, prev_done = map(
        chunks, (macro_masks, delay_masks, actions, old_lp, advantage, target, prev_done)
    )
    if ref_log_probs is None:
        ref_output = chunks(ref_output)
    else:
        cached_macro, cached_delay, cached_all = (
            chunks(x) if x is not None else None for x in ref_log_probs
        )
    actor_initial, critic_initial = actor_initial.flatten(0, 1), critic_initial.flatten(0, 1)
    totals = advantage.new_zeros(7)
    demo_totals = advantage.new_zeros(3) if demo else None
    grad_total, grad_max = advantage.new_zeros(()), advantage.new_zeros(())
    minibatches = 0
    generator = training_rng(advantage.device)
    for _ in range(args.ppo_epochs):
        for ids in torch.randperm(
            len(advantage), device=advantage.device, generator=generator
        ).split(args.minibatch_chunks):
            sequence = tuple(x[ids] for x in obs)
            resets = prev_done[ids]
            active, _ = actor.encode_observations(sequence, actor_initial[ids].unsqueeze(0), resets)
            v, _ = critic(sequence, critic_initial[ids].unsqueeze(0), resets)
            macro, delay = actions[ids].unbind(-1)
            masks, durations = macro_masks[ids], delay_masks[ids]
            macro_log = masked_log_probs(actor.macro_head(active), masks)
            delay_log, multi = conditioned(actor, active, macro, durations, shifts)
            with torch.no_grad():
                frozen = ref_delays = None
                if ref_log_probs is None:
                    frozen = ref_output[ids]
                    ref_macro = masked_log_probs(ref.macro_head(frozen), masks)
                    ref_delay, _ = conditioned(ref, frozen, macro, durations, shifts)
                else:
                    ref_macro, ref_delay = cached_macro[ids], cached_delay[ids]
                    if cached_all is not None:
                        ref_delays = cached_all[ids]
            lp = gather(macro_log, macro) + multi * gather(delay_log, delay)
            log_ratio = lp - old_lp[ids]
            ratio = log_ratio.exp()
            adv = advantage[ids]
            policy_loss = -torch.minimum(
                ratio * adv, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * adv
            ).mean()
            value_loss = (v - target[ids]).square().mean()
            macro_p, delay_p = macro_log.exp(), delay_log.exp()
            entropy = (
                -(macro_p * macro_log).sum(-1) - multi * (delay_p * delay_log).sum(-1)
            ).mean()
            # KL(actor‖BC) 用 actor 概率加权；宏项遍历所有合法宏，此处延迟项仅取采样宏的条件分布。
            kl = (
                (macro_p * (macro_log - ref_macro)).sum(-1)
                + multi * (delay_p * (delay_log - ref_delay)).sum(-1)
            ).mean()
            # 总损失包含裁剪策略项、价值均方差、熵奖励与 KL(actor‖BC)；可选项还有 KL(BC‖actor)、示范损失及人类窗口损失。
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy + kl_coef * kl
            aux = kl.new_zeros(())
            if args.bc_aux_coef:
                aux = bc_forward_kl(
                    actor, ref, active, frozen, macro_log, ref_macro, durations, shifts, ref_delays
                )
                loss = loss + args.bc_aux_coef * aux
            if demo is not None:
                demo_loss, correct, count = demo.loss(actor, shifts)
                loss = loss + args.demo_coef * demo_loss
                demo_totals += torch.stack((demo_loss.detach(), correct, count))
            if normal_aux is not None:
                human_loss = normal_aux.loss(actor, shifts, training_rng(torch.device("cpu")))
                loss = loss + args.normal_aux_coef * human_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                params, args.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            idle(getattr(args, "minibatch_sleep_ms", 0.0) / 1000, advantage.device)
            clipped = ((ratio.detach() - 1).abs() > args.clip_eps).float().mean()
            approx_kl = approximate_kl(log_ratio.detach())
            totals += torch.stack(
                (policy_loss, value_loss, entropy, kl, clipped, aux, approx_kl)
            ).detach() * len(ids)
            grad_total += grad_norm
            grad_max = torch.maximum(grad_max, grad_norm)
            minibatches += 1
        if grouped and args.grpo_coef:
            # The grouped optimizer passes never evaluate the critic or step its Adam state.
            order = torch.randperm(
                len(grouped), device=advantage.device, generator=generator
            ).tolist()
            for start in range(0, len(order), args.minibatch_chunks):
                batch = [grouped[i] for i in order[start : start + args.minibatch_chunks]]
                optimizer.zero_grad(set_to_none=True)
                grouped_policy_loss(
                    args, actor, ref, batch, advantage.device, shifts, kl_coef
                ).backward()
                nn.utils.clip_grad_norm_(
                    actor.parameters(), args.max_grad_norm, error_if_nonfinite=True
                )
                optimizer.step()
                idle(getattr(args, "minibatch_sleep_ms", 0.0) / 1000, advantage.device)
    means = totals / (len(advantage) * args.ppo_epochs)
    result = torch.cat((means, torch.stack((grad_total / minibatches, grad_max)))).tolist()
    if demo is not None:
        loss_sum, correct, count = demo_totals.tolist()
        result.extend((loss_sum / minibatches, correct / max(1, count)))
    return result


def average(episodes, field):
    return float(sum(x[field] for x in episodes)) / len(episodes) if episodes else None


def win_rate(episodes):
    if any("matchCompleted" in x for x in episodes):
        episodes = [x for x in episodes if x.get("matchCompleted", True)]
    return sum(x["winner"] == "neural_p1" for x in episodes) / len(episodes) if episodes else None


# 带 bootstrapObservation 的时间截断先把 γ^dt V(后继) 加入目标；done 仍截断优势递推，避免跨越下次开局。
def bootstrap_time_limits(
    completed, rewards, dt, critic, meta, obs, resets, critic_initial, chunk, gamma
):
    """Add discounted successor values to time-limit TD targets, keeping episode traces separate."""
    boundaries = []
    for item in completed:
        successor = item.pop("bootstrapObservation", None)
        if successor is not None:
            t, env = item.pop("_rolloutLocation")
            boundaries.append((t, env, successor))
    if not boundaries:
        return rewards
    device = obs[0].device
    batch = MacroFrameBatch(meta, len(boundaries))
    fields = ["self", "env", "selfAct", "oppAct"]
    if batch.hands:
        fields.extend(("selfCards", "oppCards"))
    batch.load([np.asarray([record[field] for _, _, record in boundaries]) for field in fields])
    hidden = []
    for t, env, _ in boundaries:
        start = (t // chunk) * chunk
        initial = critic_initial[t // chunk, env].view(1, 1, -1)
        frames = tuple(x[start : t + 1, env].unsqueeze(0) for x in obs)
        _, carry = critic(frames, initial, resets[start : t + 1, env].unsqueeze(0))
        hidden.append(carry)
    terminal = tuple(x.to(device).unsqueeze(1) for x in batch.tensors)
    values, _ = critic(terminal, torch.cat(hidden, dim=1))
    td_rewards = rewards.copy()
    for (t, env, _), estimate in zip(boundaries, values[:, 0].tolist()):
        td_rewards[t, env] += gamma ** int(dt[t, env]) * estimate
    return td_rewards


def rollout_inference_target(args, worker_count):
    return min(worker_count, args.infer_min_workers or max(1, min(4, worker_count // 2)))


@contextmanager
def rollout_timer(enabled):
    # Default Windows event waits can round a sub-tick timeout up to ~16 ms.
    # Windows 10 2004 and newer scope this timer request to the calling process.
    if not enabled or sys.platform != "win32" or sys.getwindowsversion().build < 19041:
        yield
        return
    from ctypes import windll

    timer = windll.winmm
    requested = timer.timeBeginPeriod(1) == 0
    try:
        yield
    finally:
        if requested:
            timer.timeEndPeriod(1)


def collect_rollout(
    args,
    actor,
    workers,
    readers,
    staging,
    obs,
    masks,
    delay_masks,
    actions,
    old_lp,
    actor_h,
    initial,
    rewards,
    dt,
    done,
    prev_done,
    last_done,
    shifts,
    restart,
    timings,
):
    device = actor_h.device
    k, horizon = args.envs_per_worker, args.rollout_steps
    count = len(workers.workers)
    target = rollout_inference_target(args, count)
    coalesce = args.infer_coalesce_ms / 1000 if args.pipeline and target > 1 else 0
    env_ids = np.arange(count * k).reshape(count, k)
    depth = [0] * count
    ready = list(range(count))
    pending = {}
    completed = []
    total_js = 0.0
    infer_calls = 0
    dispatch_sleep = args.rollout_sleep_ms / 1000

    def reset_one(indices, configurations):
        mark = time.perf_counter()
        configs = iter(configurations)
        workers.reset(indices, lambda: next(configs))
        return time.perf_counter() - mark

    def consume(future):
        nonlocal total_js
        w, resetting = pending.pop(future)
        if resetting:
            timings["resetWorker"] += future.result()
        else:
            mark = time.perf_counter()
            episodes, js_ms = future.result()
            t, es = depth[w], slice(w * k, (w + 1) * k)
            rewards[t, es], dt[t, es], done[t, es] = (
                workers.rewards[es],
                workers.dt[es],
                workers.dones[es],
            )
            total_js += js_ms
            last_done[es] = done[t, es]
            depth[w] += 1
            timings["scatter"] += time.perf_counter() - mark
            if episodes:
                for i, item in episodes:
                    if item.get("bootstrapObservation") is not None:
                        item["_rolloutLocation"] = (t, i)
                completed.extend((t, i, item) for i, item in episodes)
                mark = time.perf_counter()
                indices = [i for i, _ in episodes]
                configurations = [restart(i) for i in indices]
                pending[readers.submit(reset_one, indices, configurations)] = (w, True)
                timings["reset"] += time.perf_counter() - mark
                return
        if depth[w] < horizon:
            ready.append(w)

    while ready or pending:
        if ready and (args.pipeline or not pending):
            group, ready = sorted(ready), []
            mark = time.perf_counter()
            size = len(group) * k
            for i, w in enumerate(group):
                es, packed = slice(w * k, (w + 1) * k), slice(i * k, (i + 1) * k)
                staging.batch.load(workers.frame_observations, es, packed)
                staging.macro_array[packed] = workers.observations[4][es]
                staging.delay_array[packed] = workers.observations[5][es]
                staging.index_array[packed, 0] = depth[w]
                staging.index_array[packed, 1] = env_ids[w]
                staging.terminal_array[packed] = last_done[es]
                prev_done[depth[w], es] = last_done[es]
                if workers.behavior:
                    workers.rollout_opponents[depth[w], es] = workers.opponents[es]
            timings["pack"] += time.perf_counter() - mark
            mark = time.perf_counter()
            with training_guard() if device.type == "cuda" else nullcontext():
                *frames, macro_mask, delay_mask, indices, terminals = staging.to_device(size)
                index = indices.unbind(dim=1)
                env_indices = index[1]
                hidden = actor_h.index_select(1, env_indices)
                # Reset immediately before the next observation, including across updates.
                hidden.masked_fill_(terminals.view(1, -1, 1), 0)
                for i, w in enumerate(group):
                    t = depth[w]
                    if t % args.chunk_len == 0:
                        initial[t // args.chunk_len, w * k : (w + 1) * k].copy_(
                            hidden[0, i * k : (i + 1) * k]
                        )
                selected, log_prob, h = sample_rollout_actions(
                    actor, frames, hidden, macro_mask, delay_mask, shifts
                )
                actor_h.index_copy_(1, env_indices, h)
                for destination, source in zip(obs, frames):
                    destination[index] = source
                masks[index] = macro_mask
                delay_masks[index] = delay_mask
                actions[index] = selected
                old_lp[index] = log_prob
                if workers.behavior:
                    workers.rollout_entropy[index] = TRAINING_RUNTIME.get().entropy
                staging.commands[:size].copy_(selected.to(torch.uint8), non_blocking=staging.pinned)
                if staging.pinned:
                    torch.cuda.current_stream(device).synchronize()
            infer_calls += 1
            workers.batch_sizes.append(size)
            timings["inference"] += time.perf_counter() - mark
            if dispatch_sleep:
                mark = time.perf_counter()
                time.sleep(dispatch_sleep)
                timings["throttle"] += time.perf_counter() - mark
            mark = time.perf_counter()
            if workers.thread_pool:
                futures = workers.thread_pool.send_steps(
                    group, staging.command_array[:size], k, workers.receive_thread_step
                )
                pending.update((future, (w, False)) for future, w in zip(futures, group))
            else:
                for i, w in enumerate(group):
                    ws = slice(w, w + 1)
                    workers.send_step(ws, staging.command_array[i * k : (i + 1) * k])
                    pending[readers.submit(workers.recv_step, ws)] = (w, False)
            timings["send"] += time.perf_counter() - mark

        deadline = time.perf_counter() + coalesce if ready and coalesce else None
        while pending:
            # Drain completed steps and resets even when coalescing is disabled.
            finished = [future for future in pending if future.done()]
            if not finished:
                mark = time.perf_counter()
                timeout = None
                if ready and args.pipeline:
                    if (
                        not coalesce
                        or len(ready) >= target
                        or not any(not resetting for _, resetting in pending.values())
                    ):
                        break
                    timeout = deadline - mark
                    if timeout <= 0:
                        break
                finished, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                timings["receive"] += time.perf_counter() - mark
                if not finished:
                    break
            for future in sorted(finished, key=lambda f: pending[f][0]):
                consume(future)
            if ready and coalesce and deadline is None:
                deadline = time.perf_counter() + coalesce
    return (
        [item for _, _, item in sorted(completed, key=lambda row: row[:2])],
        total_js,
        infer_calls,
    )


def collect_js_rollout(args, workers, readers, queues, records, hidden, timings):
    k, horizon = args.envs_per_worker, args.rollout_steps
    depths = np.zeros((len(workers.workers), k), dtype=np.intp)
    pending, completed = {}, []
    total = 0.0
    refills = 0

    def dispatch(worker, first):
        mark = time.perf_counter()
        configs = queues.pending(worker)
        timings["reset"] += time.perf_counter() - mark
        mark = time.perf_counter()
        workers.request_rollout(worker, (horizon - depths[worker]).tolist(), configs)
        future = readers.submit(workers.receive_rollout, worker, hidden.shape[1])
        pending[future] = (worker, configs, first)
        timings["send"] += time.perf_counter() - mark

    if args.rollout_sleep_ms:
        mark = time.perf_counter()
        time.sleep(args.rollout_sleep_ms / 1000)
        timings["throttle"] += time.perf_counter() - mark
    for worker in range(len(workers.workers)):
        dispatch(worker, True)

    while pending:
        mark = time.perf_counter()
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        timings["receive"] += time.perf_counter() - mark
        for future in sorted(finished, key=lambda f: pending[f][0]):
            mark = time.perf_counter()
            w, configs, first = pending.pop(future)
            meta, start, data, elapsed = future.result()
            total += elapsed
            timings["resetWorker"] += meta["resetMs"] / 1000
            if first:
                hidden[w * k : (w + 1) * k] = start
            queues.consume(w, configs, meta["resetEnvs"])
            for item in meta["episodes"]:
                local = item.pop("envIndex")
                t, env = int(depths[w, local]) + item.pop("step"), w * k + local
                if item.get("bootstrapObservation") is not None:
                    item["_rolloutLocation"] = (t, env)
                completed.append((t, env, item))
            offset = 0
            for local, count in enumerate(meta["counts"]):
                depth = depths[w, local]
                records[w * k + local, depth : depth + count] = data[offset : offset + count]
                offset += count
                depths[w, local] += count
            timings["scatter"] += time.perf_counter() - mark
            if meta["exhausted"]:
                if len(meta["resetEnvs"]) != len(configs):
                    raise RuntimeError(
                        "Local rollout reported exhaustion before consuming its queue"
                    )
                refills += 1
                dispatch(w, False)
            elif not np.all(depths[w] == horizon):
                raise RuntimeError("Incomplete local rollout without reset-queue exhaustion")
    return [item for _, _, item in sorted(completed, key=lambda row: row[:2])], total, refills


def verify_clean_episode(episode):
    ledger = episode.get("rewardLedger", {})
    if episode.get("rewardProfile") != "clean_v2" or len(ledger) != 10:
        raise RuntimeError("Incorrect Round 2 episode reward ledger")
    signed = sum(record["signed"] for actors in ledger.values() for record in actors)
    if not math.isclose(episode["reward"], signed, abs_tol=1e-7, rel_tol=1e-9):
        raise RuntimeError("Episode return contains reward outside the clean_v2 ledger")


class GroupedRollouts:
    def __init__(self, args, meta, workers):
        self.args, self.meta, self.workers = args, meta, workers
        pool = json.loads(args.grpo_pool.read_bytes())
        if pool.get("format") != "grpo-snapshots/v1":
            raise ValueError("Expected a tagged GRPO pool")
        self.char = 5 if args.p1_char is None else args.p1_char
        self.rows = [
            (i, row)
            for i, row in enumerate(pool["snapshots"])
            if row["targetChar"] == self.char
            and (args.opp_chars is None or row["opponent"] in args.opp_chars)
        ]
        self.modern_decks = (
            load_modern_anchors(args, pool["snapshots"])
            if getattr(args, "youmu_clean_curriculum", False)
            else None
        )
        if self.modern_decks is not None:
            self.rows = [(i, row) for i, row in self.rows if i in self.modern_decks]
        if not self.rows:
            raise ValueError("No GRPO snapshots for the learner and configured opponents")
        self.size = args.grpo_group_size
        self.batch = MacroFrameBatch(meta, self.size)

    def configs(self, index, group, seeds):
        args = self.args
        profile = getattr(args, "reward_profile", "legacy")
        shaping = (
            {"rewardProfile": profile}
            if profile != "legacy"
            else {
                "dmgTakenWeight": args.dmg_taken_weight,
                "winBonus": args.win_bonus,
                "pressureReward": args.pressure_reward,
                "selfCrushPenalty": args.self_crush_penalty,
                "lowSpiritFlightPenalty": args.low_spirit_flight_penalty,
                "limit100Bonus": args.limit100_bonus,
                "comboDropPenalty": args.combo_drop_penalty,
                "punishBonus": args.punish_bonus,
            }
        )
        return iter(
            {
                "grpoPool": str(args.grpo_pool.resolve()),
                "grpoIndex": index,
                "grpoChar": self.char,
                **(
                    {"grpoPoolSha256": args.grpo_pool_sha256}
                    if args.grpo_pool_sha256 is not None
                    else {}
                ),
                "wakeupMix": args.wakeup_mix,
                "whiffPunish": args.whiff_punish,
                "grpoGroup": group,
                "grpoHorizon": args.grpo_horizon,
                **(
                    {"modernSnapshotDecks": self.modern_decks[index]}
                    if getattr(self, "modern_decks", None)
                    else {}
                ),
                "seed": seed,
                "gamma": args.gamma,
                "maxFrames": args.max_frames,
                "modernDecks": getattr(args, "youmu_clean_curriculum", False),
                **shaping,
            }
            for seed in seeds
        )

    def js(self, actor, shifts):
        worker = self.workers
        worker.request_rollout(0, [self.args.grpo_horizon] * self.size, [], grouped=True)
        meta, hidden, records, _ = worker.receive_rollout(0, actor.gru.hidden_size)
        if np.any(hidden) or meta["exhausted"] or meta["resetEnvs"]:
            raise RuntimeError("Grouped JS rollout reused hidden state or reset an anchor")
        device = shifts.device
        episodes = {row["envIndex"]: row for row in meta["episodes"]}
        offset = 0
        for i, count in enumerate(meta["counts"]):
            data = records[offset : offset + count]
            offset += count
            if not count or not data["done"][-1] or np.any(data["done"][:-1]):
                raise RuntimeError("Incomplete grouped JS trajectory")
            batch = MacroFrameBatch(self.meta, count)
            batch.load_rollout(data)
            frames = tuple(t.to(device) for t in batch.tensors)
            masks = torch.tensor(data["macroMask"].copy(), device=device, dtype=torch.bool)
            delays = torch.tensor(data["delayMask"].copy(), device=device)
            actions = torch.tensor(data["action"].copy(), device=device, dtype=torch.long)
            h = torch.zeros(1, 1, actor.gru.hidden_size, device=device)
            z, _ = actor.encode_observations(tuple(t.unsqueeze(0) for t in frames), h)
            macro, delay = actions.unbind(-1)
            macro_log = masked_log_probs(actor.macro_head(z[0]), masks)
            delay_log, multi = conditioned(actor, z[0], macro, delays, shifts)
            old_lp = gather(macro_log, macro) + multi * gather(delay_log, delay)
            yield SimpleNamespace(
                frames=frames,
                masks=masks,
                delays=delays,
                actions=actions,
                old_lp=old_lp,
                rewards=data["reward"],
                dt=data["dt"],
                episode=episodes[i],
            )

    def pytorch(self, actor, shifts, seeds):
        device = next(actor.parameters()).device
        shifts = shifts.to(device)
        worker = self.workers
        hidden = torch.zeros(1, self.size, actor.gru.hidden_size, device=device)
        generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
        trajectories = [[] for _ in seeds]
        active, episodes = np.ones(self.size, dtype=bool), {}
        commands = np.zeros((self.size, 2), dtype=np.uint8)
        for _ in range(self.args.grpo_horizon):
            envs = np.flatnonzero(active)
            if not len(envs):
                break
            indices = torch.as_tensor(envs, device=device)
            self.batch.load(worker.frame_observations)
            frames = tuple(
                t.index_select(0, torch.from_numpy(envs)).to(device) for t in self.batch.tensors
            )
            masks = torch.tensor(worker.observations[4][envs], device=device, dtype=torch.bool)
            delays = torch.tensor(worker.observations[5][envs], device=device)
            actions, old_lp, h = sample_rollout_actions(
                actor,
                frames,
                hidden.index_select(1, indices),
                masks,
                delays,
                shifts,
                [generators[i] for i in envs],
            )
            hidden.index_copy_(1, indices, h)
            commands[envs] = actions.cpu().numpy()
            worker.send_step(slice(0, 1), commands)
            completed, _ = (
                worker.receive_thread_step(0, worker.workers[0].receive())
                if worker.thread_pool
                else worker.recv_step(slice(0, 1))
            )
            episodes.update(completed)
            for j, i in enumerate(envs):
                trajectories[i].append(
                    (
                        tuple(t[j] for t in frames),
                        masks[j],
                        delays[j],
                        actions[j],
                        old_lp[j],
                        float(worker.rewards[i]),
                        int(worker.dt[i]),
                    )
                )
            active[envs] = ~worker.dones[envs].astype(bool)
        if active.any() or len(episodes) != self.size:
            raise RuntimeError("Incomplete grouped PyTorch rollout")
        for i, trajectory in enumerate(trajectories):
            frames, masks, delays, actions, old_lp, rewards, dt = zip(*trajectory)
            yield SimpleNamespace(
                frames=tuple(torch.stack(t) for t in zip(*frames)),
                masks=torch.stack(masks),
                delays=torch.stack(delays),
                actions=torch.stack(actions),
                old_lp=torch.stack(old_lp),
                rewards=np.asarray(rewards),
                dt=np.asarray(dt),
                episode=episodes[i],
            )

    @torch.no_grad()
    def collect(self, actor, rollout_actor, shifts, update):
        args = self.args
        rng = random.Random((args.seed << 32) ^ update ^ 0x4752504F)
        budget = math.ceil(args.num_envs * args.rollout_steps * args.grpo_ratio)
        trajectories, by_tag = [], {}
        groups = steps = zero = 0
        self.workers.start_update()
        while steps < budget and (
            not getattr(args, "grpo_max_groups", None) or groups < args.grpo_max_groups
        ):
            index, anchor = rng.choice(self.rows)
            rng_seed = rng.getrandbits(32)
            seeds = [(rng_seed + i) % (1 << 32) for i in range(self.size)]
            configs = self.configs(index, groups, seeds)
            self.workers.reset(range(self.size), lambda: next(configs))
            if args.rollout_infer_device == "js":
                group = list(self.js(actor, shifts))
            else:
                group = list(self.pytorch(rollout_actor, shifts, seeds))
            if len(group) != self.size or any(
                row.episode["grpoGroup"] != groups
                or any(
                    row.episode["snapshot"][key] != anchor[key]
                    for key in ("replay", "side", "frame", "round", "category")
                )
                for row in group
            ):
                raise RuntimeError("GRPO trajectories did not share their assigned anchor")
            if getattr(args, "reward_profile", "legacy") != "legacy" and any(
                row.episode.get("rewardProfile") != args.reward_profile for row in group
            ):
                raise RuntimeError("Incorrect grouped rollout reward profile")
            if getattr(args, "reward_profile", "legacy") == "clean_v2":
                for row in group:
                    verify_clean_episode(row.episode)
            # 每条轨迹的宏内奖励已折扣；用此前累计 dt 作指数求整条回报，再在同一快照组内标准化并裁剪。
            returns = [
                float(np.dot(row.rewards, args.gamma ** np.r_[0, np.cumsum(row.dt[:-1])]))
                for row in group
            ]
            if not np.isfinite(returns).all() or any(not np.all(row.dt) for row in group):
                raise RuntimeError("Nonfinite or zero-duration grouped trajectory")
            advantages, zero_variance = group_advantages(returns, args.grpo_adv_clip)
            for row, score, advantage in zip(group, returns, advantages):
                row.score, row.advantage = score, float(advantage)
            trajectories.extend(group)
            tag = by_tag.setdefault(anchor.get("tag", anchor["category"]), [0, 0, []])
            tag[0] += 1
            tag[1] += zero_variance
            tag[2].extend(group)
            zero += zero_variance
            groups += 1
            steps += sum(len(row.dt) for row in group)

        def summary(items, count, zeros):
            return {
                "groups": count,
                "trajectories": len(items),
                "meanReturn": float(np.mean([r.score for r in items])),
                "bestReturn": max(r.score for r in items),
                "advStd": float(np.std([r.advantage for r in items])),
                "zeroVarFrac": zeros / count,
            }

        return trajectories, {
            **summary(trajectories, groups, zero),
            "steps": steps,
            "criticSteps": 0,
            "perTag": {
                tag: summary(items, count, zeros) for tag, (count, zeros, items) in by_tag.items()
            },
        }


def train(
    args,
    meta,
    actor,
    critic,
    ref,
    workers,
    device,
    pool,
    readers,
    stop,
    metrics,
    end_update=None,
    force_resume=False,
    continuing=False,
    grouped_workers=None,
):
    with training_guard():
        n, horizon, chunk = args.num_envs, args.rollout_steps, args.chunk_len
        js_rollout = args.rollout_infer_device == "js"
        rollout_device = torch.device("cpu") if args.rollout_infer_device == "cpu" else device
        cpu_offload = rollout_device != device
        demo = DemoBatches(args, meta) if args.demo_coef else None
        normal_aux = (
            NormalHumanAux(
                args.normal_aux_data,
                args.normal_aux_sha256,
                meta,
                args.normal_aux_batch_size,
                args.normal_aux_delay_coef,
            )
            if getattr(args, "normal_aux_coef", 0)
            else None
        )
        staging = RolloutStaging(meta, n, rollout_device)
        batch = staging.batch
        rollout_obs = tuple(
            torch.empty((horizon, *x.shape), dtype=x.dtype, device=rollout_device)
            for x in batch.tensors
        )
        rollout_masks = torch.empty((horizon, n, MACROS), dtype=torch.bool, device=rollout_device)
        rollout_buffers = (
            rollout_masks,
            torch.empty_like(rollout_masks, dtype=torch.uint8),
            torch.empty((horizon, n, 2), dtype=torch.long, device=rollout_device),
            torch.empty((horizon, n), device=rollout_device),
            torch.empty((horizon // chunk, n, actor.gru.hidden_size), device=rollout_device),
        )
        rollout_masks, rollout_delays, rollout_actions, rollout_lp, rollout_initial = (
            rollout_buffers
        )
        if js_rollout:
            records = np.empty((n, horizon), dtype=workers.transition_dtype)
            initial_hidden = np.empty((n, actor.gru.hidden_size), np.float32)
            record_batch = MacroFrameBatch(meta, n * horizon, pin_memory=device.type == "cuda")
        obs = (
            tuple(torch.empty_like(x, device=device) for x in rollout_obs)
            if cpu_offload
            else rollout_obs
        )
        training_buffers = (
            tuple(torch.empty_like(x, device=device) for x in rollout_buffers)
            if cpu_offload
            else rollout_buffers
        )
        masks, delay_masks, actions, old_lp, actor_initial = training_buffers
        rewards = np.empty((horizon, n), np.float32)
        dt = np.empty((horizon, n), np.uint16)
        done = np.empty((horizon, n), bool)
        if workers.behavior:
            workers.rollout_entropy = torch.empty((horizon, n), device=rollout_device)
            workers.rollout_opponents = (
                np.empty((horizon, n), np.uint16) if not js_rollout else None
            )
        runtime = TRAINING_RUNTIME.get()
        runtime.capture_entropy = workers.behavior and not js_rollout
        prev_done = np.empty_like(done)
        last_done = np.zeros(n, bool)
        hidden_shape = (1, n, actor.gru.hidden_size)
        actor_h = torch.zeros(hidden_shape, device=rollout_device)
        critic_h, ref_h = (torch.zeros(hidden_shape, device=device) for _ in range(2))
        shifts = torch.arange(len(DELAYS), device=device)
        rollout_shifts = shifts.to(rollout_device)
        params = list(actor.parameters()) + list(critic.parameters())
        optimizer = torch.optim.Adam(params, lr=args.lr)
        recent, lua, neural = (deque(maxlen=args.rolling_episodes) for _ in range(3))
        combo = deque(maxlen=args.rolling_episodes)
        per_difficulty = {
            name: deque(maxlen=args.rolling_episodes) for name, _ in args.lua_difficulties
        }
        drill_opponents = (
            "defense-sparring",
            "always-tech",
            "tech_reactive",
            "iron_turtle",
            "remilia_22b",
        )
        if getattr(args, "youmu_clean_curriculum", False):
            drill_opponents = (*drill_opponents, *STYLES)
        record_counts = {name: 0 for name in (*per_difficulty, "neural", *drill_opponents)}
        resets_by_env = np.zeros(n, np.int64)
        selected_update, best_state, best_score = 0, None, (-1.0, -math.inf)
        updates = []
        start_update = 1
        windows = {"recent": recent, "lua": lua, "neural": neural, "combo": combo, **per_difficulty}
        elapsed_before = 0.0
        next_episode_seed = args.seed
        initial_seeds = None
        stem = args.model_stem
        pool_dir = args.out_dir / f"{stem}_pool"
        resume_output = args.out_dir / f"{stem}_resume.pt"
        forked = args.resume_ckpt and resume_output.resolve() != args.resume_ckpt.resolve()
        # 续训先核对 BC 元数据，再恢复 actor、critic、Adam、更新号与采样进度。环境按种子重新开局。
        if args.resume_ckpt:
            saved = vars(args).pop("resume_state")
            if saved["meta"].keys() != meta.keys() or any(
                not np.array_equal(meta[k], saved["meta"][k]) for k in meta
            ):
                raise ValueError("Resume metadata differs from the BC checkpoint")
            start_update = saved["update"] + 1
            if start_update > args.total_updates:
                raise ValueError("Set --updates above the last completed update")
            actor.load_state_dict(saved["actor"])
            critic.load_state_dict(saved["critic"])
            optimizer.load_state_dict(saved["optimizer"])
            if not args.reset_best_on_resume:
                selected_update, best_score = saved["selected_update"], saved["best_score"]
                # Until a Lua evaluation qualifies, the selected export follows the latest actor.
                best_state = saved["best_state"] if best_score[0] >= 0 else None
            updates = saved["updates"]
            record_counts.update(saved["record_counts"])
            saved_resets = np.asarray(saved["resets_by_env"], dtype=np.int64)
            shared = min(n, len(saved_resets))
            resets_by_env[:shared] = saved_resets[:shared]
            if shared < n and len(saved_resets):
                resets_by_env[shared:] = int(saved_resets.max()) + 1
            if "next_episode_seed" in saved:
                next_episode_seed = saved["next_episode_seed"]
            else:
                initial_seeds = [int(args.seed + i + resets_by_env[i] * n) for i in range(n)]
                next_episode_seed = max(initial_seeds) + 1
            if not args.reset_best_on_resume:
                for key, window in windows.items():
                    window.extend(saved["windows"].get(key, []))
            if not runtime.rng:
                torch.set_rng_state(saved["torch_rng"])
                if device.type == "cuda" and saved["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(saved["cuda_rng"], device)
            elapsed_before = saved["elapsed_seconds"]
            del saved

        rollout_actor = deepcopy(actor).cpu().eval().requires_grad_(False) if cpu_offload else actor

    worker_count = len(workers.workers)
    queues = EpisodeQueues(
        lambda seed: episode_config(args, pool, seed, meta["env_dim"]),
        worker_count,
        args.envs_per_worker,
        resets_by_env,
        next_episode_seed,
    )
    initial_sync = 0.0
    if js_rollout:
        mark = time.perf_counter()
        initial_copy = workers.sync_actor(actor, readers, meta)
        if grouped_workers:
            grouped_workers.sync_actor(actor, readers, meta)
        initial_sync = time.perf_counter() - mark
    grouped_rollouts = GroupedRollouts(args, meta, grouped_workers) if grouped_workers else None
    initial_configs = iter(queues.initial(initial_seeds))
    workers.reset(range(n), lambda: next(initial_configs))
    timed_waits = args.rollout_sleep_ms > 0 or (
        args.pipeline
        and args.infer_coalesce_ms > 0
        and rollout_inference_target(args, worker_count) > 1
    )
    run_start = time.perf_counter()
    report = {
        **(
            {"macroSchema": MACRO_V5_SCHEMA, "featureVersion": 5, "selfDim": meta["self_dim"]}
            if meta.get("macro_schema") == MACRO_V5_SCHEMA
            else {}
        ),
        "arch": "gru_macro",
        "tag": args.out_tag,
        "pipeline": args.pipeline,
        "gamma": args.gamma,
        "workerMode": args.worker_mode,
        "rolloutInferDevice": "js" if js_rollout else rollout_device.type,
        "gaeLambda": args.gae_lambda,
        "numEnvs": n,
        "rolloutSteps": horizon,
        "luaProb": args.lua_prob,
        "envDim": meta["env_dim"],
        "anchorModels": [str(path) for path in args.anchor_models],
        "p1Deck": args.p1_deck,
        "humanOppProb": args.human_opp_prob,
        "humanOppModels": [str(p) for p in args.human_opp_models],
        "selfCrushPenalty": args.self_crush_penalty,
        "lowSpiritFlightPenalty": args.low_spirit_flight_penalty,
        "oppChars": pool.allowed,
        "bcAuxCoef": args.bc_aux_coef,
        "pressureReward": args.pressure_reward,
        "sparringRatio": args.sparring_ratio,
        "snapshotRatio": args.snapshot_ratio,
        "snapshotPool": str(args.snapshot_pool) if args.snapshot_pool else None,
        "snapshotHorizon": args.snapshot_horizon,
        "comboRatio": args.combo_ratio,
        "comboPool": str(args.combo_pool) if args.combo_pool else None,
        "specialistRatio": args.specialist_ratio,
        "specialistPool": str(args.specialist_pool) if args.specialist_pool else None,
        "specialistHorizon": args.specialist_horizon,
        "techCatchBonus": args.tech_catch_bonus,
        "punishBonus": args.punish_bonus,
        "comboHorizon": args.combo_horizon,
        "limit100Bonus": args.limit100_bonus,
        "comboDropPenalty": args.combo_drop_penalty,
        "luaDifficulties": dict(args.lua_difficulties),
        "selectedUpdate": selected_update if best_state else start_update - 1,
        "elapsedSeconds": elapsed_before,
        "updates": updates,
    }
    if demo is not None:
        report.update(
            demoData=str(args.demo_data),
            demoCoef=args.demo_coef,
            demoBatchSize=args.demo_batch_size,
        )
    if normal_aux is not None:
        report["normalHumanAux"] = {
            "manifestSha256": args.normal_aux_sha256,
            "windowsSha256": normal_aux.manifest["windowsSha256"],
            "sourceBcSha256": normal_aux.manifest["sourceBcSha256"],
            "featuresSha256": normal_aux.manifest["featuresSha256"],
            "windows": normal_aux.count,
            "batchSize": args.normal_aux_batch_size,
            "coefficient": args.normal_aux_coef,
            "delayCoefficient": args.normal_aux_delay_coef,
        }
    profile = getattr(args, "reward_profile", "legacy")
    if profile != "legacy":
        report.update(
            rewardProfile=profile,
            rewardTableSha256=meta["reward_table_sha256"],
            normalPool=str(args.normal_pool) if args.normal_pool else None,
            normalPoolSha256=args.normal_pool_sha256,
        )
        if pool.normal:
            report["normalStartProbabilities"] = pool.normal.shares
        if getattr(pool, "youmu_clean", None):
            report["youmuCleanStartProbabilities"] = pool.youmu_clean.shares
            report["grpoPoolSha256"] = args.grpo_pool_sha256
            report["grpoMaxGroups"] = args.grpo_max_groups
    if js_rollout:
        report["initialWeightSyncMs"] = initial_sync * 1000
        report["initialWeightCopyMs"] = initial_copy
    metrics.initialize(report, resuming=args.resume_ckpt is not None, continuing=continuing)

    # 续训文件包含优化器、随机状态、对手池和下一开局种子。先写临时文件，再替换上一次完整检查点。
    def save_resume():
        partial = resume_output.with_suffix(".pt.partial")
        snapshots = [
            p.name if p.parent.resolve() == pool_dir.resolve() else str(p.resolve())
            for p in pool.snapshots
        ]
        torch.save(
            dict(
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                optimizer=optimizer.state_dict(),
                update=update,
                selected_update=report["selectedUpdate"],
                best_score=best_score,
                best_state=best_state or (actor.state_dict(), critic.state_dict()),
                updates=updates,
                resets_by_env=resets_by_env.tolist(),
                record_counts=record_counts,
                next_episode_seed=queues.next_seed,
                windows={k: list(v) for k, v in windows.items()},
                elapsed_seconds=report["elapsedSeconds"],
                pool_snapshots=snapshots,
                torch_rng=(
                    runtime.rng["cpu"].get_state() if runtime.rng else torch.get_rng_state()
                ),
                cuda_rng=(
                    runtime.rng["cuda"].get_state()
                    if runtime.rng
                    else torch.cuda.get_rng_state(device)
                )
                if device.type == "cuda"
                else None,
                meta=meta,
                args=json.loads(json.dumps(vars(args), default=lambda path: str(path.resolve()))),
            ),
            partial,
        )
        partial.replace(resume_output)

    save_final_resume = False
    end_update = (
        min(end_update, args.total_updates) if end_update is not None else args.total_updates
    )
    if end_update < start_update:
        raise ValueError("A training turn must include at least one new update")
    # 每轮更新按进度设置学习率和 KL 系数，采集 rollout，计算半马尔可夫优势，优化后同步策略并写训练指标。
    for update in range(start_update, end_update + 1):
        start = time.perf_counter()
        timings = dict.fromkeys(
            (
                "pack",
                "inference",
                "send",
                "receive",
                "reset",
                "ppo",
                "other",
                "resetWorker",
                "weightSync",
                "throttle",
            ),
            0.0,
        )
        timings["scatter"] = 0.0
        workers.start_update()
        schedule_start = getattr(args, "schedule_start_update", 1)
        fraction = (update - schedule_start) / max(1, args.total_updates - schedule_start)
        lr = args.lr + (args.lr_end - args.lr) * fraction
        kl_coef = args.kl_coef + (args.kl_coef_end - args.kl_coef) * fraction
        for group in optimizer.param_groups:
            group["lr"] = lr

        mark = time.perf_counter()
        queues.start_update()
        timings["reset"] += time.perf_counter() - mark
        reference = ref_log_probs = None
        grouped, grpo_stats = (), None
        refills = 0
        with torch.inference_mode():
            if js_rollout:
                completed, total_js_ms, refills = collect_js_rollout(
                    args, workers, readers, queues, records, initial_hidden, timings
                )
            else:
                with rollout_timer(timed_waits):
                    completed, total_js_ms, infer_calls = collect_rollout(
                        args,
                        rollout_actor,
                        workers,
                        readers,
                        staging,
                        rollout_obs,
                        rollout_masks,
                        rollout_delays,
                        rollout_actions,
                        rollout_lp,
                        actor_h,
                        rollout_initial,
                        rewards,
                        dt,
                        done,
                        prev_done,
                        last_done,
                        rollout_shifts,
                        queues.restart,
                        timings,
                    )
        if grouped_rollouts:
            mark = time.perf_counter()
            grouped, grpo_stats = grouped_rollouts.collect(
                actor, actor if js_rollout else rollout_actor, shifts, update
            )
            timings["grpoRollout"] = time.perf_counter() - mark
        with training_guard():
            with torch.inference_mode():
                if js_rollout:
                    infer_calls = 0
                    mark = time.perf_counter()
                    record_batch.load_rollout(records)
                    for dest, source in zip(obs, record_batch.tensors):
                        dest.copy_(
                            source.reshape(n, horizon, *source.shape[1:]).transpose(0, 1),
                            non_blocking=source.is_pinned(),
                        )
                    for dest, key in (
                        (masks, "macroMask"),
                        (delay_masks, "delayMask"),
                        (actions, "action"),
                    ):
                        dest.copy_(
                            torch.from_numpy(np.ascontiguousarray(records[key].swapaxes(0, 1)))
                        )
                    rewards[:], dt[:], done[:] = (
                        records[key].T for key in ("reward", "dt", "done")
                    )
                    prev_done[0], prev_done[1:] = last_done, done[:-1]
                    last_done[:] = done[-1]
                    timings["pack"] += time.perf_counter() - mark
                mark = time.perf_counter()
                online = timings["inference"]
                if cpu_offload:
                    for target_buffer, rollout_buffer in zip(
                        (*obs, *training_buffers), (*rollout_obs, *rollout_buffers)
                    ):
                        target_buffer.copy_(rollout_buffer)
                resets = torch.from_numpy(prev_done).to(device)
                batch.load(workers.frame_observations)
                final_obs = tuple(x.to(device) for x in batch.tensors)
                if js_rollout:
                    (
                        lp,
                        values,
                        bootstrap,
                        ref_log_probs,
                        initial,
                        critic_initial,
                        critic_h,
                        ref_h,
                    ) = post_js_rollout(
                        args,
                        actor,
                        critic,
                        ref,
                        obs,
                        final_obs,
                        prev_done,
                        last_done,
                        torch.from_numpy(initial_hidden).to(device).unsqueeze(0),
                        critic_h,
                        ref_h,
                        masks,
                        delay_masks,
                        actions,
                        shifts,
                        workers.rollout_entropy if workers.behavior else None,
                    )
                    old_lp.copy_(lp)
                    actor_initial.copy_(initial)
                else:
                    values, reference, critic_initial, critic_h, ref_h = recurrent_pass(
                        critic, ref, obs, resets, critic_h, ref_h, chunk
                    )
                    terminal = torch.from_numpy(last_done).to(device).view(1, -1, 1)
                    critic_h.masked_fill_(terminal, 0)
                    ref_h.masked_fill_(terminal, 0)
                    bootstrap, _ = critic(tuple(x.unsqueeze(1) for x in final_obs), critic_h)
                    bootstrap = bootstrap[:, 0]
                if update == 1 and not args.resume_ckpt:
                    chosen_macro, chosen_delay = actions.unbind(-1)
                    if ref_log_probs is None:
                        ref_logits = masked_log_probs(ref.macro_head(reference), masks)
                        ref_delay_logits, _ = conditioned(
                            ref, reference, chosen_macro, delay_masks, shifts
                        )
                    else:
                        ref_logits, ref_delay_logits, _ = ref_log_probs
                    reference_lp = gather(ref_logits, chosen_macro) + gather(
                        ref_delay_logits, chosen_delay
                    )
                    error = (reference_lp - old_lp).abs().max().item()
                    if not np.isfinite(error) or error > 1e-4:
                        raise RuntimeError(
                            f"Initial online vs recurrent log-probability mismatch: {error}"
                        )
                    print(f"Initial masked joint log-probability parity: {error:.3g}", flush=True)
                values_np = values.cpu().numpy()
                td_rewards = (
                    bootstrap_time_limits(
                        completed,
                        rewards,
                        dt,
                        critic,
                        meta,
                        obs,
                        resets,
                        critic_initial,
                        chunk,
                        args.gamma,
                    )
                    if profile != "legacy"
                    else rewards
                )
                raw_adv = semi_mdp_gae(
                    td_rewards,
                    dt,
                    done,
                    values_np,
                    bootstrap.cpu().numpy(),
                    args.gamma,
                    args.gae_lambda,
                )
                if (
                    not np.isfinite(raw_adv).all()
                    or not np.isfinite(rewards).all()
                    or not np.all(dt)
                ):
                    raise RuntimeError("Nonfinite Semi-MDP rollout or zero duration")
                advantage = torch.from_numpy(raw_adv).to(device)
                target = advantage + values
                value_explained_variance = explained_variance(target, values)
                advantage = (advantage - advantage.mean()) / advantage.std(
                    unbiased=False
                ).clamp_min(1e-8)
                timings["inference"] += time.perf_counter() - mark

            for item in completed:
                recent.append(item)
                if item["opponentType"] == "lua":
                    if not item.get("snapshot") and item.get("matchCompleted", True):
                        lua.append(item)
                    if item.get("difficulty") in per_difficulty:
                        per_difficulty[item["difficulty"]].append(item)
                        record_counts[item["difficulty"]] += 1
                elif item["opponentType"] == "neural":
                    neural.append(item)
                    record_counts["neural"] += 1
                elif item.get("comboEpisode"):
                    combo.append(item)
                    record_counts["always-tech"] += 1
                else:
                    record_counts[item["opponentType"]] += 1
            lua_win = win_rate(lua)
            new_best = False
            if len(lua) >= min(20, args.rolling_episodes) and (
                not args.reset_best_on_resume or update > start_update
            ):
                score = lua_win, average(lua, "dmgDealt") - average(lua, "dmgTaken")
                if score > best_score:
                    best_score, selected_update = score, update - 1
                    best_state = snapshot(actor), snapshot(critic)
                    new_best = True

            mark = time.perf_counter()
            ref_args = {"ref_log_probs": ref_log_probs} if js_rollout else {}
            if grouped:
                ref_args["grouped"] = grouped
            if demo is not None:
                ref_args["demo"] = demo
            if normal_aux is not None:
                ref_args["normal_aux"] = normal_aux
            (
                policy_loss,
                value_loss,
                entropy,
                kl,
                clip,
                aux,
                approx_kl,
                grad_norm,
                max_grad_norm,
                *demo_stats,
            ) = optimize(
                args,
                actor,
                critic,
                ref,
                optimizer,
                params,
                obs,
                masks,
                delay_masks,
                actions,
                old_lp,
                advantage,
                target,
                resets,
                actor_initial,
                critic_initial,
                reference,
                shifts,
                kl_coef,
                **ref_args,
            )
            if cpu_offload:
                rollout_actor.load_state_dict(actor.state_dict())
            timings["ppo"] = time.perf_counter() - mark
        if js_rollout:
            mark = time.perf_counter()
            weight_copy = workers.sync_actor(actor, readers)
            if grouped_workers:
                grouped_workers.sync_actor(actor, readers)
            timings["weightSync"] = time.perf_counter() - mark
        if args.snapshot_interval and update % args.snapshot_interval == 0:
            path = pool_dir / f"snap_u{update:04d}.json"
            path.parent.mkdir(exist_ok=True)
            export_policy(meta, snapshot(actor), path)
            pool.add(path)
        if update in getattr(args, "candidate_updates", ()):
            directory = args.out_dir / "candidates" / f"U{update}"
            directory.mkdir(parents=True, exist_ok=False)
            write_checkpoint(directory, stem, meta, snapshot(actor), snapshot(critic))
            (directory / f"{stem}.bin").write_bytes(pack_actor(actor, meta, stem))
            json_atomic(directory / "ready.json", {"update": update, "stem": stem})
        gc_tail = workers.drain_gc()
        behavior_stats = None
        if workers.behavior:
            opponents = records["opponent"].T if js_rollout else workers.rollout_opponents
            chosen_macros = (
                records["action"][..., 0].T if js_rollout else rollout_actions[..., 0].cpu().numpy()
            )
            behavior_stats = summarize_behavior(
                opponents,
                chosen_macros,
                workers.rollout_entropy.cpu().numpy(),
                values_np + raw_adv,
                raw_adv,
                completed,
                workers.behavior_totals,
                {"approxKl": approx_kl, "kl": kl, "bcForwardKl": aux},
                **({"reward_profile": profile} if profile != "legacy" else {}),
            )
            if profile != "legacy":

                def selection_counts(selected):
                    counts = np.bincount(selected.ravel(), minlength=MACROS)
                    return {
                        "decisions": int(counts.sum()),
                        "wait": int(counts[0]),
                        "waitGuard": int(counts[[0, 2, 4]].sum()),
                        "attacks": int(counts[28:51].sum()),
                    }

                behavior_stats["normalSelections"] = {
                    "overall": selection_counts(chosen_macros),
                    "byOpponentCode": {
                        str(code): selection_counts(chosen_macros[opponents == code])
                        for code in np.unique(opponents)
                    },
                }
        elapsed = time.perf_counter() - start
        if getattr(args, "round3b_youmu", False):
            ledger = behavior_stats["rewardShares"]
            residual = abs(
                sum(item["signedMean"] for item in ledger.values()) - float(rewards.mean())
            )
            if (
                behavior_stats["unmappedRewardAbsolute"]
                or not math.isfinite(residual)
                or residual > 1e-7
            ):
                raise RuntimeError(f"Unreconciled clean_v2 rollout at U{update}: {residual}")
        scatter = timings.pop("scatter")
        mean_reset_worker = timings.pop("resetWorker") / worker_count
        timings["other"] = max(0, elapsed - sum(timings.values()))
        frames = int(dt.sum())
        stats = {
            "update": update,
            "completedEpisodes": len(completed),
            "rollingEpisodes": len(recent),
            "winRate": win_rate(completed),
            "avgReward": average(completed, "reward"),
            "avgDmgDealt": average(completed, "dmgDealt"),
            "avgDmgTaken": average(completed, "dmgTaken"),
            "rollingWinRate": win_rate(recent),
            "rollingAvgReward": average(recent, "reward"),
            "rollingAvgDmgDealt": average(recent, "dmgDealt"),
            "rollingAvgDmgTaken": average(recent, "dmgTaken"),
            "rollingLuaWinRate": lua_win,
            "rollingLuaAvgReward": average(lua, "reward"),
            "rollingPoolWinRate": win_rate(neural),
            "rollingPoolAvgReward": average(neural, "reward"),
            "rollingLuaDifficultyWinRate": {
                d: win_rate(window) for d, window in per_difficulty.items()
            },
            "rollingLuaDifficultyEpisodes": {
                d: len(window) for d, window in per_difficulty.items()
            },
            "totalOpponentEpisodes": record_counts.copy(),
            "poolSize": len(pool.snapshots),
            "policyLoss": policy_loss,
            "valueLoss": value_loss,
            "clipFrac": clip,
            "kl": kl,
            "entropy": entropy,
            "approxKl": approx_kl,
            "explainedVariance": value_explained_variance,
            "gradNorm": grad_norm,
            "maxGradNorm": max_grad_norm,
            "bcForwardKl": aux,
            "snapshotEpisodes": sum(
                bool(i.get("snapshot"))
                and not (i.get("comboEpisode") or i.get("specialistEpisode"))
                for i in completed
            ),
            "specialistEpisodes": sum(bool(i.get("specialistEpisode")) for i in completed),
            "techCatches": sum(i.get("techCatches", 0) for i in completed),
            "cleanPunishes": sum(i.get("cleanPunishes", 0) for i in completed),
            "comboEpisodes": sum(bool(i.get("comboEpisode")) for i in completed),
            "rollingComboEpisodes": len(combo),
            "rollingComboLimit100Rate": average(combo, "comboLimit100"),
            "luaWarnings": sum(i["luaWarnings"] for i in completed),
            "pressureEvents": {
                key: sum(i.get("pressureEvents", {}).get(key, 0) for i in completed)
                for key in args.pressure_reward
            },
            "lr": lr,
            "klCoef": kl_coef,
            "fps": horizon * n / elapsed,
            "macroStepsPerSec": horizon * n / elapsed,
            "macroSteps": horizon * n,
            "gameFrames": frames,
            "gameFps": frames / elapsed,
            "meanDt": frames / (horizon * n),
            "rolloutMeanStepReward": float(rewards.mean()),
            "updateSec": elapsed,
            "rolloutInferSec": timings["inference"] + timings["pack"],
            "rolloutInferCalls": infer_calls,
            "rolloutInferMeanBatch": horizon * n / infer_calls if infer_calls else 0.0,
            "rolloutEnvSec": timings["send"] + timings["receive"],
            "rolloutJsSimSec": total_js_ms / (1000 * worker_count),
            "resetWorkerMeanSec": mean_reset_worker,
            "rolloutResetSec": timings["reset"],
            "ppoUpdateSec": timings["ppo"],
            "otherSec": timings["other"],
            "timingBreakdown": timings,
        }
        if demo_stats:
            stats.update(zip(("demo_loss", "demo_acc"), demo_stats))
        if normal_aux is not None:
            stats["normalHumanAux"] = normal_aux.update_stats()
            stats["normalHumanAux"]["weightedLoss"] = (
                stats["normalHumanAux"]["loss"] * args.normal_aux_coef
            )
        if profile != "legacy":
            stats["rewardProfile"] = profile
            stats["curriculumStarts"] = dict(queues.curriculum_starts)
            queues.curriculum_starts.clear()
            if getattr(args, "round3a_rivals", False):
                stats["round3aStartDetails"] = dict(queues.round3a_start_details)
                queues.round3a_start_details.clear()
            stats["pressureEvents"] = {
                key: sum(e.get("pressureEvents", {}).get(key, 0) for e in completed)
                for key in sorted({k for e in completed for k in e.get("pressureEvents", {})})
            }
            stats["curriculumEpisodesFinished"] = {
                k: sum(e.get("curriculumCategory") == k for e in completed)
                for k in (
                    pool.normal.shares
                    if pool.normal
                    else ("cross", "u420", "selfplay", "lua", "snapshot")
                )
            }
            stats["truncatedEpisodes"] = sum(bool(e.get("truncated")) for e in completed)
            stats["completedFreshMatches"] = sum(bool(e.get("matchCompleted")) for e in completed)
            if getattr(pool, "youmu_clean", None):
                stats["luaStartsByCharacter"] = dict(queues.lua_character_starts)
                pool.youmu_clean.count_lua(queues.lua_character_starts)
                queues.lua_character_starts.clear()
                groups = {}
                for e in completed:
                    verify_clean_episode(e)
                    group = groups.setdefault(
                        e["curriculumCategory"],
                        {
                            "episodes": 0,
                            "wins": 0,
                            "decided": 0,
                            "truncated": 0,
                            "macroSteps": 0,
                            "gameFrames": 0,
                        },
                    )
                    group["episodes"] += 1
                    group["wins"] += (
                        e["winner"] == "neural_p1" or e.get("drillRoundWinner") == "learner"
                    )
                    group["decided"] += bool(e.get("matchCompleted") or e.get("drillRoundWinner"))
                    group["truncated"] += bool(e.get("truncated"))
                    group["macroSteps"] += e["macroSteps"]
                    group["gameFrames"] += e["frames"]
                stats["curriculumOutcomes"] = groups
                stats["curriculumEpisodesFinished"] = {k: v["episodes"] for k, v in groups.items()}
        if grpo_stats is not None:
            stats["grpo"] = grpo_stats
        for field, keys in [
            ("pool", ("lua", "anchor", "selfplay", *drill_opponents)),
            ("oppCharId", range(20)),
        ]:
            breakdown = {}
            if field == "pool" and args.human_opp_prob:
                keys = (*keys, "human-bc")
            for key in keys:
                matches = [item for item in recent if item[field] == key]
                breakdown[key] = {
                    "episodes": len(matches),
                    "winRate": win_rate(matches),
                    "distinctMacros": len({m for item in matches for m in item["actions"]}),
                }
            stats[field] = breakdown
        stats["pipeline"] = summarize(
            elapsed * 1000,
            {
                **timings,
                "ipc": timings["send"] + scatter,
                "online": online,
                "post": timings["inference"] - online,
            },
            workers.batch_sizes,
            workers.rollout_samples if js_rollout else workers.step_samples,
            stats["rolloutJsSimSec"] * 1000,
            resources(workers.workers, device),
            gc_tail,
            step_times=workers.rollout_step_times if js_rollout else None,
        )
        if js_rollout:
            stats["pipeline"]["resetQueueRefills"] = refills
            stats["pipeline"]["weightCopyMs"] = weight_copy
        if behavior_stats is not None:
            behavior_stats["episodeMix"] = {
                "wholeMatch": sum(
                    not item.get("snapshot") and item["pool"] != "defense-sparring"
                    for item in completed
                ),
                "sparring": sum(
                    not item.get("snapshot") and item["pool"] == "defense-sparring"
                    for item in completed
                ),
            }
            rival_results = {}
            for item in completed:
                if item["pool"] == "human-bc":
                    result = rival_results.setdefault(
                        item["opponentName"], {"episodes": 0, "wins": 0}
                    )
                    result["episodes"] += 1
                    result["wins"] += item["winner"] == "neural_p1"
            behavior_stats["rivalResults"] = rival_results
            if getattr(args, "full_match_frames", None):
                full_matches = [item for item in completed if item.get("roundWins")]
                behavior_stats["fullMatches"] = {
                    "completed": sum(max(item["roundWins"]) == 2 for item in full_matches),
                    "frameCapped": sum(max(item["roundWins"]) < 2 for item in full_matches),
                    "macroStepsInFinishedEpisodes": sum(
                        item["macroSteps"] for item in full_matches
                    ),
                    "byPool": {
                        name: sum(item["pool"] == name for item in full_matches)
                        for name in ("lua", "human-bc", "anchor", "selfplay")
                    },
                }
            stats["behavior"] = behavior_stats
        row = metrics.append(
            stats,
            selected_update if best_state else update,
            elapsed_before + time.perf_counter() - run_start,
        )
        print(row, flush=True)
        periodic = args.checkpoint_interval > 0 and update % args.checkpoint_interval == 0
        finishing = update == end_update or stop.is_set()

        def publish_checkpoints():
            if periodic and not finishing:
                save_resume()
            if new_best:
                write_checkpoint(args.out_dir, stem, meta, *best_state)

        if finishing:
            save_final_resume = force_resume or periodic or bool(forked)
            publish_checkpoints()
        elif periodic or new_best:
            metrics.sync(publish_checkpoints)
        if update < args.total_updates and args.update_sleep:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            stop.wait(args.update_sleep)
        if stop.is_set():
            save_final_resume = True
            break
        if update == 3:
            eta = sum(row["updateSec"] for row in updates) / 3 * args.total_updates / 60
            print(f"Projected full run from updates 1–3: {eta:.1f} min", flush=True)
    return best_state, save_resume if save_final_resume else None


def parity_sample(meta, folder=None):
    self_dim = meta["self_dim"]
    env_dim = meta["env_dim"]
    if meta.get("macro_mode") == "generic" and folder is None:
        version = "v3-" if meta.get("macro_schema") == GENERIC_MACRO_V3_SCHEMA else ""
        folder = ROOT / "output/ml-data" / f"generic-macro-{version}{meta['char_id']}"
    default_folders = {
        MACRO_V5_ENV_DIM: MACRO_V5_SCHEMA,
        MACRO_V4_ENV_DIM: MACRO_V4_SCHEMA,
        102: "youmu-allchar-macro-v3",
        91: "youmu-allchar-macro-v1",
    }
    folder = folder or ROOT / "output/ml-data" / default_folders.get(
        env_dim, "youmu-mirror-macro-v2"
    )
    own = np.fromfile(folder / "self.f32", dtype="<f4", count=64 * self_dim).reshape(-1, self_dim)
    env = np.fromfile(folder / "env.f32", dtype="<f4", count=64 * env_dim).reshape(-1, env_dim)
    acts = np.fromfile(folder / "acts.i16", dtype="<i2", count=128).reshape(-1, 2)
    macro = np.arange(len(own), dtype=np.int64) % MACROS
    cards = ()
    if has_card_tokens(meta):
        cards = tuple(
            np.fromfile(folder / f"{side}_card_ids.bin", dtype="<u2", count=len(own) * HAND_SLOTS)
            .astype(np.int32)
            .reshape(len(own), HAND_SLOTS)
            for side in ("self", "opp")
        )
    return SimpleNamespace(metadata=meta, parity_sample=(own, env, acts, macro, *cards))


def prepare_training(args, device):
    ckpt = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    schema = ckpt.get("macro_schema")
    generic_v3 = schema == GENERIC_MACRO_V3_SCHEMA
    feature_version = ckpt.get("feature_version", 2)
    widths = (ckpt["self_dim"], ckpt["env_dim"])
    if ckpt.get("macro_mode") == "generic":
        char = ckpt.get("char_id")
        own_width = GENERIC_MACRO_V3_SELF_DIM if generic_v3 else SELF_DIM
        if (
            type(char) is not int
            or char not in range(20)
            or args.p1_char not in (None, char)
            or widths != (own_width, GENERIC_MACRO_ENV_DIM)
            or feature_version != (3 if generic_v3 else 2)
        ):
            raise ValueError(
                "Generic checkpoint does not match --p1-char or its observation schema"
            )
        args.p1_char = char
    elif args.p1_char not in (None, 5) or schema in (
        GENERIC_MACRO_V2_SCHEMA,
        GENERIC_MACRO_V3_SCHEMA,
    ):
        raise ValueError("Choose a matching generic BC checkpoint for --p1-char")
    else:
        args.p1_char = None
    legacy_widths = (
        (SELF_DIM, ENV_DIM),
        (SELF_DIM, 91),
        (100, 102),
        *(dims[1:] for dims in YOUMU_CARD_SCHEMAS.values()),
    )
    if (
        ckpt.get("arch") != "gru_macro"
        or (not generic_v3 and widths not in legacy_widths)
        or ckpt["delay_buckets"] != DELAYS
    ):
        raise ValueError("Expected a supported Macro BC checkpoint with standard delay buckets")
    if (ckpt["env_dim"] == 102) != (ckpt.get("macro_schema") == "youmu-allchar-macro-v3"):
        raise ValueError("Macro V3 schema and observation widths disagree")
    for name, (version, own_width, env_width) in YOUMU_CARD_SCHEMAS.items():
        if (widths == (own_width, env_width)) != (schema == name) or (
            feature_version == version
        ) != (schema == name):
            raise ValueError(f"Macro V{version} schema and observation widths disagree")
    if has_card_tokens(ckpt) and (
        ckpt.get("card_vocab_size"),
        ckpt.get("hand_slots"),
        ckpt.get("card_embed_dim"),
    ) != (CARD_EMBED_VOCAB, HAND_SLOTS, CARD_EMBED_DIM):
        raise ValueError("Invalid macro checkpoint card metadata")
    model_schema = dict(feature_version=feature_version, macro_schema=schema)
    actor = YoumuMacroGRUNet(*model_dimensions(ckpt), **model_schema)
    actor.load_state_dict(ckpt["model_state"])
    ref = deepcopy(actor).to(device).eval().requires_grad_(False)
    critic = CriticMacroGRUNet(*model_dimensions(ckpt), **model_schema).to(device)
    critic.load_state_dict(
        {k: v for k, v in actor.state_dict().items() if k in critic.state_dict()}, strict=False
    )
    nn.init.zeros_(critic.value_head.weight)
    nn.init.zeros_(critic.value_head.bias)
    actor.to(device)
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    meta.update(actionable_decisions=True, skip_forced_observation=True)
    if getattr(args, "reward_profile", "legacy") != "legacy":
        meta["reward_profile"] = args.reward_profile
        meta["reward_table_sha256"] = hashlib.sha256(
            Path(__file__).with_name("normal-reward-table.json").read_bytes()
        ).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bc_json = (args.bc_json or args.bc_ckpt.with_suffix(".json")).resolve()
    if not bc_json.is_file():
        raise FileNotFoundError(f"Self-play seed policy JSON missing: {bc_json}")
    args.all_chars = meta["env_dim"] in (91, 102, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM)
    args.macro_v4 = schema == MACRO_V4_SCHEMA
    args.macro_v5 = schema == MACRO_V5_SCHEMA
    if args.p1_char is not None and args.out_tag is None:
        args.out_tag = f"generic_{args.p1_char}_ppo_macro" + ("_v3" if generic_v3 else "")
    default_tags = {
        MACRO_V5_ENV_DIM: "ppo_allchar_macro_v5",
        MACRO_V4_ENV_DIM: "ppo_allchar_macro_v4",
        102: "ppo_allchar_macro_v3",
        91: "ppo_allchar_macro_v2",
    }
    args.out_tag = args.out_tag or default_tags.get(meta["env_dim"], "ppo_macro_v1")
    args.model_stem = (
        args.out_tag
        if args.p1_char is not None or args.out_tag.startswith("youmu_")
        else f"youmu_{args.out_tag}"
    )
    pool = Opponents(args, bc_json)
    return meta, actor, critic, ref, pool


def run_training(
    args, device, stop, *, compute_lock=None, end_update=None, force_resume=False, continuing=False
):
    runtime = TrainingRuntime(compute_lock)
    token = TRAINING_RUNTIME.set(runtime)
    try:
        with training_guard():
            torch.manual_seed(args.seed)
            prepared = prepare_training(args, device)
            runtime.initialize_rng(args, device)
        return run_workers(
            args,
            device,
            stop,
            *prepared,
            end_update,
            force_resume,
            continuing,
            args.behavior_telemetry,
        )
    finally:
        TRAINING_RUNTIME.reset(token)


def run_workers(
    args,
    device,
    stop,
    meta,
    actor,
    critic,
    ref,
    pool,
    end_update,
    force_resume,
    continuing,
    behavior,
):
    worker_chars = ",".join(map(str, pool.worker_chars()))
    worker_count = args.num_envs // args.envs_per_worker
    threaded = args.worker_mode == "threads"
    processes = []
    thread_pool = grouped_host = grouped_workers = grouped_thread_pool = None
    print(f"Macro PPO on {device} with {worker_count} workers × {args.envs_per_worker}", flush=True)
    creationflags = subprocess_priority_flags(args)
    if os.name == "nt":
        creationflags |= subprocess.CREATE_NEW_PROCESS_GROUP
    stem = args.model_stem
    with TrainingMetrics(args.out_dir / f"{stem}_metrics.json") as metrics:
        try:
            worker_args = [
                str(args.envs_per_worker),
                str(meta["env_dim"]),
                str(
                    meta.get(
                        "myon_delivery_gate",
                        meta["env_dim"] in (102, MACRO_V4_ENV_DIM, MACRO_V5_ENV_DIM),
                    )
                ).lower(),
                "--chars",
                worker_chars,
                "--pipeline-telemetry",
                *(["--behavior-telemetry"] if behavior else []),
                *(["--p1-char", str(args.p1_char)] if args.p1_char is not None else []),
                *(
                    ["--macro-schema", meta["macro_schema"]]
                    if meta.get("macro_schema") in (GENERIC_MACRO_V3_SCHEMA, MACRO_V5_SCHEMA)
                    else []
                ),
            ]
            command = node_worker_command(args)

            def start_worker(arguments):
                return subprocess.Popen(
                    [*command, *arguments],
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=os.name != "nt",
                    creationflags=creationflags,
                )

            if args.grpo_ratio:
                char = 5 if args.p1_char is None else args.p1_char
                rows = json.loads(args.grpo_pool.read_bytes())["snapshots"]
                chars = {
                    char,
                    *(
                        row["opponent"]
                        for row in rows
                        if row["targetChar"] == char
                        and (args.opp_chars is None or row["opponent"] in args.opp_chars)
                    ),
                }
                grouped_args = [str(args.grpo_group_size), *worker_args[1:]]
                grouped_args[grouped_args.index("--chars") + 1] = ",".join(map(str, sorted(chars)))
                if "--behavior-telemetry" in grouped_args:
                    grouped_args.remove("--behavior-telemetry")
                if threaded:
                    options = {"grpo": True}
                    if args.grpo_pool_sha256 is not None:
                        options["verifiedSha256"] = args.grpo_pool_sha256
                    preload = [("pool", str(args.grpo_pool.resolve()), options)]
                    grouped_args = ["1", *grouped_args, "--preload", json.dumps(preload)]
                grouped_host = start_worker(grouped_args)
                grouped_thread_pool = MacroThreadPool(grouped_host, 1) if threaded else None
                grouped_workers = MacroWorkers(
                    grouped_thread_pool.workers if threaded else [grouped_host],
                    args.grpo_group_size,
                    meta["env_dim"],
                    meta["self_dim"],
                    macro_schema=meta.get("macro_schema"),
                )
            if threaded:
                worker_args = [
                    str(worker_count),
                    *worker_args,
                    "--preload",
                    json.dumps(pool.worker_resources()),
                ]
            for _ in range(1 if threaded else worker_count):
                processes.append(start_worker(worker_args))
            thread_pool = MacroThreadPool(processes[0], worker_count) if threaded else None
            endpoints = thread_pool.workers if threaded else processes
            with ThreadPoolExecutor(
                max_workers=worker_count, thread_name_prefix="macro-ipc"
            ) as readers:
                workers = MacroWorkers(
                    endpoints,
                    args.envs_per_worker,
                    meta["env_dim"],
                    meta["self_dim"],
                    behavior,
                    macro_schema=meta.get("macro_schema"),
                )
                try:
                    chosen, save_resume = train(
                        args,
                        meta,
                        actor,
                        critic,
                        ref,
                        workers,
                        device,
                        pool,
                        readers,
                        stop,
                        metrics,
                        end_update,
                        force_resume,
                        continuing,
                        grouped_workers,
                    )
                except BaseException:
                    for process in [*processes, *([grouped_host] if grouped_host else [])]:
                        if process.poll() is None:
                            process.kill()
                    raise
        finally:
            closed = [
                stop_worker(worker, POOL_CLOSE if threaded else b"\x03") for worker in processes
            ]
            if thread_pool is not None:
                thread_pool.reader.join()
            grouped_closed = grouped_host is None or stop_worker(
                grouped_host, POOL_CLOSE if threaded else b"\x03"
            )
            if grouped_thread_pool is not None:
                grouped_thread_pool.reader.join()
        report = metrics.report
        report["cleanWorkerShutdown"] = worker_count if threaded and all(closed) else sum(closed)
        if not all(closed) or not grouped_closed:
            raise RuntimeError("One or more macro environment workers failed to exit cleanly")
        if report["updates"][-1]["update"] != args.total_updates and not stop.is_set():
            metrics.sync()
            save_resume()
            return report
        with training_guard():
            final = snapshot(actor), snapshot(critic)
        try:
            write_checkpoint(args.out_dir, f"{stem}_final", meta, *final)
            write_checkpoint(args.out_dir, stem, meta, *(chosen or final))
            if args.verify_parity:
                sample = parity_sample(meta, args.parity_data)
                report["parity"] = {}
                for name, states in ((f"{stem}_final", final), (stem, chosen or final)):
                    actor.load_state_dict(states[0])
                    report["parity"][name] = verify_js(
                        actor, sample, args.out_dir / f"{name}.json", device
                    )
                    if args.rollout_infer_device == "js":
                        report["parity"][name]["binary"] = verify_js(
                            actor,
                            sample,
                            args.out_dir / f"{name}.json",
                            device,
                            pack_actor(actor, meta),
                        )
                print("JS parity", json.dumps(report["parity"]), flush=True)
            metrics.sync()
        finally:
            if save_resume:
                if args.verify_parity:
                    actor.load_state_dict(final[0])
                save_resume()
        print(
            f"Saved best and final checkpoint. Selected update {report['selectedUpdate']}. Clean workers {report['cleanWorkerShutdown']}/{worker_count}.",
            flush=True,
        )
        return report


def training_device(args):
    return torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def configure_training(args, device):
    configure_gru_precision(device)
    apply_limits(args, device)
    if device.type == "cuda" and args.rollout_infer_device == "cpu" and args.torch_threads is None:
        torch.set_num_threads(1)


@contextmanager
def training_signals(stop):
    handlers = {
        sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    args = args_for_run()
    check_gae()
    device = training_device(args)
    configure_training(args, device)
    stop = Event()
    with training_signals(stop):
        run_training(args, device, stop)


if __name__ == "__main__":
    main()
