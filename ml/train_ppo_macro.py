"""Semi-MDP recurrent PPO for Youmu's masked macro and conditional delay policy."""

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from train_bc_gru import configure_gru_precision, model_dimensions, positive_int
from lua_difficulties import DEFAULT_MIX, parse_mix
from training_throttle import add_limits, apply_limits, idle, nonnegative, subprocess_priority_flags
from train_bc_macro import (CARD_EMBED_DIM, CARD_EMBED_VOCAB, DELAYS, ENV_DIM, HAND_SLOTS, MACROS,
                            MACRO_V4_ENV_DIM, MACRO_V4_SCHEMA, MACRO_V4_SELF_DIM, ROOT, SELF_DIM,
                            MacroEncoder, MacroGRU as YoumuMacroGRUNet, macro_json_metadata, verify_js)
from train_ppo_gru import BinaryWorkerGroup, SingleFrameBatch, as_chunks, map_actions, read_exact, snapshot, write_binary

MODEL_DIR = ROOT / "output/ml-models"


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


def args_for_run():
    resume_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    resume_parser.add_argument("--resume-ckpt", type=Path)
    resume_path = resume_parser.parse_known_args()[0].resume_ckpt
    p = argparse.ArgumentParser(description=__doc__, parents=[resume_parser])
    p.add_argument("--bc-ckpt", type=Path)
    p.add_argument("--opp-char-dropout", type=probability, default=0., help="Per-training-episode opponent character masking probability")
    p.add_argument("--checkpoint-interval", type=int, default=20, help="Updates between resume checkpoints (0 disables periodic saves)")
    p.add_argument("--block-bonus", type=nonnegative, default=0., help="Reward for each of the first 30 successful melee blocks per episode")
    p.add_argument("--graze-bonus", type=nonnegative, default=0., help="Reward for each of the first 25 distinct enemy projectiles grazed per episode")
    p.add_argument("--wasted-spell-penalty", type=nonnegative, default=0.,
                   help="Cost-scaled penalty for each of the first 6 whiffed or ineffectively blocked spells per episode")
    p.add_argument("--counter-taken-penalty", type=nonnegative, default=0., help="Penalty for each of the first 5 counter-hits taken per episode")
    p.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--out-tag")
    p.add_argument("--p1-char", type=int, choices=range(20), help="Character in the generic macro BC checkpoint")
    p.add_argument("--opp-chars", type=opponent_chars, help="Comma-separated opponent character IDs")
    p.add_argument("--human-opp-models", nargs="+", type=Path, default=[], help="Character-tagged V2 frame GRU JSON policies")
    p.add_argument("--human-opp-prob", type=float, default=0., help="Probability of sampling an eligible human BC opponent on a fresh match")
    p.add_argument("--self-crush-penalty", type=nonnegative, default=0., help="Reward subtracted per Youmu guard crush, first 3 per episode")
    p.add_argument("--low-spirit-flight-penalty", type=nonnegative, default=0., help="Reward subtracted per fighting frame starting in flight (action 214) at spirit <=200, first 100 such frames per episode")
    p.add_argument("--p1-deck", help="Override Youmu's fresh-start deck with a God AI slot or 20 card IDs (CSV or JSON)")
    p.add_argument("--snapshot-pool", type=Path, help="Pressure training snapshot JSON produced by the extractor")
    p.add_argument("--snapshot-horizon", type=positive_int, default=180, help="Game frames per demonstration episode")
    p.add_argument("--snapshot-ratio", type=float, default=0., help="Probability of starting from a demonstration")
    p.add_argument("--combo-pool", type=Path, help="Compact training snapshots for the always-tech combo drill")
    p.add_argument("--combo-ratio", type=float, default=0., help="Probability of starting a combo drill")
    p.add_argument("--combo-horizon", type=positive_int, default=200, help="Maximum game frames per combo drill")
    p.add_argument("--specialist-pool", type=Path, help="Tech, low-spirit guard and whiff snapshots")
    p.add_argument("--specialist-ratio", type=float, default=0.)
    p.add_argument("--specialist-horizon", type=positive_int, default=150)
    p.add_argument("--tech-catch-bonus", type=float, default=0.)
    p.add_argument("--punish-bonus", type=float, default=0.)
    p.add_argument("--limit100-bonus", type=float, default=0., help="One-time reward for reaching 100 limit in a drill")
    p.add_argument("--combo-drop-penalty", type=float, default=0., help="Penalty when a defender recovers below 100 limit")
    p.add_argument("--sparring-ratio", type=float, default=0., help="Probability of choosing the defense specialist, independently of the reset")
    p.add_argument("--bc-aux-coef", type=float, default=0., help="Forward KL weight for the masked joint macro and delay policy")
    p.add_argument("--guard-crush-bonus", type=float, default=0., help="Reward per opposing guard crush, up to 3 per episode")
    p.add_argument("--spirit-dmg-coef", type=float, default=0., help="Reward per point of blocked spirit damage, up to 1000 per episode")
    p.add_argument("--counter-hit-bonus", type=float, default=0., help="Reward per counter-hit, up to 5 per episode")
    p.add_argument("--escape-catch-bonus", type=float, default=0., help="Reward per hit during high jump or border escape, up to 3 per episode")
    p.add_argument("--bc-json", type=Path)
    p.add_argument("--lua-difficulties", type=parse_mix, default=DEFAULT_MIX)
    p.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--infer-min-workers", type=int, default=0,
                   help="Target workers per inference batch (0 auto, 1 disables waiting)")
    p.add_argument("--infer-coalesce-ms", type=nonnegative, default=1.5,
                   help="Maximum milliseconds to wait for more step results (0 disables waiting)")
    p.add_argument("--parity-data", type=Path)
    p.add_argument("--verify-parity", action="store_true")
    for name, default in {"num_envs": 48, "envs_per_worker": 3, "rollout_steps": 256, "chunk_len": 64,
                          "total_updates": 160, "max_frames": 3600, "ppo_epochs": 4, "minibatch_chunks": 16,
                          "max_snapshots": 6, "rolling_episodes": 100}.items():
        p.add_argument("--" + name.replace("_", "-"), type=positive_int, default=default)
    p.add_argument("--snapshot-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    for name, default in {"gamma": .997, "gae_lambda": .96, "win_bonus": 10., "dmg_taken_weight": 1.2,
                          "kl_coef": .025, "kl_coef_end": .008, "ent_coef": .008, "lr": 2.5e-4,
                          "lr_end": 3e-5, "lua_prob": .80, "clip_eps": .2, "vf_coef": .5,
                          "max_grad_norm": .5, "opp_temp": .6}.items():
        p.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    p.add_argument("--device", choices=("cpu", "cuda"))
    add_limits(p, positive_int)
    p.add_argument("--rollout-sleep-ms", type=nonnegative, default=0., help="Idle milliseconds before each rollout dispatch")
    p.add_argument("--minibatch-sleep-ms", type=nonnegative, default=0., help="Idle milliseconds after each PPO optimizer minibatch")
    p.add_argument("--update-sleep", type=nonnegative, default=0., help="Idle seconds between PPO updates")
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
        p.set_defaults(**{action.dest: defaults[action.dest] for action in p._actions
                          if action.dest in defaults and action.dest != "resume_ckpt"})
    args = p.parse_args()
    if args.infer_min_workers < 0:
        p.error("--infer-min-workers must be nonnegative")
    if resume_path:
        args.resume_state = saved
    if args.bc_ckpt is None:
        args.bc_ckpt = MODEL_DIR / (f"generic_bc_char{args.p1_char}.pt" if args.p1_char not in (None, 5) else "youmu_bc_macro_v2.pt")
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
    if not (0 <= args.snapshot_ratio <= 1 and 0 <= args.sparring_ratio <= 1 and args.snapshot_horizon <= 65535):
        p.error("Invalid sparring/snapshot probability or snapshot horizon")
    if args.snapshot_ratio and not args.snapshot_pool:
        p.error("--snapshot-ratio requires --snapshot-pool")
    if not (0 <= args.combo_ratio <= 1 and 0 <= args.specialist_ratio <= 1
            and args.snapshot_ratio + args.combo_ratio + args.specialist_ratio <= 1):
        p.error("snapshot-ratio, combo-ratio and specialist-ratio must sum to at most 1")
    if args.specialist_ratio and not args.specialist_pool:
        p.error("--specialist-ratio requires --specialist-pool")
    if args.specialist_horizon > 65535 or any(not math.isfinite(v) or v < 0 for v in (args.tech_catch_bonus, args.punish_bonus)):
        p.error("Invalid specialist horizon or reward coefficients")
    if args.combo_ratio and not args.combo_pool:
        p.error("--combo-ratio requires --combo-pool")
    if args.combo_horizon > 65535 or any(not math.isfinite(v) or v < 0 for v in (args.limit100_bonus, args.combo_drop_penalty)):
        p.error("Invalid combo horizon or reward coefficients")
    args.pressure_reward = {"guardCrush": args.guard_crush_bonus, "spiritDamage": args.spirit_dmg_coef,
                            "counterHit": args.counter_hit_bonus, "escapeCatch": args.escape_catch_bonus,
                            "graze": args.graze_bonus, "wastedSpell": args.wasted_spell_penalty}
    if args.block_bonus:
        args.pressure_reward["block"] = args.block_bonus
    if args.counter_taken_penalty:
        args.pressure_reward["counterTaken"] = args.counter_taken_penalty
    if any(not math.isfinite(v) or v < 0 for v in (*args.pressure_reward.values(), args.bc_aux_coef)):
        p.error("Pressure and BC auxiliary coefficients must be finite and nonnegative")
    return args


class MacroWorkers(BinaryWorkerGroup):
    def __init__(self, workers, envs_per_worker, env_dim, self_dim=SELF_DIM):
        super().__init__(workers, envs_per_worker, self_dim, env_dim)
        self.env_dim = env_dim
        k = envs_per_worker
        fields = [
            ("self", "<f4", (k, self_dim)), ("env", "<f4", (k, env_dim)),
            ("selfAct", "<i4", (k,)), ("oppAct", "<i4", (k,)), ("reward", "<f4", (k,)),
            ("dt", "<u2", (k,)), ("done", "u1", (k,)), ("isCancel", "u1", (k,)),
            ("macroMask", "u1", (k, MACROS)), ("delayMask", "u1", (k, MACROS)),
        ]
        n = len(workers) * k
        self.obs_keys += ("macroMask", "delayMask", "isCancel")
        self.observations += (np.empty((n, MACROS), np.uint8), np.empty((n, MACROS), np.uint8), np.empty(n, np.uint8))
        if env_dim == MACRO_V4_ENV_DIM:
            for key in ("selfCards", "oppCards"):
                fields.append((key, "<u2", (k, HAND_SLOTS)))
                self.obs_keys += (key,)
                self.observations += (np.empty((n, HAND_SLOTS), np.uint16),)
        self.body_dtype = np.dtype(fields)
        self.dt = np.zeros(n, dtype=np.uint16)

    def receive(self, worker):
        tag = {91: b"MCV2", 102: b"MCV3", MACRO_V4_ENV_DIM: b"MCV4"}.get(self.env_dim)
        if tag and read_exact(worker.stdout, 4) != tag:
            raise ValueError("Worker macro schema mismatch")
        return super().receive(worker)

    def recv_step(self, workers):
        episodes = []
        ms = 0.
        k = self.envs_per_worker
        for i in range(workers.start, workers.stop):
            body, metadata, js_ms = self.receive(self.workers[i])
            selected = slice(i * k, (i + 1) * k)
            for dest, key in zip(self.observations, self.obs_keys):
                dest[selected] = body[key]
            self.rewards[selected] = body["reward"]
            self.dones[selected] = body["done"]
            self.dt[selected] = body["dt"]
            episodes.extend((i * k + item.pop("envIndex"), item) for item in metadata)
            ms += js_ms
        return episodes, ms


class MacroFrameBatch(SingleFrameBatch):
    def __init__(self, checkpoint, num_envs, pin_memory=False):
        super().__init__({**checkpoint, "use_action_mask": False}, num_envs, pin_memory)
        self.hands = ()
        if checkpoint.get("feature_version") == 4:
            cards = tuple(torch.empty((num_envs, HAND_SLOTS), dtype=torch.int32, pin_memory=pin_memory)
                          for _ in range(2))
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
        self.device = tuple(torch.empty_like(t, device=device) for t in self.source) if self.pinned else self.source
        self.macro_array, self.delay_array, self.index_array, self.terminal_array, self.command_array = (
            t.numpy() for t in (self.masks, self.delays, self.indices, self.terminals, self.commands))

    def to_device(self, size):
        slices = tuple(t[:size] for t in self.device)
        if self.pinned:
            for target, source in zip(slices, self.source):
                target.copy_(source[:size], non_blocking=True)
        return slices


def stop_worker(worker):
    normal_exit = False
    try:
        if worker.poll() is None:
            write_binary(worker, b"\x03")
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


class CriticMacroGRUNet(MacroEncoder):
    def __init__(self, *dims, feature_version=2):
        super().__init__(*dims, feature_version=feature_version)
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


def bc_forward_kl(actor, ref, active, frozen, macro_log, ref_macro, durations, shifts):
    # KL(ref || actor) of the joint policy. Singleton delay supports contribute zero.
    macro_kl = (ref_macro.exp() * (ref_macro - macro_log)).sum(-1)
    batch, step, macro = (durations.bitwise_and(durations - 1) != 0).nonzero(as_tuple=True)
    legal = ((durations[batch, step, macro, None] >> shifts) & 1).bool()
    log_p = masked_log_probs(delay_logits(actor, active[batch, step], macro), legal)
    with torch.no_grad():
        log_q = masked_log_probs(delay_logits(ref, frozen[batch, step], macro), legal)
    delay_kl = (log_q.exp() * (log_q - log_p)).sum(-1)
    return macro_kl.mean() + (ref_macro[batch, step, macro].exp() * delay_kl).sum() / macro_kl.numel()


def semi_mdp_gae(reward, dt, done, values, next_value, gamma, lam):
    """Rewards already include within-step discounting from the engine worker."""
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
    r = np.array([[2.], [3.]], np.float32)
    dt = np.array([[2], [4]], np.uint16)
    done = np.array([[False], [True]])
    values = np.array([[1.], [0.5]], np.float32)
    a = semi_mdp_gae(r, dt, done, values, np.array([99.], np.float32), .9, .8)
    np.testing.assert_allclose(a[:, 0], [2 + .9**2 * .5 - 1 + (.9 * .8)**2 * 2.5, 2.5], rtol=1e-6)


class Opponents:
    def __init__(self, args, bc_path):
        self.args = args
        self.names, self.weights = zip(*args.lua_difficulties)
        self.bc_path = bc_path
        self.v4 = getattr(args, "macro_v4", False)
        self.anchor_chars = {}
        if self.v4 or getattr(args, "p1_char", None) is not None:
            self.anchor_chars = {path: json.loads(path.read_bytes()).get("charId", 5) for path in args.anchor_models}
        self.snapshots = deque()
        self.allowed = args.opp_chars or (tuple(range(20)) if args.all_chars and args.p1_char is None else (5,))
        self.humans = []
        for path in args.human_opp_models:
            model = json.loads(path.read_bytes())
            char = model.get("charId")
            layout = (model.get("arch"), model.get("featureVersion"), model.get("selfDim"), model.get("envDim"), model.get("delay"))
            generic = layout == ("gru_macro", 2, 77, 91, 0) and model.get("macroMode") == "generic"
            if (not generic and layout != ("gru", 2, 61, 71, 0)) or type(char) is not int or char not in range(20):
                raise ValueError(f"Invalid human BC model: {path}")
            if char in self.allowed:
                self.humans.append((char, path.resolve()))
        if args.human_opp_prob and not self.humans:
            raise ValueError("No human BC models match --opp-chars")
        if not args.all_chars and self.allowed != (5,):
            raise ValueError("Mirror macro checkpoints support only opponent 5")
        self.snapshot_chars = ()
        if args.snapshot_ratio:
            descriptors = json.loads(args.snapshot_pool.read_bytes())["snapshots"]
            present = {row["opponent"] for row in descriptors}
            self.snapshot_chars = tuple(c for c in self.allowed if c in present)
            if not self.snapshot_chars:
                raise ValueError("Snapshot pool contains no requested opponents")

    def choose(self, seed, demonstration=False):
        rng = random.Random((self.args.seed << 32) ^ seed ^ 0x123)
        chars = self.snapshot_chars if demonstration else self.allowed
        if not demonstration and self.args.human_opp_prob and rng.random() < self.args.human_opp_prob:
            char, path = rng.choice(self.humans)
            return {"type": "neural", "pool": "human-bc", "oppCharId": char, "modelPath": str(path),
                    "temp": self.args.opp_temp, "btnTemp": self.args.opp_temp}
        if self.args.sparring_ratio and rng.random() < self.args.sparring_ratio:
            return {"type": "defense-sparring", "oppCharId": rng.choice(chars)}
        own_char = getattr(self.args, "p1_char", None)
        league = list(self.snapshots) or [self.bc_path]
        if own_char is not None or self.v4:
            learner_char = 5 if self.v4 else own_char
            eligible = [(p, self.anchor_chars[p]) for p in self.args.anchor_models if self.anchor_chars[p] in chars]
            if learner_char in chars:
                eligible.extend((p, learner_char) for p in league)
            if rng.random() >= self.args.lua_prob and eligible:
                path, char = rng.choice(eligible)
                return {"type": "neural", "pool": "anchor" if path in self.anchor_chars else "selfplay",
                        "modelPath": str(path), "oppCharId": char, "name": path.stem, "temp": self.args.opp_temp}
            char = rng.choice(chars)
            if char == 5 and not self.v4:
                return {"type": "lua", "oppCharId": char, "difficulty": rng.choices(self.names, self.weights)[0]}
            return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}
        if rng.random() < self.args.lua_prob or 5 not in chars:
            if self.args.all_chars:
                char = rng.choice(chars)
                return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}
            return {"type": "lua", "difficulty": rng.choices(self.names, self.weights)[0]}
        path = rng.choice(league + self.args.anchor_models)
        return {"type": "neural", "pool": "anchor" if path in self.args.anchor_models else "selfplay", "modelPath": str(path), "name": path.stem, "temp": self.args.opp_temp}

    def add(self, path):
        self.snapshots.append(path)
        if len(self.snapshots) > self.args.max_snapshots:
            oldest = self.snapshots.popleft()
            if oldest.parent.resolve() == path.parent.resolve():
                oldest.unlink()


def episode_config(args, pool, seed, env_dim):
    draw = random.Random(seed ^ 0x5743).random()
    options = {}
    if args.opp_char_dropout > 0:
        options["maskOppChar"] = random.Random(seed ^ 0x4F4344).random() < args.opp_char_dropout
    if draw < args.snapshot_ratio:
        opponent = pool.choose(seed, demonstration=True)
        options.update(snapshotPool=str(args.snapshot_pool.resolve()), snapshotHorizon=args.snapshot_horizon)
    elif draw < args.snapshot_ratio + args.combo_ratio:
        opponent = {"type": "always-tech"}
        options.update(comboPool=str(args.combo_pool.resolve()), comboHorizon=args.combo_horizon,
                       limit100Bonus=args.limit100_bonus, comboDropPenalty=args.combo_drop_penalty)
    elif draw < args.snapshot_ratio + args.combo_ratio + args.specialist_ratio:
        opponent = {"type": "specialist"}
        options.update(specialistPool=str(args.specialist_pool.resolve()), specialistHorizon=args.specialist_horizon,
                       techCatchBonus=args.tech_catch_bonus, punishBonus=args.punish_bonus)
    else:
        opponent = pool.choose(seed)
        if args.all_chars and args.p1_char is None:
            rng = random.Random(seed)
            p1_slot = rng.randrange(4)
            if env_dim not in (102, MACRO_V4_ENV_DIM):
                options["p1DeckId"] = p1_slot
            if opponent.get("pool") != "human-bc" and (env_dim not in (102, MACRO_V4_ENV_DIM) or opponent["type"] != "neural"):
                options["p2DeckId"] = rng.randrange(5 if opponent.get("oppCharId") in (6, 18) else 4)
        if args.p1_deck is not None:
            options["p1Deck"] = args.p1_deck
    options["pressureReward"] = args.pressure_reward
    if args.self_crush_penalty or args.low_spirit_flight_penalty:
        options.update(selfCrushPenalty=args.self_crush_penalty, lowSpiritFlightPenalty=args.low_spirit_flight_penalty)
    return {**options, "oppChars": pool.allowed, "seed": seed, "gamma": args.gamma, "maxFrames": args.max_frames,
            "winBonus": args.win_bonus, "dmgTakenWeight": args.dmg_taken_weight, "opponent": opponent}


def json_atomic(path, payload, compact=False):
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, separators=(",", ":") if compact else None,
                  indent=None if compact else 2)
    partial.replace(path)


def export_policy(checkpoint, state, path):
    metadata = {**macro_json_metadata(checkpoint, path.stem), "holdCadence": 4,
                "actionableDecisions": True, "skipForcedObservation": True}
    json_atomic(path, {**metadata, "weights": {key: value.cpu().numpy().tolist() for key, value in state.items()}}, True)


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


def optimize(args, actor, critic, ref, optimizer, params, obs, macro_masks, delay_masks, actions, old_lp,
             advantage, target, prev_done, actor_initial, critic_initial, ref_output, shifts, kl_coef):
    def chunks(x):
        return as_chunks(x, args.chunk_len)

    obs = tuple(chunks(x) for x in obs)
    macro_masks, delay_masks, actions, old_lp, advantage, target, prev_done, ref_output = map(
        chunks, (macro_masks, delay_masks, actions, old_lp, advantage, target, prev_done, ref_output))
    actor_initial, critic_initial = actor_initial.flatten(0, 1), critic_initial.flatten(0, 1)
    totals = advantage.new_zeros(6)
    for _ in range(args.ppo_epochs):
        for ids in torch.randperm(len(advantage), device=advantage.device).split(args.minibatch_chunks):
            sequence = tuple(x[ids] for x in obs)
            resets = prev_done[ids]
            active, _ = actor.encode_observations(sequence, actor_initial[ids].unsqueeze(0), resets)
            v, _ = critic(sequence, critic_initial[ids].unsqueeze(0), resets)
            macro, delay = actions[ids].unbind(-1)
            masks, durations = macro_masks[ids], delay_masks[ids]
            macro_log = masked_log_probs(actor.macro_head(active), masks)
            delay_log, multi = conditioned(actor, active, macro, durations, shifts)
            with torch.no_grad():
                frozen = ref_output[ids]
                ref_macro = masked_log_probs(ref.macro_head(frozen), masks)
                ref_delay, _ = conditioned(ref, frozen, macro, durations, shifts)
            lp = gather(macro_log, macro) + multi * gather(delay_log, delay)
            ratio = (lp - old_lp[ids]).exp()
            adv = advantage[ids]
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * adv).mean()
            value_loss = (v - target[ids]).square().mean()
            macro_p, delay_p = macro_log.exp(), delay_log.exp()
            entropy = (-(macro_p * macro_log).sum(-1) - multi * (delay_p * delay_log).sum(-1)).mean()
            kl = ((macro_p * (macro_log - ref_macro)).sum(-1) + multi * (delay_p * (delay_log - ref_delay)).sum(-1)).mean()
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy + kl_coef * kl
            aux = kl.new_zeros(())
            if args.bc_aux_coef:
                aux = bc_forward_kl(actor, ref, active, frozen, macro_log, ref_macro, durations, shifts)
                loss = loss + args.bc_aux_coef * aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            idle(getattr(args, "minibatch_sleep_ms", 0.) / 1000, advantage.device)
            clipped = ((ratio.detach() - 1).abs() > args.clip_eps).float().mean()
            totals += torch.stack((policy_loss, value_loss, entropy, kl, clipped, aux)).detach() * len(ids)
    return (totals / (len(advantage) * args.ppo_epochs)).tolist()


def average(episodes, field):
    return float(sum(x[field] for x in episodes)) / len(episodes) if episodes else None


def win_rate(episodes):
    return sum(x["winner"] == "neural_p1" for x in episodes) / len(episodes) if episodes else None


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


def collect_rollout(args, actor, workers, readers, staging, obs, masks, delay_masks, actions, old_lp,
                    actor_h, initial, rewards, dt, done, prev_done, last_done, shifts, restart, timings):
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
    total_js = 0.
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
            episodes, js_ms = future.result()
            t, es = depth[w], slice(w * k, (w + 1) * k)
            rewards[t, es], dt[t, es], done[t, es] = workers.rewards[es], workers.dt[es], workers.dones[es]
            total_js += js_ms
            last_done[es] = done[t, es]
            depth[w] += 1
            if episodes:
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
                staging.batch.load(workers.observations, es, packed)
                staging.macro_array[packed] = workers.observations[4][es]
                staging.delay_array[packed] = workers.observations[5][es]
                staging.index_array[packed, 0] = depth[w]
                staging.index_array[packed, 1] = env_ids[w]
                staging.terminal_array[packed] = last_done[es]
                prev_done[depth[w], es] = last_done[es]
            timings["pack"] += time.perf_counter() - mark
            mark = time.perf_counter()
            *frames, macro_mask, delay_mask, indices, terminals = staging.to_device(size)
            index = indices.unbind(dim=1)
            gpu_env = index[1]
            hidden = actor_h.index_select(1, gpu_env)
            # Reset immediately before the next observation, including across updates.
            hidden.masked_fill_(terminals.view(1, -1, 1), 0)
            for i, w in enumerate(group):
                t = depth[w]
                if t % args.chunk_len == 0:
                    initial[t // args.chunk_len, w * k:(w + 1) * k].copy_(hidden[0, i * k:(i + 1) * k])
            sequence = tuple(x.unsqueeze(1) for x in frames)
            z, h = actor.encode_observations(sequence, hidden)
            actor_h.index_copy_(1, gpu_env, h)
            z = z[:, 0]
            macro_log = masked_log_probs(actor.macro_head(z), macro_mask)
            macro = torch.multinomial(macro_log.exp(), 1).squeeze(-1)
            delay_log, multi = conditioned(actor, z, macro, delay_mask, shifts)
            delay = torch.multinomial(delay_log.exp(), 1).squeeze(-1)
            selected = torch.stack((macro, delay), dim=-1)
            for destination, source in zip(obs, frames):
                destination[index] = source
            masks[index] = macro_mask
            delay_masks[index] = delay_mask
            actions[index] = selected
            old_lp[index] = gather(macro_log, macro) + multi * gather(delay_log, delay)
            staging.commands[:size].copy_(selected.to(torch.uint8), non_blocking=staging.pinned)
            if staging.pinned:
                torch.cuda.current_stream(device).synchronize()
            infer_calls += 1
            timings["inference"] += time.perf_counter() - mark
            if dispatch_sleep:
                time.sleep(dispatch_sleep)
            mark = time.perf_counter()
            for i, w in enumerate(group):
                ws = slice(w, w + 1)
                workers.send_step(ws, staging.command_array[i * k:(i + 1) * k])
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
                    if (not coalesce or len(ready) >= target
                            or not any(not resetting for _, resetting in pending.values())):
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
    return [item for _, _, item in sorted(completed, key=lambda row: row[:2])], total_js, infer_calls


def train(args, meta, actor, critic, ref, workers, device, pool, readers, stop):
    n, horizon, chunk = args.num_envs, args.rollout_steps, args.chunk_len
    staging = RolloutStaging(meta, n, device)
    batch = staging.batch
    obs = tuple(torch.empty((horizon, *x.shape), dtype=x.dtype, device=device) for x in batch.tensors)
    masks = torch.empty((horizon, n, MACROS), dtype=torch.bool, device=device)
    delay_masks = torch.empty_like(masks, dtype=torch.uint8)
    actions = torch.empty((horizon, n, 2), dtype=torch.long, device=device)
    old_lp = torch.empty((horizon, n), device=device)
    rewards = np.empty((horizon, n), np.float32)
    dt = np.empty((horizon, n), np.uint16)
    done = np.empty((horizon, n), bool)
    prev_done = np.empty_like(done)
    last_done = np.zeros(n, bool)
    hidden_shape = (1, n, actor.gru.hidden_size)
    actor_h, critic_h, ref_h = (torch.zeros(hidden_shape, device=device) for _ in range(3))
    actor_initial = torch.empty((horizon // chunk, n, hidden_shape[-1]), device=device)
    shifts = torch.arange(len(DELAYS), device=device)
    params = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)
    recent, lua, neural = (deque(maxlen=args.rolling_episodes) for _ in range(3))
    combo = deque(maxlen=args.rolling_episodes)
    per_difficulty = {name: deque(maxlen=args.rolling_episodes) for name, _ in args.lua_difficulties}
    drill_opponents = ("defense-sparring", "always-tech", "tech_reactive", "iron_turtle", "remilia_22b")
    record_counts = {name: 0 for name in (*per_difficulty, "neural", *drill_opponents)}
    resets_by_env = np.zeros(n, np.int64)
    selected_update, best_state, best_score = 0, None, (-1., -math.inf)
    updates = []
    start_update = 1
    windows = {"recent": recent, "lua": lua, "neural": neural, "combo": combo, **per_difficulty}
    elapsed_before = 0.
    stem = args.model_stem
    pool_dir = args.out_dir / f"{stem}_pool"
    resume_output = args.out_dir / f"{stem}_resume.pt"
    forked = args.resume_ckpt and resume_output.resolve() != args.resume_ckpt.resolve()
    if args.resume_ckpt:
        saved = vars(args).pop("resume_state")
        if saved["meta"].keys() != meta.keys() or any(not np.array_equal(meta[k], saved["meta"][k]) for k in meta):
            raise ValueError("Resume metadata differs from the BC checkpoint")
        start_update = saved["update"] + 1
        if start_update > args.total_updates:
            raise ValueError("Set --updates above the last completed update")
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])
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
        for key, window in windows.items():
            window.extend(saved["windows"].get(key, []))
        original_stem = saved["args"].get("model_stem", args.resume_ckpt.stem.removesuffix("_resume"))
        original_dir = Path(saved["args"].get("out_dir", args.resume_ckpt.parent)) / f"{original_stem}_pool"
        for name in saved.get("pool_snapshots", [])[-args.max_snapshots:]:
            path = original_dir / name
            if not path.is_file() and not Path(name).is_absolute():
                path = args.resume_ckpt.parent / f"{original_stem}_pool" / name
            if path.is_file():
                pool.snapshots.append(path)
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        elapsed_before = saved["elapsed_seconds"]
        del saved

    def config(index):
        seed = int(args.seed + index + resets_by_env[index] * n)
        resets_by_env[index] += 1
        return episode_config(args, pool, seed, meta["env_dim"])

    initial_configs = iter(config(i) for i in range(n))
    workers.reset(range(n), lambda: next(initial_configs))
    worker_count = len(workers.workers)
    timed_waits = args.rollout_sleep_ms > 0 or (
        args.pipeline and args.infer_coalesce_ms > 0 and rollout_inference_target(args, worker_count) > 1)
    run_start = time.perf_counter()
    def save_resume():
        partial = resume_output.with_suffix(".pt.partial")
        snapshots = [p.name if p.parent.resolve() == pool_dir.resolve() else str(p.resolve())
                     for p in pool.snapshots]
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), optimizer=optimizer.state_dict(),
                        update=update, selected_update=report["selectedUpdate"], best_score=best_score,
                        best_state=best_state or (actor.state_dict(), critic.state_dict()),
                        updates=updates, resets_by_env=resets_by_env.tolist(), record_counts=record_counts,
                        windows={k: list(v) for k, v in windows.items()}, elapsed_seconds=report["elapsedSeconds"],
                        pool_snapshots=snapshots, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        meta=meta, args=json.loads(json.dumps(vars(args), default=lambda path: str(path.resolve())))), partial)
        partial.replace(resume_output)

    for update in range(start_update, args.total_updates + 1):
        start = time.perf_counter()
        timings = dict.fromkeys(("pack", "inference", "send", "receive", "reset", "ppo", "other", "resetWorker"), 0.)
        fraction = (update - 1) / max(1, args.total_updates - 1)
        lr = args.lr + (args.lr_end - args.lr) * fraction
        kl_coef = args.kl_coef + (args.kl_coef_end - args.kl_coef) * fraction
        for group in optimizer.param_groups:
            group["lr"] = lr

        with torch.no_grad():
            with rollout_timer(timed_waits):
                completed, total_js_ms, infer_calls = collect_rollout(
                    args, actor, workers, readers, staging, obs, masks, delay_masks,
                    actions, old_lp, actor_h, actor_initial, rewards, dt, done, prev_done, last_done, shifts, config, timings)
            mark = time.perf_counter()
            resets = torch.from_numpy(prev_done).to(device)
            values, reference, critic_initial, critic_h, ref_h = recurrent_pass(
                critic, ref, obs, resets, critic_h, ref_h, chunk)
            if update == 1 and not args.resume_ckpt:
                chosen_macro, chosen_delay = actions.unbind(-1)
                ref_logits = masked_log_probs(ref.macro_head(reference), masks)
                ref_delay_logits, multiple = conditioned(ref, reference, chosen_macro, delay_masks, shifts)
                reference_lp = gather(ref_logits, chosen_macro) + multiple * gather(ref_delay_logits, chosen_delay)
                error = (reference_lp - old_lp).abs().max().item()
                if not np.isfinite(error) or error > 1e-4:
                    raise RuntimeError(f"Initial online vs recurrent log-probability mismatch: {error}")
                print(f"Initial masked joint log-probability parity: {error:.3g}", flush=True)
            terminal = torch.from_numpy(last_done).to(device).view(1, -1, 1)
            critic_h.masked_fill_(terminal, 0)
            ref_h.masked_fill_(terminal, 0)
            batch.load(workers.observations)
            bootstrap, _ = critic(tuple(x.to(device).unsqueeze(1) for x in batch.tensors), critic_h)
            raw_adv = semi_mdp_gae(rewards, dt, done, values.cpu().numpy(), bootstrap[:, 0].cpu().numpy(),
                                   args.gamma, args.gae_lambda)
            if not np.isfinite(raw_adv).all() or not np.isfinite(rewards).all() or not np.all(dt):
                raise RuntimeError("Nonfinite Semi-MDP rollout or zero duration")
            advantage = torch.from_numpy(raw_adv).to(device)
            target = advantage + values
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
            timings["inference"] += time.perf_counter() - mark

        for item in completed:
            recent.append(item)
            if item["opponentType"] == "lua":
                if not item.get("snapshot"):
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
        if len(lua) >= min(20, args.rolling_episodes):
            score = lua_win, average(lua, "dmgDealt") - average(lua, "dmgTaken")
            if score > best_score:
                best_score, selected_update = score, update - 1
                best_state = snapshot(actor), snapshot(critic)

        mark = time.perf_counter()
        policy_loss, value_loss, entropy, kl, clip, aux = optimize(
            args, actor, critic, ref, optimizer, params, obs, masks, delay_masks, actions, old_lp,
            advantage, target, resets, actor_initial, critic_initial, reference, shifts, kl_coef)
        timings["ppo"] = time.perf_counter() - mark
        if args.snapshot_interval and update % args.snapshot_interval == 0:
            path = pool_dir / f"snap_u{update:04d}.json"
            path.parent.mkdir(exist_ok=True)
            export_policy(meta, snapshot(actor), path)
            pool.add(path)
        elapsed = time.perf_counter() - start
        mean_reset_worker = timings.pop("resetWorker") / worker_count
        timings["other"] = max(0, elapsed - sum(timings.values()))
        frames = int(dt.sum())
        stats = {"update": update, "completedEpisodes": len(completed), "rollingEpisodes": len(recent),
                 "winRate": win_rate(completed), "avgReward": average(completed, "reward"),
                 "avgDmgDealt": average(completed, "dmgDealt"), "avgDmgTaken": average(completed, "dmgTaken"),
                 "rollingWinRate": win_rate(recent), "rollingAvgReward": average(recent, "reward"),
                 "rollingAvgDmgDealt": average(recent, "dmgDealt"), "rollingAvgDmgTaken": average(recent, "dmgTaken"),
                 "rollingLuaWinRate": lua_win, "rollingLuaAvgReward": average(lua, "reward"),
                 "rollingPoolWinRate": win_rate(neural), "rollingPoolAvgReward": average(neural, "reward"),
                 "rollingLuaDifficultyWinRate": {d: win_rate(window) for d, window in per_difficulty.items()},
                 "rollingLuaDifficultyEpisodes": {d: len(window) for d, window in per_difficulty.items()},
                 "totalOpponentEpisodes": record_counts.copy(), "poolSize": len(pool.snapshots),
                 "policyLoss": policy_loss, "valueLoss": value_loss, "clipFrac": clip, "kl": kl, "entropy": entropy,
                 "bcForwardKl": aux, "snapshotEpisodes": sum(bool(i.get("snapshot")) and not (i.get("comboEpisode") or i.get("specialistEpisode")) for i in completed),
                 "specialistEpisodes": sum(bool(i.get("specialistEpisode")) for i in completed),
                 "techCatches": sum(i.get("techCatches", 0) for i in completed),
                 "cleanPunishes": sum(i.get("cleanPunishes", 0) for i in completed),
                 "comboEpisodes": sum(bool(i.get("comboEpisode")) for i in completed),
                 "rollingComboEpisodes": len(combo), "rollingComboLimit100Rate": average(combo, "comboLimit100"),
                 "luaWarnings": sum(i["luaWarnings"] for i in completed),
                 "pressureEvents": {key: sum(i.get("pressureEvents", {}).get(key, 0) for i in completed)
                                    for key in args.pressure_reward},
                 "lr": lr, "klCoef": kl_coef, "fps": horizon * n / elapsed, "macroStepsPerSec": horizon * n / elapsed,
                 "macroSteps": horizon * n, "gameFrames": frames, "gameFps": frames / elapsed, "meanDt": frames / (horizon * n),
                 "rolloutMeanStepReward": float(rewards.mean()), "updateSec": elapsed,
                 "rolloutInferSec": timings["inference"] + timings["pack"],
                 "rolloutInferCalls": infer_calls, "rolloutInferMeanBatch": horizon * n / infer_calls,
                 "rolloutEnvSec": timings["send"] + timings["receive"],
                 "rolloutJsSimSec": total_js_ms / (1000 * worker_count),
                 "resetWorkerMeanSec": mean_reset_worker,
                 "rolloutResetSec": timings["reset"], "ppoUpdateSec": timings["ppo"], "otherSec": timings["other"],
                 "timingBreakdown": timings}
        for field, keys in [("pool", ("lua", "anchor", "selfplay", *drill_opponents)), ("oppCharId", range(20))]:
            breakdown = {}
            if field == "pool" and args.human_opp_prob:
                keys = (*keys, "human-bc")
            for key in keys:
                matches = [item for item in recent if item[field] == key]
                breakdown[key] = {"episodes": len(matches), "winRate": win_rate(matches),
                                  "distinctMacros": len({m for item in matches for m in item["actions"]})}
            stats[field] = breakdown
        updates.append(stats)
        report = {"arch": "gru_macro", "tag": args.out_tag, "pipeline": args.pipeline, "gamma": args.gamma,
                  "gaeLambda": args.gae_lambda, "numEnvs": n, "rolloutSteps": horizon, "luaProb": args.lua_prob,
                  "envDim": meta["env_dim"], "anchorModels": [str(path) for path in args.anchor_models],
                  "p1Deck": args.p1_deck,
                  "humanOppProb": args.human_opp_prob, "humanOppModels": [str(p) for p in args.human_opp_models],
                  "selfCrushPenalty": args.self_crush_penalty, "lowSpiritFlightPenalty": args.low_spirit_flight_penalty,
                  "oppChars": pool.allowed, "bcAuxCoef": args.bc_aux_coef, "pressureReward": args.pressure_reward,
                  "sparringRatio": args.sparring_ratio, "snapshotRatio": args.snapshot_ratio,
                  "snapshotPool": str(args.snapshot_pool) if args.snapshot_pool else None, "snapshotHorizon": args.snapshot_horizon,
                  "comboRatio": args.combo_ratio, "comboPool": str(args.combo_pool) if args.combo_pool else None,
                  "specialistRatio": args.specialist_ratio, "specialistPool": str(args.specialist_pool) if args.specialist_pool else None,
                  "specialistHorizon": args.specialist_horizon, "techCatchBonus": args.tech_catch_bonus, "punishBonus": args.punish_bonus,
                  "comboHorizon": args.combo_horizon, "limit100Bonus": args.limit100_bonus, "comboDropPenalty": args.combo_drop_penalty,
                  "luaDifficulties": dict(args.lua_difficulties), "selectedUpdate": selected_update if best_state else update,
                  "elapsedSeconds": elapsed_before + time.perf_counter() - run_start, "updates": updates}
        json_atomic(args.out_dir / f"{stem}_metrics.json", report)
        print(json.dumps(stats, allow_nan=False), flush=True)
        periodic = args.checkpoint_interval and update % args.checkpoint_interval == 0
        save_now = periodic or (forked and update == args.total_updates)
        if save_now:
            save_resume()
        if update < args.total_updates and args.update_sleep:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            stop.wait(args.update_sleep)
        if stop.is_set():
            if not save_now:
                save_resume()
            break
        if update == 3:
            eta = sum(row["updateSec"] for row in updates) / 3 * args.total_updates / 60
            print(f"Projected full run from updates 1–3: {eta:.1f} min", flush=True)
    return best_state, report


def parity_sample(meta, folder=None):
    self_dim = meta["self_dim"]
    env_dim = meta["env_dim"]
    if meta.get("macro_mode") == "generic" and folder is None:
        folder = ROOT / "output/ml-data" / f'generic-macro-{meta["char_id"]}'
    default_folders = {MACRO_V4_ENV_DIM: MACRO_V4_SCHEMA, 102: "youmu-allchar-macro-v3", 91: "youmu-allchar-macro-v1"}
    folder = folder or ROOT / "output/ml-data" / default_folders.get(env_dim, "youmu-mirror-macro-v2")
    own = np.fromfile(folder / "self.f32", dtype="<f4", count=64 * self_dim).reshape(-1, self_dim)
    env = np.fromfile(folder / "env.f32", dtype="<f4", count=64 * env_dim).reshape(-1, env_dim)
    acts = np.fromfile(folder / "acts.i16", dtype="<i2", count=128).reshape(-1, 2)
    macro = np.arange(len(own), dtype=np.int64) % MACROS
    cards = ()
    if meta.get("feature_version") == 4:
        cards = tuple(np.fromfile(folder / f"{side}_card_ids.bin", dtype="<u2", count=len(own) * HAND_SLOTS)
                      .astype(np.int32).reshape(len(own), HAND_SLOTS) for side in ("self", "opp"))
    return SimpleNamespace(metadata=meta, parity_sample=(own, env, acts, macro, *cards))


def main():
    args = args_for_run()
    check_gae()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    configure_gru_precision(device)
    apply_limits(args, device)
    ckpt = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    if ckpt.get("macro_mode") == "generic":
        char = ckpt.get("char_id")
        if type(char) is not int or char not in range(20) or args.p1_char not in (None, char) or ckpt["env_dim"] != 91:
            raise ValueError("Generic checkpoint does not match --p1-char or V2 observation width")
        args.p1_char = char
    elif args.p1_char not in (None, 5):
        raise ValueError("Choose a matching generic BC checkpoint for --p1-char")
    else:
        args.p1_char = None
    widths = (ckpt["self_dim"], ckpt["env_dim"])
    supported_widths = ((SELF_DIM, ENV_DIM), (SELF_DIM, 91), (100, 102), (MACRO_V4_SELF_DIM, MACRO_V4_ENV_DIM))
    if ckpt.get("arch") != "gru_macro" or widths not in supported_widths or ckpt["delay_buckets"] != DELAYS:
        raise ValueError("Expected a supported Macro BC checkpoint with standard delay buckets")
    if (ckpt["env_dim"] == 102) != (ckpt.get("macro_schema") == "youmu-allchar-macro-v3"):
        raise ValueError("Macro V3 schema and observation widths disagree")
    v4 = ckpt.get("macro_schema") == MACRO_V4_SCHEMA
    feature_version = ckpt.get("feature_version", 2)
    if (ckpt["env_dim"] == MACRO_V4_ENV_DIM) != v4 or (feature_version == 4) != v4:
        raise ValueError("Macro V4 schema and observation widths disagree")
    if v4 and (ckpt.get("card_vocab_size"), ckpt.get("hand_slots"), ckpt.get("card_embed_dim")) != (
            CARD_EMBED_VOCAB, HAND_SLOTS, CARD_EMBED_DIM):
        raise ValueError("Invalid Macro V4 checkpoint card metadata")
    actor = YoumuMacroGRUNet(*model_dimensions(ckpt), feature_version=feature_version)
    actor.load_state_dict(ckpt["model_state"])
    ref = deepcopy(actor).to(device).eval().requires_grad_(False)
    critic = CriticMacroGRUNet(*model_dimensions(ckpt), feature_version=feature_version).to(device)
    critic.load_state_dict({k: v for k, v in actor.state_dict().items() if k in critic.state_dict()}, strict=False)
    nn.init.zeros_(critic.value_head.weight)
    nn.init.zeros_(critic.value_head.bias)
    actor.to(device)
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    meta.update(actionable_decisions=True, skip_forced_observation=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bc_json = (args.bc_json or args.bc_ckpt.with_suffix(".json")).resolve()
    if not bc_json.is_file():
        raise FileNotFoundError(f"Self-play seed policy JSON missing: {bc_json}")
    args.all_chars = meta["env_dim"] in (91, 102, MACRO_V4_ENV_DIM)
    args.macro_v4 = v4
    if args.p1_char is not None and args.out_tag is None:
        args.out_tag = f"generic_{args.p1_char}_ppo_macro"
    default_tags = {MACRO_V4_ENV_DIM: "ppo_allchar_macro_v4", 102: "ppo_allchar_macro_v3", 91: "ppo_allchar_macro_v2"}
    args.out_tag = args.out_tag or default_tags.get(meta["env_dim"], "ppo_macro_v1")
    args.model_stem = args.out_tag if args.p1_char is not None or args.out_tag.startswith("youmu_") else f"youmu_{args.out_tag}"
    pool = Opponents(args, bc_json)
    worker_count = args.num_envs // args.envs_per_worker
    processes = []
    stop = Event()
    handlers = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    print(f"Macro PPO on {device} with {worker_count} workers × {args.envs_per_worker}", flush=True)
    creationflags = subprocess_priority_flags(args)
    if os.name == "nt":
        creationflags |= subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        for _ in range(worker_count):
            processes.append(subprocess.Popen(
                ["node", str(ROOT / "ml/rl-env-worker-macro.mjs"), str(args.envs_per_worker), str(meta["env_dim"]),
                 str(meta.get("myon_delivery_gate", meta["env_dim"] in (102, MACRO_V4_ENV_DIM))).lower(),
                 *(["--p1-char", str(args.p1_char)] if args.p1_char is not None else [])],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                start_new_session=os.name != "nt",
                creationflags=creationflags,
            ))
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="macro-ipc") as readers:
            chosen, report = train(args, meta, actor, critic, ref, MacroWorkers(processes, args.envs_per_worker, meta["env_dim"], meta["self_dim"]), device, pool, readers, stop)
    finally:
        closed = [stop_worker(worker) for worker in processes]
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    report["cleanWorkerShutdown"] = sum(closed)
    if not all(closed):
        raise RuntimeError("One or more macro environment workers failed to exit cleanly")
    stem = args.model_stem
    final = snapshot(actor), snapshot(critic)
    write_checkpoint(args.out_dir, f"{stem}_final", meta, *final)
    write_checkpoint(args.out_dir, stem, meta, *(chosen or final))
    if args.verify_parity:
        sample = parity_sample(meta, args.parity_data)
        report["parity"] = {}
        for name, states in ((f"{stem}_final", final), (stem, chosen or final)):
            actor.load_state_dict(states[0])
            report["parity"][name] = verify_js(actor, sample, args.out_dir / f"{name}.json", device)
        print("JS parity", json.dumps(report["parity"]), flush=True)
    json_atomic(args.out_dir / f"{stem}_metrics.json", report)
    print(f"Saved best and final checkpoint. Selected update {report['selectedUpdate']}. Clean workers {sum(closed)}/{worker_count}.", flush=True)


if __name__ == "__main__":
    main()
