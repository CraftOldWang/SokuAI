# 链路 4 旧版逐帧 GRU PPO。train_ppo_macro.py 仍直接导入 BINARY_HEADER、BinaryWorkerGroup、read_exact、write_binary 处理二进制 IPC，
# 并复用 SingleFrameBatch、map_actions、as_chunks 处理批数据，使用 snapshot 保存模型参数快照。
"""Fine-tune a frame GRU policy with chunked recurrent PPO."""

import argparse
import json
import random
import struct
import subprocess
import time
from collections import Counter, deque
from contextlib import ExitStack
from copy import deepcopy
from itertools import count
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, kl_divergence
from torch.nn import functional as F

from lua_difficulties import DEFAULT_MIX, parse_mix
from training_throttle import add_limits, apply_limits, idle, nonnegative
from train_bc import export_json_weights
from train_bc_gru import (
    RecurrentEncoder,
    YoumuGRUNet,
    configure_gru_precision,
    gru_json_metadata,
    model_dimensions,
)
from train_ppo import (
    MODEL_DIR,
    REPO_ROOT,
    close_worker,
    compute_gae,
    positive_int,
    receive,
    save_metrics,
    send,
)


class CriticGRUNet(RecurrentEncoder):
    def __init__(self, self_dim, env_dim, self_vocab_size, opp_vocab_size, hidden_dim=256):
        super().__init__(self_dim, env_dim, self_vocab_size, opp_vocab_size, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, self_x, env_x, self_act, opp_act, h=None, done_mask=None):
        out, h_next = self.encode(self_x, env_x, self_act, opp_act, h, done_mask)
        return self.value_head(out).squeeze(-1), h_next


CHAR_KEYS = (
    "reimu",
    "marisa",
    "sakuya",
    "alice",
    "patchouli",
    "youmu",
    "remilia",
    "yuyuko",
    "yukari",
    "suika",
    "reisen",
    "aya",
    "komachi",
    "iku",
    "tenshi",
    "sanae",
    "cirno",
    "meiling",
    "utsuho",
    "suwako",
)


def output_stem(args):
    key = CHAR_KEYS[args.p1_char]
    return (
        args.out_tag
        if key != "youmu" and args.out_tag.startswith(key + "_")
        else f"{key}_{args.out_tag}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-ckpt", type=Path)
    parser.add_argument(
        "--scheme1",
        action="store_true",
        help="Train with V2 observations, decks, and one decision per frame",
    )
    parser.add_argument("--resume-ckpt", type=Path)
    parser.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--out-tag")
    parser.add_argument("--num-envs", type=positive_int, default=8)
    parser.add_argument("--ipc", choices=["binary", "jsonl"], default="binary")
    parser.add_argument("--envs-per-worker", type=positive_int, default=1)
    parser.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rollout-steps", type=positive_int, default=512)
    parser.add_argument("--action-repeat", type=positive_int)
    parser.add_argument("--chunk-len", type=positive_int, default=64)
    parser.add_argument("--ppo-epochs", type=positive_int, default=4)
    parser.add_argument("--minibatch-chunks", type=positive_int, default=16)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--kl-coef-end", type=float, default=0.002)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--dmg-taken-weight", type=float, default=1.2)
    parser.add_argument("--win-bonus", type=float, default=5.0)
    parser.add_argument("--max-frames", type=positive_int, default=3600)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-updates", type=positive_int, default=150)
    parser.add_argument("--lua-prob", type=float, default=1.0)
    parser.add_argument("--opponent-pool", type=Path, nargs="*", default=[])
    parser.add_argument("--snapshot-interval", type=int, default=0)
    parser.add_argument("--max-snapshots", type=int, default=6)
    parser.add_argument("--opp-temp", type=float, default=0.6)
    parser.add_argument("--opp-btn-temp", type=float, default=0.9)
    parser.add_argument(
        "--p1-char", type=int, choices=range(20), help="P1 character ID (default: 5)"
    )
    parser.add_argument(
        "--p2-char", type=int, choices=range(20), help="P2 character ID (default: 5)"
    )
    parser.add_argument("--lua-difficulties", type=parse_mix)
    add_limits(parser, positive_int)
    parser.add_argument("--minibatch-sleep-ms", type=nonnegative, default=0.0)
    parser.add_argument("--update-sleep", type=nonnegative, default=0.0)
    args = parser.parse_args()
    args.explicit_characters = args.p1_char is not None or args.p2_char is not None
    args.p1_char = 5 if args.p1_char is None else args.p1_char
    args.p2_char = 5 if args.p2_char is None else args.p2_char
    if args.lua_difficulties is None:
        # Preserve the seeded normal-only schedule of pre-character Youmu mirror runs.
        multi_lua = (
            args.scheme1
            and args.p2_char == 5
            and (
                args.explicit_characters
                or args.gpu_mem_fraction is not None
                or args.torch_threads is not None
                or args.minibatch_sleep_ms
                or args.update_sleep
            )
        )
        args.lua_difficulties = parse_mix(DEFAULT_MIX if multi_lua else "normal:1")
    if args.p2_char != 5 and (args.lua_prob or not args.opponent_pool):
        parser.error(
            "Youmu Lua requires --p2-char 5; use a neural pool and --lua-prob 0 for other characters"
        )
    if args.p1_char != args.p2_char and args.snapshot_interval:
        parser.error("Self-play snapshots require matching character IDs")
    if args.bc_ckpt is None:
        args.bc_ckpt = MODEL_DIR / ("youmu_bc_gru_v2.pt" if args.scheme1 else "youmu_bc_gru_v1.pt")
    if args.out_tag is None:
        args.out_tag = "ppo_gru_scheme1" if args.scheme1 else "ppo_gru_v1"
    if args.action_repeat is None:
        args.action_repeat = 1 if args.scheme1 else 2
    if args.scheme1 and args.action_repeat != 1:
        parser.error("--scheme1 requires --action-repeat 1")
    if args.num_envs % args.envs_per_worker:
        parser.error("--num-envs must be divisible by --envs-per-worker")
    if args.ipc == "jsonl" and args.envs_per_worker != 1:
        parser.error("--ipc jsonl requires --envs-per-worker 1")
    if args.scheme1 and args.ipc != "binary":
        parser.error("--scheme1 requires --ipc binary")
    if args.rollout_steps % args.chunk_len:
        parser.error("--rollout-steps must be divisible by --chunk-len")
    if not 0 <= args.lua_prob <= 1:
        parser.error("--lua-prob must be between 0 and 1")
    if args.snapshot_interval < 0 or args.max_snapshots < 0:
        parser.error("--snapshot-interval and --max-snapshots must be nonnegative")
    return args


SELF_DIM = 29
ENV_DIM = 37
BINARY_HEADER = struct.Struct("<dI")


def read_exact(stream, size):
    buffer = bytearray(size)
    remaining = memoryview(buffer)
    while remaining:
        read = stream.readinto(remaining)
        if not read:
            raise EOFError("Incomplete binary environment response")
        remaining = remaining[read:]
    return buffer


def write_binary(worker, data):
    remaining = memoryview(data)
    while remaining:
        written = worker.stdin.write(remaining)
        if not written:
            raise BrokenPipeError(f"Could not write to environment worker {worker.pid}")
        remaining = remaining[written:]


def close_binary_worker(worker):
    try:
        if worker.poll() is None:
            write_binary(worker, b"\x03")
    except OSError:
        pass
    finally:
        worker.stdin.close()
        worker.stdout.close()
        try:
            worker.wait(timeout=2)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


class JsonlWorkerGroup:
    def __init__(self, workers):
        self.workers = workers
        self.observations = [None] * len(workers)

    def reset(self, indices, make_config):
        for i in indices:
            send(self.workers[i], make_config())
        for i in indices:
            self.observations[i] = receive(self.workers[i])

    def step(self, actions):
        for worker, (dir9, mask) in zip(self.workers, actions.tolist()):
            send(worker, {"cmd": "step", "dir9": dir9, "buttons6": mask})
        self.observations = [receive(worker) for worker in self.workers]
        rewards = [obs["reward"] for obs in self.observations]
        dones = [obs["done"] for obs in self.observations]
        episodes = [(i, obs["info"]) for i, obs in enumerate(self.observations) if obs["done"]]
        return rewards, dones, episodes, None


class BinaryWorkerGroup:
    def __init__(
        self, workers, envs_per_worker, self_dim=SELF_DIM, env_dim=ENV_DIM, use_action_mask=False
    ):
        self.workers = workers
        self.envs_per_worker = envs_per_worker
        k = envs_per_worker
        fields = [
            ("self", "<f4", (k, self_dim)),
            ("env", "<f4", (k, env_dim)),
            ("selfAct", "<i4", (k,)),
            ("oppAct", "<i4", (k,)),
            ("reward", "<f4", (k,)),
            ("done", "u1", (k,)),
        ]
        if use_action_mask:
            fields.append(("buttonMask", "u1", (k,)))
        self.body_dtype = np.dtype(fields)
        n = len(workers) * k
        self.obs_keys = ("self", "env", "selfAct", "oppAct")
        self.observations = (
            np.empty((n, self_dim), dtype=np.float32),
            np.empty((n, env_dim), dtype=np.float32),
            np.empty(n, dtype=np.int32),
            np.empty(n, dtype=np.int32),
        )
        if use_action_mask:
            self.obs_keys += ("buttonMask",)
            self.observations += (np.empty(n, dtype=np.uint8),)
        self.rewards = np.empty(n, dtype=np.float32)
        self.dones = np.empty(n, dtype=np.bool_)

    def receive(self, worker):
        try:
            js_ms, metadata_size = BINARY_HEADER.unpack(
                read_exact(worker.stdout, BINARY_HEADER.size)
            )
            body = read_exact(worker.stdout, self.body_dtype.itemsize)
            episodes = json.loads(read_exact(worker.stdout, metadata_size)) if metadata_size else []
        except EOFError as error:
            raise RuntimeError(
                f"Environment worker {worker.pid} closed its output (exit={worker.poll()})"
            ) from error
        return np.frombuffer(body, dtype=self.body_dtype, count=1)[0], episodes, js_ms

    def reset(self, indices, make_config):
        requests = {}
        for i in indices:
            worker_index, local_index = divmod(int(i), self.envs_per_worker)
            requests.setdefault(worker_index, []).append((local_index, make_config()))
        for worker_index, entries in requests.items():
            local_indices, configs = zip(*entries)
            payload = json.dumps({"envIndices": local_indices, "configs": configs}).encode("utf-8")
            write_binary(self.workers[worker_index], struct.pack("<BI", 1, len(payload)) + payload)
        for worker_index, entries in requests.items():
            body, _, _ = self.receive(self.workers[worker_index])
            local_indices = np.asarray([i for i, _ in entries], dtype=np.intp)
            target = local_indices + worker_index * self.envs_per_worker
            for dest, key in zip(self.observations, self.obs_keys):
                dest[target] = body[key][local_indices]

    def send_step(self, worker_slice, actions):
        # Each worker has at most one request in flight. Replies are read separately.
        k = self.envs_per_worker
        for i, worker in enumerate(self.workers[worker_slice]):
            write_binary(worker, b"\x02" + actions[i * k : (i + 1) * k].tobytes())

    def recv_step(self, worker_slice):
        k = self.envs_per_worker
        episodes = []
        js_ms = 0.0
        for i in range(worker_slice.start, worker_slice.stop):
            worker = self.workers[i]
            body, metadata, worker_ms = self.receive(worker)
            target = slice(i * k, (i + 1) * k)
            for dest, key in zip(self.observations, self.obs_keys):
                dest[target] = body[key]
            self.rewards[target] = body["reward"]
            self.dones[target] = body["done"]
            episodes.extend((i * k + episode.pop("envIndex"), episode) for episode in metadata)
            js_ms += worker_ms
        env_slice = slice(worker_slice.start * k, worker_slice.stop * k)
        return self.rewards[env_slice], self.dones[env_slice], episodes, js_ms

    def step(self, actions):
        all_workers = slice(0, len(self.workers))
        self.send_step(all_workers, actions)
        rewards, dones, episodes, js_ms = self.recv_step(all_workers)
        return rewards, dones, episodes, js_ms / (1000 * len(self.workers))


def action_lookup(vocab):
    # Sorted arrays keep the lookup bounded even for sparse or negative action IDs.
    items = sorted((int(key), token) for key, token in vocab.items())
    return np.asarray(items, dtype=np.int64).reshape(-1, 2).T


def map_actions(ids, lookup, out):
    keys, tokens = lookup
    if not keys.size:
        out.fill(0)
        return
    positions = np.searchsorted(keys, ids)
    np.minimum(positions, keys.size - 1, out=positions)
    out[:] = np.where(keys[positions] == ids, tokens[positions], 0)


class SingleFrameBatch:
    def __init__(self, checkpoint, num_envs, pin_memory=False):
        storage = {"device": "cpu", "pin_memory": pin_memory}
        self.tensors = (
            torch.empty((num_envs, checkpoint["self_dim"]), dtype=torch.float32, **storage),
            torch.empty((num_envs, checkpoint["env_dim"]), dtype=torch.float32, **storage),
            torch.empty(num_envs, dtype=torch.long, **storage),
            torch.empty(num_envs, dtype=torch.long, **storage),
        )
        self.self_x, self.env_x, self.self_act, self.opp_act = (
            tensor.numpy() for tensor in self.tensors
        )
        self.self_mean = np.asarray(checkpoint["self_mean"], dtype=np.float32)
        self.self_std = np.asarray(checkpoint["self_std"], dtype=np.float32)
        self.env_mean = np.asarray(checkpoint["env_mean"], dtype=np.float32)
        self.env_std = np.asarray(checkpoint["env_std"], dtype=np.float32)
        self.self_vocab = action_lookup(checkpoint["self_vocab"])
        self.opp_vocab = action_lookup(checkpoint["opp_vocab"])
        self.mask_prev_input = (
            checkpoint.get("feature_version", 1) == 1 and checkpoint["mask_prev_input"]
        )
        self.button_masks = None
        if checkpoint.get("use_action_mask", False):
            self.button_masks = torch.empty(num_envs, dtype=torch.uint8, **storage)
            self.button_masks_array = self.button_masks.numpy()

    def load(self, observations, envs=slice(None)):
        out_self, out_env = self.self_x[envs], self.env_x[envs]
        out_self_act, out_opp_act = self.self_act[envs], self.opp_act[envs]
        if isinstance(observations, tuple):
            self_x, env_x, self_act, opp_act = (features[envs] for features in observations[:4])
            if self.button_masks is not None:
                self.button_masks_array[envs] = observations[4][envs]
        else:
            for i, obs in enumerate(observations[envs]):
                out_self[i] = obs["self"]
                out_env[i] = obs["env"]
                out_self_act[i] = obs["selfAct"]
                out_opp_act[i] = obs["oppAct"]
            self_x, env_x, self_act, opp_act = out_self, out_env, out_self_act, out_opp_act
        np.subtract(self_x, self.self_mean, out=out_self)
        out_self /= self.self_std
        np.subtract(env_x, self.env_mean, out=out_env)
        out_env /= self.env_std
        map_actions(self_act, self.self_vocab, out_self_act)
        map_actions(opp_act, self.opp_vocab, out_opp_act)
        if self.mask_prev_input:
            out_self[:, 19:29] = 0


def distributions(dir_logits, btn_logits):
    return Categorical(logits=dir_logits), Bernoulli(logits=btn_logits)


def allowed_buttons(button_masks, button_weights):
    return (button_masks.unsqueeze(-1) & button_weights) != 0


def sum_button_terms(terms, allowed):
    if allowed is not None:
        # A forced-off button contributes zero log probability, entropy, and KL.
        terms = terms.masked_fill(~allowed, 0)
    return terms.sum(-1)


def sample_actions_raw(dir_logits, btn_logits, button_weights, button_masks=None):
    step_dirs = torch.multinomial(dir_logits.softmax(dim=-1), 1).squeeze(-1)
    allowed = allowed_buttons(button_masks, button_weights) if button_masks is not None else None
    sampled = torch.rand_like(btn_logits) < btn_logits.sigmoid()
    if allowed is not None:
        sampled &= allowed
    step_buttons = sampled.to(btn_logits.dtype)
    log_prob = dir_logits.log_softmax(dim=-1).gather(-1, step_dirs.unsqueeze(-1)).squeeze(-1)
    log_prob = log_prob - sum_button_terms(
        F.binary_cross_entropy_with_logits(btn_logits, step_buttons, reduction="none"),
        allowed,
    )
    masks = (step_buttons.long() * button_weights).sum(-1)
    commands = torch.stack((step_dirs, masks), dim=-1).to(torch.uint8)
    return step_dirs, step_buttons, log_prob, commands


class CudaGraphActorRunner:
    def __init__(self, actor, host_inputs, button_weights, use_action_mask):
        device = button_weights.device
        batch_size = host_inputs[0].size(0)
        self.g_inputs = tuple(torch.zeros_like(tensor, device=device) for tensor in host_inputs)
        self.g_h = self.g_inputs[0].new_zeros(1, batch_size, actor.gru.hidden_size)
        self.g_button_masks = (
            torch.zeros(batch_size, dtype=torch.uint8, device=device) if use_action_mask else None
        )
        self.g_dir = torch.empty(batch_size, dtype=torch.long, device=device)
        self.g_btn = self.g_h.new_empty(batch_size, button_weights.numel())
        self.g_log_prob = self.g_h.new_empty(batch_size)
        self.g_cmd = torch.empty((batch_size, 2), dtype=torch.uint8, device=device)
        self.cpu_cmd = torch.empty_like(self.g_cmd, device="cpu", pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()

        def forward():
            inputs = tuple(tensor.unsqueeze(1) for tensor in self.g_inputs)
            dir_logits, btn_logits, next_h = actor(*inputs, self.g_h)
            self.g_h.copy_(next_h)
            result = sample_actions_raw(
                dir_logits[:, 0], btn_logits[:, 0], button_weights, self.g_button_masks
            )
            for dest, source in zip((self.g_dir, self.g_btn, self.g_log_prob, self.g_cmd), result):
                dest.copy_(source)

        with torch.cuda.device(device), torch.no_grad():
            current = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    forward()
            current.wait_stream(side)
            with torch.cuda.graph(self.graph, stream=side):
                forward()
            self.g_h.zero_()


def as_chunks(tensor, chunk_len):
    # The hidden snapshot order is (chunk start, environment).
    return tensor.unflatten(0, (-1, chunk_len)).transpose(1, 2).flatten(0, 1)


def rollout_value_and_bc(
    critic, bc_ref, obs, prev_dones, critic_h, bc_h, chunk_len, critic_initial, values, bc_logits
):
    for chunk, resets in enumerate(prev_dones.split(chunk_len)):
        steps = slice(chunk * chunk_len, (chunk + 1) * chunk_len)
        chunk_obs = tuple(features[steps].transpose(0, 1) for features in obs)
        resets = resets.transpose(0, 1)
        if not resets.any().item():
            resets = None
        critic_initial[chunk].copy_(critic_h[0])
        chunk_values, critic_h = critic(*chunk_obs, critic_h, resets)
        chunk_dirs, chunk_buttons, bc_h = bc_ref(*chunk_obs, bc_h, resets)
        for dest, source in zip((values, *bc_logits), (chunk_values, chunk_dirs, chunk_buttons)):
            dest[steps].copy_(source.transpose(0, 1))
    return critic_h, bc_h


def optimize(
    args,
    actor,
    critic,
    optimizer,
    params,
    obs,
    actions,
    old_log_probs,
    advantages,
    returns,
    prev_dones,
    chunk_initial,
    bc_logits,
    kl_coef,
    button_masks,
    button_weights,
):
    obs = tuple(as_chunks(features, args.chunk_len) for features in obs)
    dirs, buttons, old_log_probs, advantages, returns, prev_dones = (
        as_chunks(tensor, args.chunk_len)
        for tensor in (
            *actions,
            old_log_probs,
            advantages,
            returns,
            prev_dones,
        )
    )
    initial = tuple(state.flatten(0, 1) for state in chunk_initial)
    bc_dir_logits, bc_btn_logits = (as_chunks(logits, args.chunk_len) for logits in bc_logits)
    allowed = (
        allowed_buttons(as_chunks(button_masks, args.chunk_len), button_weights)
        if button_masks is not None
        else None
    )
    sums = advantages.new_zeros(5)
    chunk_count = len(advantages)
    for _ in range(args.ppo_epochs):
        order = torch.randperm(chunk_count, device=advantages.device)
        for batch in order.split(args.minibatch_chunks):
            mb_obs = tuple(features[batch] for features in obs)
            actor_h, critic_h = (state[batch].unsqueeze(0) for state in initial)
            resets = prev_dones[batch]
            if not resets.any().item():
                resets = None
            dir_logits, btn_logits, _ = actor(*mb_obs, actor_h, resets)
            direction, button = distributions(dir_logits, btn_logits)
            values, _ = critic(*mb_obs, critic_h, resets)
            bc_direction, bc_button = distributions(bc_dir_logits[batch], bc_btn_logits[batch])
            mb_allowed = allowed[batch] if allowed is not None else None
            log_prob = direction.log_prob(dirs[batch]) + sum_button_terms(
                button.log_prob(buttons[batch]), mb_allowed
            )
            ratio = (log_prob - old_log_probs[batch]).exp()
            clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps)
            advantage = advantages[batch]
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = (values - returns[batch]).square().mean()
            entropy = (direction.entropy() + sum_button_terms(button.entropy(), mb_allowed)).mean()
            kl = (
                kl_divergence(direction, bc_direction)
                + sum_button_terms(kl_divergence(button, bc_button), mb_allowed)
            ).mean()
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy + kl_coef * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            idle(args.minibatch_sleep_ms / 1000, advantages.device)
            clip_frac = ((ratio.detach() - 1).abs() > args.clip_eps).float().mean()
            sums += torch.stack((policy_loss, value_loss, clip_frac, kl, entropy)).detach() * len(
                batch
            )
    return (sums / (args.ppo_epochs * chunk_count)).tolist()


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def episode_average(episodes, key):
    return sum(episode[key] for episode in episodes) / len(episodes) if episodes else None


def win_rate(episodes):
    return (
        sum(episode["winner"] == "neural_p1" for episode in episodes) / len(episodes)
        if episodes
        else None
    )


class OpponentPool:
    def __init__(self, args):
        self.lua_prob = args.lua_prob
        self.difficulties, self.weights = zip(*args.lua_difficulties)
        self.anchors = tuple(
            dict.fromkeys(path.resolve(strict=True) for path in args.opponent_pool)
        )
        self.snapshots = deque(maxlen=args.max_snapshots)
        self.outcomes = {}
        self.rng = random.Random(args.seed)
        self.temp, self.btn_temp = args.opp_temp, args.opp_btn_temp

    def __len__(self):
        return len(self.anchors) + len(self.snapshots)

    def add_snapshot(self, path):
        if path not in self.anchors:
            self.snapshots.append(path)

    def observe(self, episode):
        if episode["opponentType"] == "neural":
            results = self.outcomes.setdefault(episode["opponentName"], deque(maxlen=20))
            results.append(int(episode["winner"] == "neural_p1"))

    def weight(self, name):
        results = self.outcomes.get(name, ())
        if len(results) < 3:
            return 1.0
        return (1.0 - sum(results) / len(results) + 0.15) ** 1.5

    def sample(self):
        if not len(self) or self.lua_prob == 1 or self.rng.random() < self.lua_prob:
            difficulty = (
                self.difficulties[0]
                if len(self.difficulties) == 1
                else self.rng.choices(self.difficulties, self.weights)[0]
            )
            return {"type": "lua", "difficulty": difficulty}
        paths = [str(path) for path in (*self.anchors, *self.snapshots)]
        path = self.rng.choices(paths, weights=[self.weight(name) for name in paths])[0]
        return {
            "type": "neural",
            "modelPath": path,
            "name": path,
            "temp": self.temp,
            "btnTemp": self.btn_temp,
        }


def train(args, checkpoint, actor, critic, bc_ref, workers, device):
    configure_gru_precision(device)
    actor.train()
    params = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)
    seeds = count(args.seed)
    pool = OpponentPool(args)
    reset = {
        "cmd": "reset",
        "singleFrame": True,
        "maxFrames": args.max_frames,
        "delay": checkpoint["delay"],
        "maskPrevInput": checkpoint["mask_prev_input"],
        "actionRepeat": args.action_repeat,
        "dmgTakenWeight": args.dmg_taken_weight,
        "winBonus": args.win_bonus,
    }

    def reset_config():
        return {**reset, "seed": next(seeds), "opponent": pool.sample()}

    workers.reset(range(args.num_envs), reset_config)
    cuda = device.type == "cuda"
    batch = SingleFrameBatch(checkpoint, args.num_envs, pin_memory=cuda)
    shape = (args.rollout_steps, args.num_envs)
    obs = tuple(
        torch.empty((args.rollout_steps, *tensor.shape), dtype=tensor.dtype, device=device)
        for tensor in batch.tensors
    )
    dirs = torch.empty(shape, dtype=torch.long, device=device)
    buttons = torch.empty((*shape, 6), device=device)
    button_masks = torch.empty(shape, dtype=torch.uint8, device=device) if args.scheme1 else None
    log_probs = torch.empty(shape, device=device)
    values = torch.empty_like(log_probs)
    bc_logits = tuple(torch.empty((*shape, size), device=device) for size in (9, 6))
    rewards = np.empty(shape, dtype=np.float32)
    dones = np.empty(shape, dtype=np.bool_)
    prev_dones = np.zeros_like(dones)
    last_dones = np.zeros(args.num_envs, dtype=np.bool_)
    episode_rewards = np.zeros(args.num_envs, dtype=np.float64)
    button_weights = 1 << torch.arange(6, device=device)

    hidden_dim = actor.gru.hidden_size
    hidden_shape = (1, args.num_envs, hidden_dim)
    critic_h, bc_h = (torch.zeros(hidden_shape, device=device) for _ in range(2))
    chunk_shape = (args.rollout_steps // args.chunk_len, args.num_envs, hidden_dim)
    actor_initial, critic_initial = (torch.empty(chunk_shape, device=device) for _ in range(2))
    updates, recent = [], deque(maxlen=20)
    recent_lua, recent_pool = deque(maxlen=20), deque(maxlen=20)
    best_scores = {"overall": -float("inf"), "mixed": -float("inf")}
    best_state = None
    num_workers = len(workers.workers)
    pipeline = args.pipeline and args.ipc == "binary" and num_workers >= 2
    all_envs = slice(None)
    if pipeline:
        split_w = num_workers // 2
        split_e = split_w * workers.envs_per_worker
        group_a = (slice(0, split_w), slice(0, split_e))
        group_b = (slice(split_w, num_workers), slice(split_e, args.num_envs))
    runners = {}
    actor_h = None
    if args.cuda_graph and cuda:
        # Flatten once: reflattening would move the weights captured by earlier graphs.
        actor.gru.flatten_parameters()
        for envs in (group_a[1], group_b[1]) if pipeline else (all_envs,):
            runners[envs.start] = CudaGraphActorRunner(
                actor,
                tuple(t[envs] for t in batch.tensors),
                button_weights,
                args.scheme1,
            )
    else:
        actor_h = torch.zeros(hidden_shape, device=device)

    def infer_actions(step, envs):
        nonlocal infer_sec
        infer_start = time.perf_counter()
        prev_dones[step, envs] = last_dones[envs]
        runner = runners.get(envs.start)
        hidden = runner.g_h if runner is not None else actor_h[:, envs]
        if step % args.chunk_len == 0:
            actor_initial[step // args.chunk_len, envs].copy_(hidden[0])
        batch.load(workers.observations, envs)
        step_obs = tuple(features[step, envs] for features in obs)
        actor_inputs = runner.g_inputs if runner is not None else step_obs
        for buffer, feature in zip(actor_inputs, batch.tensors):
            buffer.copy_(feature[envs], non_blocking=cuda)
        step_masks = None
        if button_masks is not None:
            step_masks = button_masks[step, envs]
            step_masks.copy_(batch.button_masks[envs], non_blocking=cuda)
        if runner is not None:
            for buffer, feature in zip(step_obs, actor_inputs):
                buffer.copy_(feature)
            if step_masks is not None:
                runner.g_button_masks.copy_(step_masks)
            runner.graph.replay()
            result = runner.g_dir, runner.g_btn, runner.g_log_prob, runner.g_cmd
        else:
            dir_logits, btn_logits, next_h = actor(
                *(tensor.unsqueeze(1) for tensor in step_obs), hidden
            )
            hidden.copy_(next_h)
            result = sample_actions_raw(
                dir_logits[:, 0], btn_logits[:, 0], button_weights, step_masks
            )
        step_dirs, step_buttons, log_prob, commands = result
        dirs[step, envs].copy_(step_dirs)
        buttons[step, envs].copy_(step_buttons)
        log_probs[step, envs].copy_(log_prob)
        # The blocking D2H copy also protects the pinned observations from reuse before H2D completes.
        commands = (
            runner.cpu_cmd.copy_(commands) if runner is not None else commands.cpu()
        ).numpy()
        infer_sec += time.perf_counter() - infer_start
        return commands

    def record_step(step, envs, step_rewards, step_dones, episodes):
        nonlocal reset_sec
        rewards[step, envs], dones[step, envs] = step_rewards, step_dones
        episode_rewards[envs] += step_rewards
        finished = []
        for i, info in episodes:
            episode = {**info, "reward": float(episode_rewards[i])}
            completed.append(episode)
            pool.observe(episode)
            (recent_lua if episode["opponentType"] == "lua" else recent_pool).append(episode)
            episode_rewards[i] = 0
            finished.append(i)
        if finished:
            reset_start = time.perf_counter()
            workers.reset(finished, reset_config)
            reset_sec += time.perf_counter() - reset_start
            runner = runners.get(envs.start)
            if runner is None:
                actor_h[:, finished, :] = 0
            else:
                offset = envs.start or 0
                runner.g_h[:, [i - offset for i in finished], :] = 0
        last_dones[envs] = dones[step, envs]

    def launch_step(step, group):
        nonlocal env_sec
        worker_slice, envs = group
        commands = infer_actions(step, envs)
        env_start = time.perf_counter()
        workers.send_step(worker_slice, commands)
        env_sec += time.perf_counter() - env_start

    def finish_step(step, group):
        nonlocal env_sec, js_sim_sec
        worker_slice, envs = group
        env_start = time.perf_counter()
        step_rewards, step_dones, episodes, js_ms = workers.recv_step(worker_slice)
        env_sec += time.perf_counter() - env_start
        js_sim_sec += js_ms / (1000 * num_workers)
        record_step(step, envs, step_rewards, step_dones, episodes)

    for update in range(1, args.total_updates + 1):
        start = time.perf_counter()
        infer_sec = env_sec = reset_sec = 0.0
        js_sim_sec = 0.0 if args.ipc == "binary" else None
        progress = (update - 1) / max(1, args.total_updates - 1)
        for group in optimizer.param_groups:
            group["lr"] = (1 - progress) * args.lr + progress * args.lr_end
        kl_coef = (1 - progress) * args.kl_coef + progress * args.kl_coef_end
        completed = []
        with torch.no_grad():
            if pipeline:
                # Each half advances only after receiving its own previous step.
                launch_step(0, group_a)
                for step in range(args.rollout_steps):
                    launch_step(step, group_b)
                    finish_step(step, group_a)
                    if step + 1 < args.rollout_steps:
                        launch_step(step + 1, group_a)
                    finish_step(step, group_b)
            else:
                for step in range(args.rollout_steps):
                    commands = infer_actions(step, all_envs)
                    env_start = time.perf_counter()
                    step_rewards, step_dones, episodes, step_js_sec = workers.step(commands)
                    env_sec += time.perf_counter() - env_start
                    if step_js_sec is not None:
                        js_sim_sec += step_js_sec
                    record_step(step, all_envs, step_rewards, step_dones, episodes)

            infer_start = time.perf_counter()
            prev_dones_t = torch.as_tensor(prev_dones, device=device)
            critic_h, bc_h = rollout_value_and_bc(
                critic,
                bc_ref,
                obs,
                prev_dones_t,
                critic_h,
                bc_h,
                args.chunk_len,
                critic_initial,
                values,
                bc_logits,
            )
            dones_t = torch.as_tensor(dones, device=device)
            final_resets = dones_t[-1].view(1, -1, 1)
            critic_h.masked_fill_(final_resets, 0)
            bc_h.masked_fill_(final_resets, 0)
            batch.load(workers.observations)
            next_obs = tuple(tensor.to(device).unsqueeze(1) for tensor in batch.tensors)
            next_values, _ = critic(*next_obs, critic_h)
            advantages, returns = compute_gae(
                torch.as_tensor(rewards, device=device),
                dones_t,
                values,
                next_values[:, 0],
                args.gamma,
                args.gae_lambda,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_sec += time.perf_counter() - infer_start

        recent.extend(completed)
        rolling_reward = episode_average(recent, "reward")
        lua_reward = episode_average(recent_lua, "reward")
        pool_reward = episode_average(recent_pool, "reward")
        # Compare scores within the same objective. Once both windows qualify,
        # mixed scores take precedence over the overall warm-up scores.
        if len(recent_lua) >= 5 and len(recent_pool) >= 5:
            objective, score = "mixed", 0.5 * lua_reward + 0.5 * pool_reward
        else:
            objective, score = "overall", rolling_reward
        # These rewards were collected before applying this update's gradients.
        if len(recent) >= 8 and score > best_scores[objective]:
            best_scores[objective] = score
            selected_update = update - 1
            best_state = snapshot(actor), snapshot(critic)

        optimize_start = time.perf_counter()
        policy_loss, value_loss, clip_frac, kl, entropy = optimize(
            args,
            actor,
            critic,
            optimizer,
            params,
            obs,
            (dirs, buttons),
            log_probs,
            advantages.view(shape),
            returns.view(shape),
            prev_dones_t,
            (actor_initial, critic_initial),
            bc_logits,
            kl_coef,
            button_masks,
            button_weights,
        )
        end = time.perf_counter()
        ppo_sec = end - optimize_start
        update_sec = end - start
        fps = (args.rollout_steps * args.num_envs) / update_sec
        if args.snapshot_interval and update % args.snapshot_interval == 0:
            path = args.out_dir / f"{args.out_tag}_pool" / f"snap_u{update:04d}.json"
            export_policy(args, checkpoint, actor, path)
            pool.add_snapshot(path.resolve())
            print(f"Saved snapshot {path}", flush=True)
        stats = {
            "update": update,
            "completedEpisodes": len(completed),
            "winRate": win_rate(completed),
            "avgReward": episode_average(completed, "reward"),
            "avgDmgDealt": episode_average(completed, "dmgDealt"),
            "avgDmgTaken": episode_average(completed, "dmgTaken"),
            "rolloutMeanStepReward": float(rewards.mean()),
            "rollingEpisodes": len(recent),
            "rollingWinRate": win_rate(recent),
            "rollingAvgReward": rolling_reward,
            "rollingLuaWinRate": win_rate(recent_lua),
            "rollingLuaAvgReward": lua_reward,
            "rollingPoolWinRate": win_rate(recent_pool),
            "rollingPoolAvgReward": pool_reward,
            "poolSize": len(pool),
            "opponentEpisodes": dict(
                Counter(
                    (ep.get("difficulty") or "normal")
                    if ep["opponentType"] == "lua"
                    else Path(ep["opponentName"]).stem
                    for ep in completed
                )
            ),
            "rollingAvgDmgDealt": episode_average(recent, "dmgDealt"),
            "rollingAvgDmgTaken": episode_average(recent, "dmgTaken"),
            "policyLoss": policy_loss,
            "valueLoss": value_loss,
            "clipFrac": clip_frac,
            "kl": kl,
            "entropy": entropy,
            "fps": fps,
            "gameFps": fps * args.action_repeat,
            "updateSec": update_sec,
            "rolloutInferSec": infer_sec,
            "rolloutEnvSec": env_sec,
            "rolloutJsSimSec": js_sim_sec,
            "rolloutIpcSec": max(0.0, env_sec - js_sim_sec) if js_sim_sec is not None else None,
            "rolloutResetSec": reset_sec,
            "ppoUpdateSec": ppo_sec,
            "otherSec": max(0.0, update_sec - (infer_sec + env_sec + reset_sec + ppo_sec)),
        }
        updates.append(stats)
        if best_state is None:
            selected_update = update
        save_metrics(args, updates, selected_update, stem=output_stem(args))
        print(json.dumps(stats), flush=True)
        idle(args.update_sleep, device)
    return best_state


def export_policy(args, checkpoint, actor, path):
    export_json_weights(
        actor,
        path,
        {
            **gru_json_metadata(checkpoint, path.stem),
            "charId": args.p1_char,
            "actionRepeat": args.action_repeat,
        },
    )


def save_outputs(args, checkpoint, actor, critic, best_state):
    stem = output_stem(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key not in ("model_state", "critic_state")
    }

    def save_checkpoint(name, actor_state, critic_state):
        pt_path = args.out_dir / f"{name}.pt"
        json_path = args.out_dir / f"{name}.json"
        torch.save(
            {
                **metadata,
                "char_id": args.p1_char,
                "action_repeat": args.action_repeat,
                "model_state": actor_state,
                "critic_state": critic_state,
            },
            pt_path,
        )
        export_policy(args, checkpoint, actor, json_path)
        print(f"Saved {json_path}, {pt_path}", flush=True)

    final_state = snapshot(actor), snapshot(critic)
    save_checkpoint(f"{stem}_final", *final_state)
    selected = best_state if best_state is not None else final_state
    actor.load_state_dict(selected[0])
    save_checkpoint(stem, *selected)
    print(f"Metrics: {args.out_dir / f'{stem}_metrics.json'}", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apply_limits(args, device)
    checkpoint = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != "gru":
        raise ValueError("--bc-ckpt must be a GRU checkpoint")
    feature_version = checkpoint.get("feature_version", 1)
    if args.scheme1:
        if (
            feature_version != 2
            or not checkpoint.get("use_action_mask")
            or checkpoint["delay"] != 0
        ):
            raise ValueError(
                "--scheme1 requires a V2 GRU BC checkpoint with action masks and zero delay"
            )
    elif feature_version != 1 or checkpoint.get("use_action_mask"):
        raise ValueError("Pass --scheme1 with a V2 GRU BC checkpoint")
    if checkpoint.get("char_id", args.p1_char) != args.p1_char:
        raise ValueError("BC checkpoint character differs from --p1-char")
    dims = model_dimensions(checkpoint)
    actor = YoumuGRUNet(*dims)
    actor.load_state_dict(checkpoint["model_state"])
    bc_ref = deepcopy(actor).to(device).eval().requires_grad_(False)
    actor.to(device)
    critic = CriticGRUNet(*dims).to(device)
    if args.resume_ckpt is not None:
        resume = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        if "arch" in resume:
            resume_meta = gru_json_metadata(resume, "")
            bc_meta = gru_json_metadata(checkpoint, "")
            # Earlier Youmu checkpoints predate character metadata.
            resume_meta.setdefault("charId", 5)
            bc_meta.setdefault("charId", 5)
            if resume_meta != bc_meta:
                raise ValueError(
                    "--resume-ckpt and --bc-ckpt must use the same GRU features and vocabulary"
                )
        actor.load_state_dict(resume["model_state"])
        if "critic_state" in resume:
            critic.load_state_dict(resume["critic_state"])

    with ExitStack() as cleanup:
        workers = []
        binary = args.ipc == "binary"
        if binary:
            command = [
                "node",
                "ml/rl-env-worker-batch.mjs",
                str(args.envs_per_worker),
                str(feature_version),
                str(checkpoint["self_dim"]),
                str(checkpoint["env_dim"]),
            ]
            if args.explicit_characters:
                command.extend([str(args.p1_char), str(args.p2_char)])
            options = {"text": False, "bufsize": 0}
        else:
            command = ["node", "ml/rl-env-worker.mjs", str(args.p1_char), str(args.p2_char)]
            options = {"text": True, "encoding": "utf-8", "bufsize": 1}
        for _ in range(args.num_envs // args.envs_per_worker):
            worker = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                **options,
            )
            cleanup.callback(close_binary_worker if binary else close_worker, worker)
            workers.append(worker)
        group = (
            BinaryWorkerGroup(
                workers,
                args.envs_per_worker,
                checkpoint["self_dim"],
                checkpoint["env_dim"],
                args.scheme1,
            )
            if binary
            else JsonlWorkerGroup(workers)
        )
        best_state = train(args, checkpoint, actor, critic, bc_ref, group, device)
    save_outputs(args, checkpoint, actor, critic, best_state)


if __name__ == "__main__":
    main()
