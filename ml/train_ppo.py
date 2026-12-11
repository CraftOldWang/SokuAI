# 链路 4 旧版逐帧 PPO，使用单环境 JSON 行协议；send、receive、close_worker 供旧版 GRU 路径复用。
# 宏训练器 train_ppo_macro.py 的二进制通信与批处理助手直接来自 train_ppo_gru.py。
"""Fine-tune the Youmu BC policy against Lua using PPO with a frozen reference."""

import argparse
import json
import subprocess
import time
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, kl_divergence

from train_bc import YoumuBCNet, export_json_weights


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path("output/ml-models")
JSON_METADATA = {
    "self_dim": "selfDim",
    "env_dim": "envDim",
    "delay": "delay",
    "history_offsets": "historyOffsets",
    "mask_prev_input": "maskPrevInput",
    "self_vocab": "selfVocab",
    "opp_vocab": "oppVocab",
    "self_mean": "selfMean",
    "self_std": "selfStd",
    "env_mean": "envMean",
    "env_std": "envStd",
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-ckpt", type=Path, default=MODEL_DIR / "youmu_bc_v01.pt")
    parser.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--out-tag", default="ppo_v1")
    parser.add_argument("--num-envs", type=positive_int, default=8)
    parser.add_argument("--rollout-steps", type=positive_int, default=512)
    parser.add_argument("--total-updates", type=positive_int, default=120)
    parser.add_argument("--max-frames", type=positive_int, default=3600)
    parser.add_argument("--action-repeat", type=positive_int, default=2)
    parser.add_argument("--dmg-taken-weight", type=float, default=1.2)
    parser.add_argument("--win-bonus", type=float, default=5.0)
    parser.add_argument("--ppo-epochs", type=positive_int, default=4)
    parser.add_argument("--minibatch-size", type=positive_int, default=512)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--kl-coef", type=float, default=0.008)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


class CriticNet(nn.Module):
    def __init__(self, self_dim, env_dim, num_offsets, self_vocab_size, opp_vocab_size):
        super().__init__()
        self.self_act_emb = nn.Embedding(self_vocab_size, 16)
        self.opp_act_emb = nn.Embedding(opp_vocab_size, 16)
        self.value = nn.Sequential(
            nn.Linear(num_offsets * (self_dim + env_dim + 32), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, self_x, env_x, self_act, opp_act):
        features = torch.cat(
            (
                self_x.flatten(1),
                env_x.flatten(1),
                self.self_act_emb(self_act).flatten(1),
                self.opp_act_emb(opp_act).flatten(1),
            ),
            dim=-1,
        )
        return self.value(features).squeeze(-1)


class ObservationBatch:
    def __init__(self, ckpt, num_envs):
        num_offsets = len(ckpt["history_offsets"])
        self.self_x = np.empty((num_envs, num_offsets, ckpt["self_dim"]), dtype=np.float32)
        self.env_x = np.empty((num_envs, num_offsets, ckpt["env_dim"]), dtype=np.float32)
        self.self_act = np.empty((num_envs, num_offsets), dtype=np.int64)
        self.opp_act = np.empty_like(self.self_act)
        self.self_mean = np.asarray(ckpt["self_mean"], dtype=np.float32)
        self.self_std = np.asarray(ckpt["self_std"], dtype=np.float32)
        self.env_mean = np.asarray(ckpt["env_mean"], dtype=np.float32)
        self.env_std = np.asarray(ckpt["env_std"], dtype=np.float32)
        self.self_vocab = {int(key): value for key, value in ckpt["self_vocab"].items()}
        self.opp_vocab = {int(key): value for key, value in ckpt["opp_vocab"].items()}
        self.mask_prev_input = ckpt["mask_prev_input"]
        self.tensors = tuple(
            torch.from_numpy(array)
            for array in (self.self_x, self.env_x, self.self_act, self.opp_act)
        )

    def load(self, observations):
        for i, obs in enumerate(observations):
            self.self_x[i].reshape(-1)[:] = obs["selfStack"]
            self.env_x[i].reshape(-1)[:] = obs["envStack"]
            self.self_act[i] = [self.self_vocab.get(raw, 0) for raw in obs["selfActStack"]]
            self.opp_act[i] = [self.opp_vocab.get(raw, 0) for raw in obs["oppActStack"]]
        self.self_x -= self.self_mean
        self.self_x /= self.self_std
        self.env_x -= self.env_mean
        self.env_x /= self.env_std
        if self.mask_prev_input:
            self.self_x[..., 19:29] = 0.0


def send(worker, command):
    worker.stdin.write(json.dumps(command) + "\n")
    worker.stdin.flush()


def receive(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(
            f"Environment worker {worker.pid} closed its output (exit={worker.poll()})"
        )
    return json.loads(line)


def close_worker(worker):
    try:
        if worker.poll() is None:
            send(worker, {"cmd": "close"})
    except OSError:
        pass
    finally:
        try:
            worker.stdin.close()
        except OSError:
            pass
        try:
            worker.wait(timeout=2)
        except subprocess.TimeoutExpired:
            worker.terminate()
            try:
                worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        finally:
            worker.stdout.close()


def distributions(policy, obs):
    dir_logits, btn_logits = policy(*obs)
    return Categorical(logits=dir_logits), Bernoulli(logits=btn_logits)


def compute_gae(rewards, dones, values, next_value, gamma, gae_lambda):
    advantages = torch.empty_like(values)
    next_advantage = torch.zeros_like(next_value)
    for step in reversed(range(len(rewards))):
        # dones[step] marks whether the next observation belongs to a new episode.
        continuation = (~dones[step]).to(values.dtype)
        delta = rewards[step] + gamma * next_value * continuation - values[step]
        next_advantage = delta + gamma * gae_lambda * continuation * next_advantage
        advantages[step] = next_advantage
        next_value = values[step]
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    return advantages.flatten(), returns.flatten()


def optimize(
    args, actor, critic, bc_ref, optimizer, obs, actions, old_log_probs, advantages, returns
):
    params = list(actor.parameters()) + list(critic.parameters())
    batch_size = len(advantages)
    kl_sum = torch.zeros((), device=advantages.device)
    entropy_sum = torch.zeros_like(kl_sum)
    policy_loss_sum = torch.zeros_like(kl_sum)
    value_loss_sum = torch.zeros_like(kl_sum)
    clip_frac_sum = torch.zeros_like(kl_sum)
    for _ in range(args.ppo_epochs):
        indices = torch.randperm(batch_size, device=advantages.device)
        for batch in indices.split(args.minibatch_size):
            mb_obs = tuple(features[batch] for features in obs)
            dirs, buttons = distributions(actor, mb_obs)
            with torch.no_grad():
                bc_dirs, bc_buttons = distributions(bc_ref, mb_obs)
            log_prob = dirs.log_prob(actions[0][batch]) + buttons.log_prob(actions[1][batch]).sum(
                -1
            )
            ratio = (log_prob - old_log_probs[batch]).exp()
            advantage = advantages[batch]
            clipped_ratio = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps)
            policy_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage).mean()
            value_loss = (critic(*mb_obs) - returns[batch]).square().mean()
            entropy = dirs.entropy() + buttons.entropy().sum(-1)
            kl = kl_divergence(dirs, bc_dirs) + kl_divergence(buttons, bc_buttons).sum(-1)
            loss = (
                policy_loss
                + args.vf_coef * value_loss
                - args.ent_coef * entropy.mean()
                + args.kl_coef * kl.mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            kl_sum += kl.detach().sum()
            entropy_sum += entropy.detach().sum()
            clip_frac = ((ratio.detach() - 1.0).abs() > args.clip_eps).float().mean()
            policy_loss_sum += policy_loss.detach() * len(batch)
            value_loss_sum += value_loss.detach() * len(batch)
            clip_frac_sum += clip_frac * len(batch)
    samples = args.ppo_epochs * batch_size
    return (
        (kl_sum / samples).item(),
        (entropy_sum / samples).item(),
        (policy_loss_sum / samples).item(),
        (value_loss_sum / samples).item(),
        (clip_frac_sum / samples).item(),
    )


def train(args, ckpt, actor, critic, bc_ref, workers, device):
    # BC dropout stays disabled so action sampling and PPO likelihoods agree.
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
    seeds = count(args.seed)
    reset_options = {
        "cmd": "reset",
        "maxFrames": args.max_frames,
        "delay": ckpt["delay"],
        "offsets": ckpt["history_offsets"],
        "maskPrevInput": ckpt["mask_prev_input"],
        "actionRepeat": args.action_repeat,
        "dmgTakenWeight": args.dmg_taken_weight,
        "winBonus": args.win_bonus,
    }
    for worker in workers:
        send(worker, {**reset_options, "seed": next(seeds)})
    observations = [receive(worker) for worker in workers]

    obs_batch = ObservationBatch(ckpt, args.num_envs)
    rollout_obs = tuple(
        torch.empty((args.rollout_steps, *tensor.shape), dtype=tensor.dtype, device=device)
        for tensor in obs_batch.tensors
    )
    shape = (args.rollout_steps, args.num_envs)
    dir_actions = torch.empty(shape, dtype=torch.long, device=device)
    btn_actions = torch.empty((*shape, 6), device=device)
    old_log_probs = torch.empty(shape, device=device)
    values = torch.empty_like(old_log_probs)
    rewards = np.empty(shape, dtype=np.float32)
    dones = np.empty(shape, dtype=np.bool_)
    episode_rewards = np.zeros(args.num_envs, dtype=np.float64)
    button_weights = 1 << torch.arange(6, device=device)
    metrics = []
    recent_episodes = deque(maxlen=20)
    best_reward = -float("inf")
    best_state = None

    for update in range(1, args.total_updates + 1):
        started = time.perf_counter()
        progress = (update - 1) / max(1, args.total_updates - 1)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (1 - progress) + args.lr_end * progress
        completed = []
        with torch.no_grad():
            for step in range(args.rollout_steps):
                obs_batch.load(observations)
                for target, source in zip(rollout_obs, obs_batch.tensors):
                    target[step].copy_(source)
                obs = tuple(features[step] for features in rollout_obs)
                dirs, buttons = distributions(actor, obs)
                dir_act, btn_act = dirs.sample(), buttons.sample()
                dir_actions[step] = dir_act
                btn_actions[step] = btn_act
                old_log_probs[step] = dirs.log_prob(dir_act) + buttons.log_prob(btn_act).sum(-1)
                values[step] = critic(*obs)

                button_masks = (btn_act.long() * button_weights).sum(-1)
                commands = torch.stack((dir_act, button_masks), dim=-1).cpu().tolist()
                for worker, (direction, mask) in zip(workers, commands):
                    send(worker, {"cmd": "step", "dir9": direction, "buttons6": mask})
                observations = [receive(worker) for worker in workers]
                finished = []
                for i, obs in enumerate(observations):
                    reward, done = obs["reward"], obs["done"]
                    rewards[step, i] = reward
                    dones[step, i] = done
                    episode_rewards[i] += reward
                    if done:
                        completed.append({**obs["info"], "reward": float(episode_rewards[i])})
                        episode_rewards[i] = 0.0
                        send(workers[i], {**reset_options, "seed": next(seeds)})
                        finished.append(i)
                for i in finished:
                    observations[i] = receive(workers[i])

            obs_batch.load(observations)
            next_value = critic(*(features.to(device) for features in obs_batch.tensors))
            advantages, returns = compute_gae(
                torch.as_tensor(rewards, device=device),
                torch.as_tensor(dones, device=device),
                values,
                next_value,
                args.gamma,
                args.gae_lambda,
            )

        episode_count = len(completed)
        avg_reward = (
            sum(episode["reward"] for episode in completed) / episode_count if completed else None
        )
        recent_episodes.extend(completed)
        rolling_count = len(recent_episodes)
        rolling_avg_reward = (
            sum(episode["reward"] for episode in recent_episodes) / rolling_count
            if recent_episodes
            else None
        )
        # The actor that produced this rollout has completed update - 1.
        if rolling_count >= 8 and rolling_avg_reward > best_reward:
            best_reward = rolling_avg_reward
            selected_update = update - 1
            best_state = {
                key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
            }

        kl, entropy, policy_loss, value_loss, clip_frac = optimize(
            args,
            actor,
            critic,
            bc_ref,
            optimizer,
            tuple(features.flatten(0, 1) for features in rollout_obs),
            (dir_actions.flatten(), btn_actions.flatten(0, 1)),
            old_log_probs.flatten(),
            advantages,
            returns,
        )
        fps = (args.rollout_steps * args.num_envs) / (time.perf_counter() - started)
        stats = {
            "update": update,
            "completedEpisodes": episode_count,
            "winRate": (
                sum(episode["winner"] == "neural_p1" for episode in completed) / episode_count
                if completed
                else None
            ),
            "avgReward": avg_reward,
            "avgDmgDealt": sum(episode["dmgDealt"] for episode in completed) / episode_count
            if completed
            else None,
            "avgDmgTaken": sum(episode["dmgTaken"] for episode in completed) / episode_count
            if completed
            else None,
            "rolloutMeanStepReward": float(rewards.mean()),
            "rollingEpisodes": rolling_count,
            "rollingWinRate": (
                sum(episode["winner"] == "neural_p1" for episode in recent_episodes) / rolling_count
                if recent_episodes
                else None
            ),
            "rollingAvgReward": rolling_avg_reward,
            "rollingAvgDmgDealt": (
                sum(episode["dmgDealt"] for episode in recent_episodes) / rolling_count
                if recent_episodes
                else None
            ),
            "rollingAvgDmgTaken": (
                sum(episode["dmgTaken"] for episode in recent_episodes) / rolling_count
                if recent_episodes
                else None
            ),
            "policyLoss": policy_loss,
            "valueLoss": value_loss,
            "clipFrac": clip_frac,
            "kl": kl,
            "entropy": entropy,
            "fps": fps,
            "gameFps": fps * args.action_repeat,
        }
        metrics.append(stats)
        if best_state is None:
            selected_update = update
        save_metrics(args, metrics, selected_update)
        print(json.dumps(stats), flush=True)
    return metrics, selected_update, best_state


def save_metrics(args, metrics, selected_update, *, stem=None):
    stem = stem or f"youmu_{args.out_tag}"
    path = args.out_dir / f"{stem}_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump({"selectedUpdate": selected_update, "updates": metrics}, temporary, indent=2)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def save_outputs(args, ckpt, actor, metrics, selected_update, best_state):
    stem = f"youmu_{args.out_tag}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {key: ckpt[key] for key in JSON_METADATA}
    json_metadata = {name: checkpoint[key] for key, name in JSON_METADATA.items()}
    json_metadata["actionRepeat"] = args.action_repeat
    for key in ("selfMean", "selfStd", "envMean", "envStd"):
        json_metadata[key] = np.asarray(json_metadata[key]).tolist()
    for key in ("selfVocab", "oppVocab"):
        json_metadata[key] = {str(raw): int(token) for raw, token in json_metadata[key].items()}

    def save_checkpoint(name):
        pt_path = args.out_dir / f"{name}.pt"
        json_path = args.out_dir / f"{name}.json"
        torch.save(
            {
                **checkpoint,
                "model_state": {key: value.cpu() for key, value in actor.state_dict().items()},
            },
            pt_path,
        )
        export_json_weights(actor, json_path, {**json_metadata, "version": name})
        return json_path, pt_path

    final_json_path, final_pt_path = save_checkpoint(f"{stem}_final")
    if best_state is not None:
        actor.load_state_dict(best_state)
    json_path, pt_path = save_checkpoint(stem)
    metrics_path = save_metrics(args, metrics, selected_update)
    print(f"Saved {json_path}, {pt_path}, {metrics_path}", flush=True)
    print(f"Saved {final_json_path}, {final_pt_path}", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    model_args = (
        ckpt["self_dim"],
        ckpt["env_dim"],
        len(ckpt["history_offsets"]),
        len(ckpt["self_vocab"]) + 1,
        len(ckpt["opp_vocab"]) + 1,
    )
    actor = YoumuBCNet(*model_args).to(device).eval()
    actor.load_state_dict(ckpt["model_state"])
    bc_ref = deepcopy(actor).eval().requires_grad_(False)
    critic = CriticNet(*model_args).to(device)

    workers = []
    cleanup = ExitStack()
    try:
        for _ in range(args.num_envs):
            worker = subprocess.Popen(
                ["node", "ml/rl-env-worker.mjs"],
                cwd=REPO_ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            cleanup.callback(close_worker, worker)
            workers.append(worker)
        metrics, selected_update, best_state = train(
            args, ckpt, actor, critic, bc_ref, workers, device
        )
    finally:
        cleanup.close()

    save_outputs(args, ckpt, actor, metrics, selected_update, best_state)


if __name__ == "__main__":
    main()
