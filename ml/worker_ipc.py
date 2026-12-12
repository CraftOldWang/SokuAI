"""Binary environment worker transport and observation batching for PPO."""

import json
import struct

import numpy as np
import torch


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


def as_chunks(tensor, chunk_len):
    # The hidden snapshot order is (chunk start, environment).
    return tensor.unflatten(0, (-1, chunk_len)).transpose(1, 2).flatten(0, 1)


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
