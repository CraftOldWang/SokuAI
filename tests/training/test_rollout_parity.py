from dataclasses import fields, replace
from threading import Event

import pytest
import torch
from training_fixtures import OBS, Stub, WIDTH, TOKENS
from ml.networks import Policy, StateEncoder
from ml.rollout import Observation, RolloutCollector, Shard, SubprocessWorkerPool, Transition
from ml.sampling import EpisodeSpec
from ml.train.online import WORKER_SCRIPT
from ml.train.recipes import starter


def test_log_prob_overlaps_simulation(monkeypatch):
    """所有分片先开始仿真，联合概率在收包前按原微批次计算。"""
    from ml.networks import PolicyOutput

    events = []
    original = PolicyOutput.log_prob

    def record(self, delay):
        """记录概率计算时机并保留实际计算结果。"""
        events.append("prob")
        return original(self, delay)

    class Tracked(Stub):
        def submit(self, actions):
            """记录动作提交顺序。"""
            events.append(f"send{self.branch}")
            super().submit(actions)

        def receive(self):
            """记录分片接收顺序。"""
            events.append(f"receive{self.branch}")
            return super().receive()

    monkeypatch.setattr(PolicyOutput, "log_prob", record)
    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    shards = [Shard(Tracked(i), {0: OBS}) for i in range(2)]
    RolloutCollector(model, shards, 0.997, micro_batch=1).collect(1)
    assert events == ["send0", "send1", "prob", "prob", "receive0", "receive1"]


class RefillWorker(Stub):
    def receive(self):
        rows = super().receive()
        if self.tick != 2:
            return rows
        return [
            replace(rows[0], observation=Observation((0.8,) * WIDTH, (5,) * TOKENS)),
            Transition(1, OBS, 1, 2, 0, True, False, OBS),
            replace(rows[2], truncated=False, final_obs=None),
        ]


@pytest.mark.parametrize("micro", [1, 2, 3])
def test_weight_sync_carries_live_hidden_and_refills_only_finished_lanes(micro):
    torch.manual_seed(3)
    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    worker = RefillWorker(0)
    shard = Shard(worker, dict.fromkeys(range(3), OBS))
    collector = RolloutCollector(model, [shard], 0.997, micro_batch=micro)
    collector.collect(1)
    carry = collector.hidden.clone()
    assert carry.abs().sum() > 0
    fresh = Policy(StateEncoder(starter("ppo").blockIds, 8))
    model.load_state_dict(fresh.state_dict())
    batch = collector.collect(1)
    torch.testing.assert_close(batch.hidden, carry)
    expected = fresh.infer(batch.dense[0], batch.tokens[0], carry)
    torch.testing.assert_close(batch.value[0], expected.value)
    end = batch.final_obs[0][0]
    bootstrap = fresh.infer(
        torch.tensor([end.dense + end.validity]), torch.tensor([end.tokens]), expected.hidden[:1]
    )
    torch.testing.assert_close(batch.next_value[0, :1], bootstrap.value)
    assert batch.next_value[0, 1] == 0
    assert not collector.hidden[:2].any()
    torch.testing.assert_close(collector.hidden[2], expected.hidden[2])
    following = collector.collect(1)
    assert not following.hidden[:2].any()
    torch.testing.assert_close(following.dense[0, 0], torch.full((WIDTH,), 0.8))
    torch.testing.assert_close(following.hidden[2], expected.hidden[2])


def test_batched_recurrence_matches_independent_sequences():
    torch.manual_seed(71)
    net = Policy(StateEncoder(starter("ppo").blockIds, 8))
    carry = torch.zeros(2, 8)
    singles = [None, None]
    for _ in range(4):
        dense, tokens = torch.randn(2, WIDTH), torch.randint(0, 8, (2, TOKENS))
        output = net.infer(dense, tokens, carry)
        for i in range(2):
            result = net.infer(dense[i : i + 1], tokens[i : i + 1], singles[i])
            for field in ("hidden", "macro_logits", "delay_logits", "value"):
                torch.testing.assert_close(getattr(output, field)[i], getattr(result, field)[0])
            singles[i] = result.hidden
        carry = output.hidden


@pytest.mark.parametrize("reset", [True, False])
def test_truncation_bootstrap_obeys_final_round_start(reset):
    class Boundary(Stub):
        def receive(self):
            return [Transition(0, OBS, 0, 1, 1, False, True, replace(OBS, round_start=True))]

    torch.manual_seed(17)
    model = Policy(
        StateEncoder(
            starter("ppo").blockIds, 8, {"resetOnRound": reset, "observeForcedSpan": False}
        )
    )
    batch = RolloutCollector(model, [Shard(Boundary(0), {0: OBS})], 1).collect(1)
    first = model.infer(batch.dense[0], batch.tokens[0])
    continued = model.infer(batch.dense[0], batch.tokens[0], first.hidden)
    assert not torch.allclose(first.value, continued.value)
    torch.testing.assert_close(batch.next_value[0], first.value if reset else continued.value)


def assert_same_batch(expected, observed, *, exact=False):
    """核对确定性采集数据，忽略实际耗时及性能统计。"""
    for fld in fields(expected):
        if fld.name == "metrics":
            continue
        before, after = getattr(expected, fld.name), getattr(observed, fld.name)
        if isinstance(before, torch.Tensor) and not exact:
            torch.testing.assert_close(after, before)
        elif isinstance(before, torch.Tensor):
            assert torch.equal(after, before), fld.name
        else:
            assert after == before, fld.name


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("reset", [True, False])
@pytest.mark.parametrize("observe_forced", [True, False])
def test_async_rollout_matches_barrier_sampling_and_recurrence(device, reset, observe_forced):
    """比较收包重排前后的采样、截断估值、记忆和全局随机数续接。"""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(27)
    model = Policy(
        StateEncoder(
            starter("ppo").blockIds, 8, {"resetOnRound": reset, "observeForcedSpan": observe_forced}
        )
    ).to(device)
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    masked = replace(OBS, macro_mask=(0, 1, 1) + (0,) * 52, delay_mask=(0, 3, 6) + (0,) * 52)

    class Variable(Stub):
        """令后续观测取决于实际动作，并交错触发回合起点和两种结束。"""

        def __init__(self, branch, lagging, unblocked):
            super().__init__(branch)
            self.lagging = lagging
            self.unblocked = unblocked

        def submit(self, actions):
            self.actions = actions
            super().submit(actions)
            if self.branch != self.lagging and self.tick == 2:
                self.unblocked.set()

        def receive(self):
            if self.branch == self.lagging and self.tick == 1:
                assert self.unblocked.wait(timeout=3)
            rows = []
            for env_id, macro, delay in self.actions:
                obs = replace(
                    masked,
                    dense=(0.1 * (macro + delay + env_id),) * len(OBS.dense),
                    round_start=(self.tick + env_id) % 3 == 0,
                    forced=(self.tick + self.branch) % 3 == 0,
                )
                terminated = (self.tick + env_id + self.branch) % 7 == 0
                truncated = not terminated and (self.tick + env_id) % 4 == 0
                rows.append(
                    Transition(
                        env_id,
                        obs,
                        float(macro + delay),
                        1,
                        0 if terminated else 0.997,
                        terminated,
                        truncated,
                        obs if terminated or truncated else None,
                    )
                )
            return rows

    def collect(asynchronous, lagging=None):
        torch.manual_seed(273)
        model.load_state_dict(saved)
        order = [2, 0, 1] if asynchronous else [0, 1, 2]
        lanes = [j for i in order for j in (i * 2, i * 2 + 1)]
        unblocked = Event()
        shards = [
            Shard(Variable(i, lagging, unblocked), dict.fromkeys(range(i, i + 2), masked))
            for i in order
        ]
        collector = RolloutCollector(
            model, shards, 0.997, micro_batch=4, asynchronous=asynchronous, lane_order=lanes
        )
        batches = []
        for length in (3, 5, 2):
            batches.append(collector.collect(length))
            with torch.no_grad():
                model.value_head.get_parameter("bias").add_(0.3)
                model.macro_head.get_parameter("bias")[2].add_(0.4)
        restore = [lanes.index(i) for i in range(len(lanes))]
        return (
            batches,
            collector.hidden[restore],
            collector.pending_reset[restore],
            torch.rand(8, device=device),
        )

    reference, hidden, reset_state, rng = collect(False)
    actual, new_hidden, new_reset_state, new_rng = collect(True, 0)
    for old, new in zip(reference, actual):
        assert_same_batch(old, new)
    torch.testing.assert_close(new_hidden, hidden)
    assert torch.equal(new_reset_state, reset_state)
    assert torch.equal(new_rng, rng)
    reordered, reordered_hidden, reordered_reset, reordered_rng = collect(True, 2)
    for first, second in zip(actual, reordered):
        assert_same_batch(first, second, exact=True)
    assert torch.equal(reordered_hidden, new_hidden)
    assert torch.equal(reordered_reset, new_reset_state)
    assert torch.equal(reordered_rng, new_rng)


def test_ready_worker_advances_while_slowest_reply_is_pending():
    """快速分片的第二次动作可以解锁另一分片的首个回包。"""
    fast_progress = Event()

    class Uneven(Stub):
        def submit(self, actions):
            super().submit(actions)
            if self.branch == 1 and self.tick == 2:
                fast_progress.set()

        def receive(self):
            if self.branch == 0 and self.tick == 1:
                assert fast_progress.wait(timeout=3)
            return super().receive()

    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(
        model, [Shard(Uneven(i), {0: OBS}) for i in range(2)], 0.997, asynchronous=True
    ).collect(3)
    assert batch.reward.tolist() == [[1, 2]] * 3


def test_real_workers_preserve_trajectories_and_refill_with_reordered_lanes(monkeypatch):
    """两个 Node 工作进程在真实回包、超时和回填时保留旧采集器的逻辑轨迹。"""
    model = Policy(StateEncoder(("self", "actions"), 8))
    specs = [EpisodeSpec(seed, "lua", "normal") for seed in (11, 13, 15, 18)]

    with SubprocessWorkerPool(
        2,
        model.encoder.layout,
        worker_script=WORKER_SCRIPT,
        worker_args=["--deck-policy", "mainstream", "--external-reset"],
        horizon=2,
    ) as pool:

        def collect(order, asynchronous):
            torch.manual_seed(473)
            shards = pool.reset([specs[i] for i in order])
            lane_seeds = [[] for _ in order]
            count = 0

            def record_reset(worker, reset):
                def recorded(episodes):
                    for env_id, spec in episodes.items():
                        logical = order[worker * 2 + env_id]
                        lane_seeds[logical].append(spec.seed)
                    return reset(episodes)

                return recorded

            def refill():
                nonlocal count
                count += 1
                return replace(specs[count % len(specs)], seed=23 + count * 7)

            def swap(free):
                """故意调换同一步重置的环境，检查前后两段逻辑轨迹。"""
                placement = dict(zip(free, reversed(free)))
                before = list(order)
                for dest, source in placement.items():
                    order[dest] = before[source]
                return placement

            with monkeypatch.context() as patch:
                for index, client in enumerate(pool.clients):
                    patch.setattr(client, "reset", record_reset(index, client.reset))
                collector = RolloutCollector(
                    model,
                    shards,
                    0.997,
                    asynchronous=asynchronous,
                    lane_order=order,
                    refill=refill,
                    rebalance=swap if asynchronous else None,
                )
                batches = [collector.collect(4) for _ in range(2)]
            return batches, lane_seeds

        old, old_seeds = collect([0, 1, 2, 3], False)
        new, new_seeds = collect([2, 0, 3, 1], True)

    assert all(new_seeds) and new_seeds == old_seeds
    for reference, actual in zip(old, new):
        assert_same_batch(reference, actual)
        assert actual.metrics["advance_ms"] > 0
        assert 1 <= actual.metrics["worker_imbalance_ratio"] <= 2
