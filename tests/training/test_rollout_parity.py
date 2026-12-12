from dataclasses import replace

import pytest
import torch
from training_fixtures import OBS, Stub, WIDTH, TOKENS
from ml.networks import Policy, StateEncoder
from ml.rollout import Observation, RolloutCollector, Shard, Transition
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
