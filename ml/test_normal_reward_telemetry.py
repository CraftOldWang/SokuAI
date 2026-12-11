import numpy as np
import pytest

from behavior_telemetry import COUNTER_KEYS, REWARD_KEYS, WIRE, summarize_behavior


def test_named_reward_shares_reconcile_and_censored_bouts_have_no_win_denominator():
    totals = np.zeros(WIRE.size // 8)
    signed_start = len(COUNTER_KEYS)
    for channel, amount in {
        "damageDealt": 2.0,
        "damageTaken": -1.0,
        "selfGuardCrush": -0.2,
    }.items():
        index = REWARD_KEYS.index(channel)
        totals[signed_start + index] = amount
        totals[signed_start + len(REWARD_KEYS) + index] = abs(amount)
    base = dict(
        oppCharId=5,
        pool="anchor",
        dmgDealt=100,
        dmgTaken=40,
        rewardLedger={
            "guardCrush": [
                {"raw": 0, "credited": 0, "signed": 0.0},
                {"raw": 1, "credited": 1, "signed": -0.2},
            ]
        },
    )
    episodes = [
        dict(base, winner="truncated", matchCompleted=False),
        dict(base, winner="neural_p1", matchCompleted=True),
    ]
    values = np.array([0.0, 0.0])
    result = summarize_behavior(
        np.array([45, 45]),
        np.array([0, 2]),
        values,
        values,
        values,
        episodes,
        totals,
        {"approxKl": 0.0, "kl": 0.0, "bcForwardKl": 0.0},
        reward_profile="rival_normal_v3_3",
    )
    shares = result["rewardShares"]
    assert len(shares) == 10
    assert sum(row["signedMean"] for row in shares.values()) == pytest.approx(0.4)
    assert sum(row["absoluteShare"] for row in shares.values()) == pytest.approx(1.0)
    assert shares["damage"]["signedMean"] == 0.5
    assert result["unmappedRewardAbsolute"] == 0
    assert result["absoluteRewardTotal"] == pytest.approx(3.2)
    rival = result["byOpponent"]["5:anchor"]
    assert (rival["episodes"], rival["completedFreshMatches"], rival["winRate"]) == (2, 1, 1.0)
    assert rival["episodeRewardLedger"]["guardCrush"][1] == dict(raw=2, credited=2, signed=-0.4)
    totals[signed_start + len(REWARD_KEYS) + REWARD_KEYS.index("uncoveredCharge")] = 0.3
    with pytest.raises(ValueError, match="legacy-only shaping"):
        summarize_behavior(
            np.array([45, 45]),
            np.array([0, 2]),
            values,
            values,
            values,
            episodes,
            totals,
            {"approxKl": 0.0, "kl": 0.0, "bcForwardKl": 0.0},
            reward_profile="clean_v2",
        )
