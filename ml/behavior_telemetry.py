# 链路 4 · 训练端行为遥测。把 worker 计数、rollout 动作和已结束对局按对手汇总，输出宏执行、策略熵及奖励来源。
"""Rollout policy statistics and the worker's per-update behavior counters."""

import struct

import numpy as np

REWARD_KEYS = (
    "damageDealt",
    "damageTaken",
    "winBonus",
    "selfGuardCrush",
    "lowSpiritFlight",
    "limit100",
    "comboDrop",
    "techCatch",
    "punish",
    "guardCrush",
    "spiritDamage",
    "counterHit",
    "escapeCatch",
    "graze",
    "wastedSpell",
    "block",
    "counterTaken",
    "uncoveredCharge",
    "gapless236b",
    "gapped236",
    "chargedGuardCrush",
    "ordinaryGuardCrush",
    "limit100SpiritWaste",
    "remiliaReboundPunish",
    "remiliaReboundMiss",
    "rawAttackSpell",
    "rawChargeAttempt",
)
COUNTER_KEYS = (
    "totalMacros",
    "completed",
    "interrupted",
    "invalidCancel",
    "charged3ATotal",
    "uncoveredCharged3A",
    "spell603_604Total",
    "spell603_604ChipOnly",
    "b236Count",
    "c236Count",
    "b236GapCount",
    "c236GapCount",
    "airJ6cGapCount",
    "selfGuardCrushCount",
    "fightingFrames",
    "lowSpiritFlightFrames",
    "clone602Casts",
    "clone602ActiveFrames",
    "clone602Damage",
    "clone602GuardCrushes",
    "clone605Casts",
    "clone605ActiveFrames",
    "clone605Damage",
    "clone605GuardCrushes",
    "airJ6cContacts",
    "charged6ATotal",
    "uncoveredCharged6A",
    "chargedGuardCrush",
    "ordinaryGuardCrush",
    "limit100SpiritWaste",
    "remiliaReboundPunish",
    "remiliaReboundMiss",
    "spell603_604Whiffs",
    "spell603_604Confirmed",
    "spell603_604TrueHit",
    "spell603_604GuardCrush",
)
BUCKETS = (
    "other",
    "lua",
    "anchor",
    "selfplay",
    "human-bc",
    "defense-sparring",
    "always-tech",
    "tech_reactive",
    "iron_turtle",
    "remilia_22b",
    "easy",
    "normal",
    "hard",
    "super",
    "human",
)
# 顺序与 JS 一致：计数器、各通道有符号奖励、各通道绝对值，全部为小端双精度数。
WIRE = struct.Struct(f"<{len(COUNTER_KEYS) + 2 * len(REWARD_KEYS)}d")


def masked_entropy_norm(log_probs, legal, probabilities=None):
    """A singleton mask contributes no sample, represented by NaN until aggregation."""
    count = legal.sum(-1)
    probabilities = log_probs.exp() if probabilities is None else probabilities
    entropy = -(probabilities * log_probs.masked_fill(~legal, 0)).sum(-1)
    return (
        (entropy / count.clamp_min(2).float().log())
        .clamp(0, 1)
        .masked_fill(count < 2, float("nan"))
    )


def episode_opponent(episode):
    bucket = episode["pool"]
    difficulty = episode.get("difficulty")
    if bucket == "lua" and difficulty in BUCKETS:
        bucket = difficulty
    return 20 * (BUCKETS.index(bucket) if bucket in BUCKETS else 0) + episode["oppCharId"]


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def top2(actions):
    counts = np.bincount(actions)
    counts[:1] = 0  # WAIT is excluded from the ranking and its denominator.
    selected = sorted(np.flatnonzero(counts).tolist(), key=lambda macro: -counts[macro])[:2]
    return ratio(int(counts[selected].sum()), int(counts.sum())), selected


def mean_entropy(entropy):
    samples = entropy[np.isfinite(entropy)]
    return round(float(samples.mean()), 6) if samples.size else None


NORMAL_REWARD_CHANNELS = {
    "damage": ("damageDealt", "damageTaken"),
    "match": ("winBonus",),
    "punish": ("punish",),
    "counterHit": ("counterHit", "counterTaken"),
    "guardCrush": ("guardCrush", "selfGuardCrush"),
    "spiritDamage": ("spiritDamage",),
    "limit100": ("limit100",),
    "comboDrop": ("comboDrop",),
    "lowSpiritFlight": ("lowSpiritFlight",),
    "rawSpellWhiff": ("rawAttackSpell",),
}


def summarize_behavior(
    opponents, actions, entropy, returns, residual, episodes, totals, stats, reward_profile="legacy"
):
    opponents, actions, entropy, returns, residual = (
        x.ravel() for x in (opponents, actions, entropy, returns, residual)
    )
    finished = {}
    match_counts = {}
    episode_ledgers = {}
    for episode in episodes:
        code = episode_opponent(episode)
        count, wins, damage = finished.get(code, (0, 0, 0))
        finished[code] = (
            count + 1,
            wins + (episode["winner"] == "neural_p1"),
            damage + episode["dmgDealt"] - episode["dmgTaken"],
        )
        if reward_profile != "legacy":
            match_counts[code] = match_counts.get(code, 0) + int(
                episode.get("matchCompleted", False)
            )
            grouped = episode_ledgers.setdefault(code, {})
            for key, actors in episode.get("rewardLedger", {}).items():
                row = grouped.setdefault(
                    key, [{"raw": 0, "credited": 0, "signed": 0} for _ in range(2)]
                )
                for dest, source in zip(row, actors):
                    for field in dest:
                        dest[field] += source[field]
    by_opponent = {}
    for code in sorted(set(np.unique(opponents).tolist()) | finished.keys()):
        selected = opponents == code
        count, wins, damage = finished.get(code, (0, 0, 0))
        variance = float(returns[selected].var()) if selected.any() else 0.0
        share, macros = top2(actions[selected])
        bucket, char = divmod(code, 20)
        by_opponent[f"{char}:{BUCKETS[bucket]}"] = {
            "episodes": count,
            "winRate": ratio(wins, count),
            "meanDmgDiff": ratio(damage, count),
            "steps": int(selected.sum()),
            "explainedVariance": round(1 - float(residual[selected].var()) / variance, 6)
            if variance >= 1e-12
            else None,
            "maskedEntropyNorm": mean_entropy(entropy[selected]),
            "top2ActionShare": share,
            "top2Macros": macros,
        }
        if reward_profile != "legacy":
            entry = by_opponent[f"{char}:{BUCKETS[bucket]}"]
            entry["completedFreshMatches"] = match_counts.get(code, 0)
            entry["winRate"] = ratio(wins, entry["completedFreshMatches"])
            entry["episodeRewardLedger"] = episode_ledgers.get(code, {})
    counts = dict(zip(COUNTER_KEYS, map(int, totals)))
    macros = counts.pop("totalMacros")
    macro_health = {"totalMacros": macros}
    for key in ("completed", "interrupted", "invalidCancel"):
        macro_health[f"{key}Rate"] = ratio(counts.pop(key), macros)
    counts["c236ToB236Ratio"] = ratio(counts["c236Count"], counts["b236Count"])
    counts["airJ6cGapRate"] = ratio(counts["airJ6cGapCount"], counts["airJ6cContacts"])
    counts["lowSpiritFlightFrameFrac"] = ratio(
        counts.pop("lowSpiritFlightFrames"), counts.pop("fightingFrames")
    )
    signed, absolute = np.split(totals[len(COUNTER_KEYS) :], 2)
    absolute_total = float(absolute.sum())
    reward_shares = {
        key: {
            "signedMean": float(mean) / len(actions),
            "absoluteShare": float(magnitude) / absolute_total if absolute_total else 0.0,
        }
        for key, mean, magnitude in zip(REWARD_KEYS, signed, absolute)
    }
    # 命名配置将传输通道映射回奖励项；发现映射外的非零绝对奖励即报错，以便定位混入的旧塑形项。
    coverage = {}
    if reward_profile != "legacy":
        mapped = {channel for channels in NORMAL_REWARD_CHANNELS.values() for channel in channels}
        uncovered = sum(
            float(value) for key, value in zip(REWARD_KEYS, absolute) if key not in mapped
        )
        coverage = {"absoluteRewardTotal": absolute_total, "unmappedRewardAbsolute": uncovered}
        if uncovered != 0:
            raise ValueError("Named reward ledger received legacy-only shaping")
        reward_shares = {
            key: {
                field: sum(reward_shares[channel][field] for channel in channels)
                for field in ("signedMean", "absoluteShare")
            }
            for key, channels in NORMAL_REWARD_CHANNELS.items()
        }
    return {
        "byOpponent": by_opponent,
        **coverage,
        "global": {
            "maskedEntropyNorm": mean_entropy(entropy),
            "top2ActionShare": top2(actions)[0],
            "ppoApproxKl": stats["approxKl"],
            "bcPriorKl": stats["kl"],
            "bcForwardKl": stats["bcForwardKl"],
        },
        "macroHealth": macro_health,
        "badHabits": counts,
        "rewardShares": reward_shares,
    }
