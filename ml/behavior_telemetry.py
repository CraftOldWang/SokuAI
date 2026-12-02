"""Rollout policy statistics and the worker's per-update behavior counters."""

import struct

import numpy as np

REWARD_KEYS = (
    "damageDealt", "damageTaken", "winBonus", "selfGuardCrush", "lowSpiritFlight",
    "limit100", "comboDrop", "techCatch", "punish", "guardCrush", "spiritDamage",
    "counterHit", "escapeCatch", "graze", "wastedSpell", "block", "counterTaken",
    "uncoveredCharge", "gapless236b", "gapped236",
    "chargedGuardCrush", "ordinaryGuardCrush", "limit100SpiritWaste", "remiliaReboundPunish", "remiliaReboundMiss",
)
COUNTER_KEYS = (
    "totalMacros", "completed", "interrupted", "invalidCancel", "charged3ATotal",
    "uncoveredCharged3A", "spell603_604Total", "spell603_604ChipOnly", "b236Count",
    "c236Count", "b236GapCount", "c236GapCount", "airJ6cGapCount", "selfGuardCrushCount",
    "fightingFrames", "lowSpiritFlightFrames",
    "clone602Casts", "clone602ActiveFrames", "clone602Damage", "clone602GuardCrushes",
    "clone605Casts", "clone605ActiveFrames", "clone605Damage", "clone605GuardCrushes",
    "airJ6cContacts", "charged6ATotal", "uncoveredCharged6A", "chargedGuardCrush", "ordinaryGuardCrush",
    "limit100SpiritWaste", "remiliaReboundPunish", "remiliaReboundMiss", "spell603_604Whiffs",
)
BUCKETS = ("other", "lua", "anchor", "selfplay", "human-bc", "defense-sparring",
           "always-tech", "tech_reactive", "iron_turtle", "remilia_22b", "easy", "normal", "hard", "super", "human")
WIRE = struct.Struct(f"<{len(COUNTER_KEYS) + 2 * len(REWARD_KEYS)}d")


def masked_entropy_norm(log_probs, legal, probabilities=None):
    """A singleton mask contributes no sample, represented by NaN until aggregation."""
    count = legal.sum(-1)
    probabilities = log_probs.exp() if probabilities is None else probabilities
    entropy = -(probabilities * log_probs.masked_fill(~legal, 0)).sum(-1)
    return (entropy / count.clamp_min(2).float().log()).clamp(0, 1).masked_fill(count < 2, float("nan"))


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


def summarize_behavior(opponents, actions, entropy, returns, residual, episodes, totals, stats):
    opponents, actions, entropy, returns, residual = (x.ravel() for x in (opponents, actions, entropy, returns, residual))
    finished = {}
    for episode in episodes:
        code = episode_opponent(episode)
        count, wins, damage = finished.get(code, (0, 0, 0))
        finished[code] = (count + 1, wins + (episode["winner"] == "neural_p1"),
                          damage + episode["dmgDealt"] - episode["dmgTaken"])
    by_opponent = {}
    for code in sorted(set(np.unique(opponents).tolist()) | finished.keys()):
        selected = opponents == code
        count, wins, damage = finished.get(code, (0, 0, 0))
        variance = float(returns[selected].var()) if selected.any() else 0.
        share, macros = top2(actions[selected])
        bucket, char = divmod(code, 20)
        by_opponent[f"{char}:{BUCKETS[bucket]}"] = {
            "episodes": count, "winRate": ratio(wins, count), "meanDmgDiff": ratio(damage, count),
            "steps": int(selected.sum()),
            "explainedVariance": round(1 - float(residual[selected].var()) / variance, 6) if variance >= 1e-12 else None,
            "maskedEntropyNorm": mean_entropy(entropy[selected]), "top2ActionShare": share, "top2Macros": macros,
        }
    counts = dict(zip(COUNTER_KEYS, map(int, totals)))
    macros = counts.pop("totalMacros")
    macro_health = {"totalMacros": macros}
    for key in ("completed", "interrupted", "invalidCancel"):
        macro_health[f"{key}Rate"] = ratio(counts.pop(key), macros)
    counts["c236ToB236Ratio"] = ratio(counts["c236Count"], counts["b236Count"])
    counts["airJ6cGapRate"] = ratio(counts["airJ6cGapCount"], counts["airJ6cContacts"])
    counts["lowSpiritFlightFrameFrac"] = ratio(counts.pop("lowSpiritFlightFrames"), counts.pop("fightingFrames"))
    signed, absolute = np.split(totals[len(COUNTER_KEYS):], 2)
    absolute_total = float(absolute.sum())
    reward_shares = {key: {"signedMean": float(mean) / len(actions),
                           "absoluteShare": float(magnitude) / absolute_total if absolute_total else 0.}
                     for key, mean, magnitude in zip(REWARD_KEYS, signed, absolute)}
    return {
        "byOpponent": by_opponent,
        "global": {"maskedEntropyNorm": mean_entropy(entropy), "top2ActionShare": top2(actions)[0],
                   "ppoApproxKl": stats["approxKl"], "bcPriorKl": stats["kl"], "bcForwardKl": stats["bcForwardKl"]},
        "macroHealth": macro_health, "badHabits": counts, "rewardShares": reward_shares,
    }
