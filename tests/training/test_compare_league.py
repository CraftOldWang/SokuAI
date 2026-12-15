import copy
import json

import pytest

from tools.compare_league import compare, complete, summarize


def test_double_knockout_advances_both_scores_but_is_not_a_round_win():
    game = {
        "settings": {},
        "rival": "v43",
        "charId": 5,
        "actorSha": "a",
        "randomSeed": 307001,
        "side": 1,
        "outcome": "loss",
        "stop": "match-complete",
        "stats": {},
        "rounds": [
            {"ko": True, "score": [0, 1], "net": -6521, "frames": 3829},
            {"ko": True, "score": [1, 2], "net": 0, "frames": 4400},
        ],
    }
    jobs = complete({"settings": {}, "jobs": [game]})
    result = summarize(jobs, list(jobs), jobs)["counts"]
    assert result["wins"] == 0
    assert result["lateDraws"] == 1 and result.get("lateWins", 0) == 0


def test_only_scores_shared_completed_seat_pairs(tmp_path):
    settings = {"schemaVersion": 2, "panelSha": "a", "games": 4, "seed": 17, "temp": 0}
    jobs = [
        {
            "settings": settings,
            "rival": "test",
            "charId": 1,
            "actorSha": None,
            "randomSeed": seed,
            "side": seat,
            "outcome": "loss",
            "stop": "match-complete",
            "stats": {"cycleReceipt": 1},
            "rounds": [{"ko": True, "score": [0, w], "net": -20, "frames": 10} for w in (1, 2)],
        }
        for seed in (17, 18)
        for seat in (0, 1)
    ]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()

    def save(path, items):
        (path / "results.json").write_text(
            json.dumps({"settings": settings, "invalid": [], "jobs": items})
        )

    save(a, jobs)
    modified = copy.deepcopy(jobs)
    modified[1]["outcome"] = "win"
    modified[1]["rounds"][1]["score"] = [1, 1]
    modified[1]["rounds"].append({"ko": True, "score": [2, 1], "net": 100, "frames": 100})
    modified[3]["outcome"] = "truncated"
    save(b, modified)
    result = compare([a, b])
    assert result[str(a)]["omittedComplete"] == 2
    assert result[str(b)]["cutoffs"] == 1
    assert result[str(b)]["omittedComplete"] == 1
    assert len(result[str(b)]["gains"]) == 1
    assert result[str(b)]["counts"] == {
        "games": 2,
        "wins": 1,
        "firstRounds": 2,
        "firstWins": 0,
        "lateRounds": 3,
        "lateWins": 2,
        "firstLoss": 2,
        "comeback": 1,
        "net": 20,
        "frames": 140,
        "cycleReceipt": 2,
    }
    modified[1]["outcome"] = "loss"
    save(b, modified)
    with pytest.raises(ValueError, match="outcome"):
        compare([a, b])
    settings["temp"] = 0.55
    save(b, jobs)
    with pytest.raises(ValueError, match="temp"):
        compare([a, b])
