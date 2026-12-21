"""按来源、练习类别和双方角色建立索引，保留工作进程需要的原池行号。"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from hashlib import sha256
from random import Random
from typing import Any, NamedTuple, TypedDict


class SnapshotGroup(NamedTuple):
    source: str
    category: str
    character: int


def _eligible(
    rows: Sequence[Mapping[str, str]], source: str, category: str, target_char: int = 5
) -> list[tuple[SnapshotGroup, str]]:
    selected = [
        (
            SnapshotGroup(
                source, row.get("category") or "uncategorized", int(row.get("opponent", "5"))
            ),
            row["id"],
        )
        for row in rows
        if row["sourceType"] == source
        and (not category or row.get("category") == category)
        and int(row.get("targetChar", "5")) == target_char
    ]
    if rows and not selected:
        raise ValueError("No matching sourceType, category or target character")
    return selected


class SnapshotCoverage:
    """Count dispatched episodes and uniquely restored snapshots."""

    def __init__(self, fresh_ratio: float) -> None:
        self.fresh_ratio = fresh_ratio
        self.episodes = self.scheduled = self.matched = 0
        self.used: set[str] = set()

    def record(self, anchor: str | None, scheduled: bool) -> None:
        """仅在分配对局时计数。区分快照未匹配和主动新开局。"""
        self.episodes += 1
        self.scheduled += scheduled
        if anchor is not None:
            self.used.add(anchor)
            self.matched += 1

    def metrics(self) -> dict[str, float]:
        """在工作进程成功返回后统计。显式索引恢复失败会中止该批。"""
        return {
            "snapshot_restore_rate": self.matched / max(1, self.scheduled),
            "unique_snapshots_used": len(self.used),
            "snapshot_scheduled": self.scheduled,
            "snapshot_unmatched": self.scheduled - self.matched,
            "fresh_start_rate": 1 - self.matched / max(1, self.episodes),
        }


class SnapshotSampler(SnapshotCoverage):
    """先筛选训练角色，再按对手绑定的角色抽样。无匹配时明确计入缺失率。"""

    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        source: str,
        category: str,
        fresh_ratio: float,
        *,
        target_char: int = 5,
    ) -> None:
        super().__init__(fresh_ratio)
        self.groups: dict[int, list[str]] = {}
        for group, anchor in _eligible(rows, source, category, target_char):
            self.groups.setdefault(group.character, []).append(anchor)

    def sample(self, rng: Random, character: int | None) -> str | None:
        anchor, scheduled = self.draw(rng, character)
        self.record(anchor, scheduled)
        return anchor

    def draw(self, rng: Random, character: int | None) -> tuple[str | None, bool]:
        """脚本陪练可扮演池中任意角色。先选角色，再从对应组中均匀抽取。"""
        if not self.groups or rng.random() < self.fresh_ratio:
            return None, False
        if character is None:
            character = rng.choice(tuple(self.groups))
        choices = self.groups.get(character)
        return (rng.choice(choices) if choices else None), True


class SnapshotBagState(TypedDict):
    ids: list[str]
    cursor: int
    cycle: int
    rng_state: tuple[Any, ...]


class SnapshotBag:
    """Draw each ID once per permutation and keep a private random stream."""

    def __init__(self, ids: Sequence[str], seed: int) -> None:
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected nonempty unique snapshot IDs")
        self.ids = list(ids)
        self.cursor = self.cycle = 0
        self._rng = Random(seed)
        self._rng.shuffle(self.ids)

    @property
    def rng_state(self) -> tuple[Any, ...]:
        return self._rng.getstate()

    def reshuffle(self) -> None:
        if self.cursor != len(self.ids):
            raise ValueError("Cannot reshuffle a partially used SnapshotBag")
        self._rng.shuffle(self.ids)
        self.cursor = 0
        self.cycle += 1

    def draw(self) -> str:
        if self.cursor == len(self.ids):
            self.reshuffle()
        anchor = self.ids[self.cursor]
        self.cursor += 1
        return anchor

    def state_dict(self) -> SnapshotBagState:
        return {
            "ids": self.ids.copy(),
            "cursor": self.cursor,
            "cycle": self.cycle,
            "rng_state": self.rng_state,
        }

    def restore(self, state: SnapshotBagState) -> None:
        ids, cursor, cycle = state["ids"], state["cursor"], state["cycle"]
        if (
            len(ids) != len(self.ids)
            or set(ids) != set(self.ids)
            or not (0 <= cursor <= len(ids) and cycle >= 0)
        ):
            raise ValueError("SnapshotBag checkpoint does not match the bag")
        self._rng.setstate(state["rng_state"])
        self.ids, self.cursor, self.cycle = ids.copy(), cursor, cycle


class SnapshotSamplingState(TypedDict):
    pool_sha: str
    bags: dict[tuple[str, str, int], SnapshotBagState]
    pending: list[str]
    category_quotas: dict[str, float]
    character_quotas: dict[int, float]
    fresh_ratio: float
    coverage: dict[str, int]
    episodes: int
    scheduled: int


class QuotaSnapshotSampler(SnapshotCoverage):
    """Use quotas to order draws within a full coverage cycle."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        source: str,
        category: str,
        fresh_ratio: float,
        *,
        seed: int,
        pool_sha: str,
        target_char: int = 5,
        category_quotas: Mapping[str, float] | None = None,
        character_quotas: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(fresh_ratio)
        selected = _eligible(rows, source, category, target_char)
        self.by_id = {anchor: group for group, anchor in selected}
        if len(self.by_id) != len(selected):
            raise ValueError("Duplicate snapshot ID")
        self.pool_sha = (
            pool_sha
            or sha256(json.dumps([dict(row) for row in rows], sort_keys=True).encode()).hexdigest()
        )
        by_group: dict[SnapshotGroup, list[str]] = {}
        self.category_sizes: Counter[str] = Counter()
        self.character_sizes: Counter[int] = Counter()
        for group, anchor in selected:
            by_group.setdefault(group, []).append(anchor)
            self.category_sizes[group.category] += 1
            self.character_sizes[group.character] += 1
        rng = Random(seed)
        self.bags = {
            group: SnapshotBag(by_group[group], rng.getrandbits(64)) for group in sorted(by_group)
        }
        categories = category_quotas or {}
        characters = {int(key): value for key, value in (character_quotas or {}).items()}
        if categories.keys() - self.category_sizes.keys():
            raise ValueError("snapshotCategoryQuotas contains a category outside the snapshot pool")
        if characters.keys() - self.character_sizes.keys():
            raise ValueError(
                "snapshotCharacterQuotas contains a character outside the snapshot pool"
            )
        self.category_quotas = {
            key: categories.get(key, size) for key, size in self.category_sizes.items()
        }
        self.character_quotas = {
            key: characters.get(key, size) for key, size in self.character_sizes.items()
        }
        self.pending: set[str] = set()
        self.coverage: Counter[str] = Counter()

    def wants_snapshot(self, rng: Random) -> bool:
        return bool(self.bags) and rng.random() >= self.fresh_ratio

    def can_reserve(self) -> bool:
        """Lookahead can start the next cycle after the last reserved draw is dispatched."""
        return not self.pending or any(bag.cursor < len(bag.ids) for bag in self.bags.values())

    def reserve(self) -> tuple[str, int]:
        available = [group for group, bag in self.bags.items() if bag.cursor < len(bag.ids)]
        if not available:
            if self.pending or not self.bags:
                raise ValueError("No snapshot available for reservation")
            for bag in self.bags.values():
                bag.reshuffle()
            available = list(self.bags)
        category_draws: Counter[str] = Counter()
        character_draws: Counter[int] = Counter()
        for group, bag in self.bags.items():
            category_draws[group.category] += bag.cursor
            character_draws[group.character] += bag.cursor
        pick = min(
            available,
            key=lambda group: (
                (category_draws[group.category] + 1) / self.category_quotas[group.category],
                (character_draws[group.character] + 1) / self.character_quotas[group.character],
                group,
            ),
        )
        anchor = self.bags[pick].draw()
        self.pending.add(anchor)
        return anchor, pick.character

    def record(self, anchor: str | None, scheduled: bool) -> None:
        if anchor is not None:
            self.pending.remove(anchor)
            self.coverage[anchor] += 1
        super().record(anchor, scheduled)

    def metrics(self) -> dict[str, float]:
        metrics = super().metrics()
        metrics["snapshot_pool_size"] = len(self.by_id)
        metrics["snapshot_coverage_rate"] = len(self.used) / max(1, len(self.by_id))
        metrics["snapshot_duplicates"] = self.matched - len(self.used)
        metrics["snapshot_duplicate_rate"] = metrics["snapshot_duplicates"] / max(1, self.matched)
        unique: Counter[tuple[str, str | int]] = Counter()
        duplicates: Counter[tuple[str, str | int]] = Counter()
        for anchor, count in self.coverage.items():
            group = self.by_id[anchor]
            for key in (("category", group.category), ("character", group.character)):
                unique[key] += 1
                duplicates[key] += count - 1
        dimensions = (
            ("category", self.category_sizes.items()),
            ("character", self.character_sizes.items()),
        )
        for axis, sizes in dimensions:
            for value, size in sizes:
                covered = unique[axis, value]
                repeated = duplicates[axis, value]
                prefix = f"snapshot_{axis}"
                metrics[f"{prefix}_pool_size.{value}"] = size
                metrics[f"{prefix}_unique.{value}"] = covered
                metrics[f"{prefix}_coverage_rate.{value}"] = covered / size
                metrics[f"{prefix}_duplicates.{value}"] = repeated
                metrics[f"{prefix}_duplicate_rate.{value}"] = repeated / max(1, covered + repeated)
        return metrics

    def state_dict(self) -> SnapshotSamplingState:
        return {
            "pool_sha": self.pool_sha,
            "bags": {
                (group.source, group.category, group.character): bag.state_dict()
                for group, bag in self.bags.items()
            },
            "pending": sorted(self.pending),
            "category_quotas": self.category_quotas.copy(),
            "character_quotas": self.character_quotas.copy(),
            "fresh_ratio": self.fresh_ratio,
            "coverage": dict(self.coverage),
            "episodes": self.episodes,
            "scheduled": self.scheduled,
        }

    def restore(self, state: SnapshotSamplingState) -> None:
        if state["pool_sha"] != self.pool_sha:
            raise ValueError("Snapshot pool SHA mismatch on resume")
        if (
            state["category_quotas"] != self.category_quotas
            or state["character_quotas"] != self.character_quotas
            or state["fresh_ratio"] != self.fresh_ratio
            or state["bags"].keys() != self.bags.keys()
        ):
            raise ValueError("Snapshot quota configuration mismatch on resume")
        coverage = Counter(state["coverage"])
        pending = set(state["pending"])
        if (
            (coverage.keys() | pending) - self.by_id.keys()
            or any(v < 1 for v in coverage.values())
            or len(pending) != len(state["pending"])
            or not sum(coverage.values()) == state["scheduled"] <= state["episodes"]
        ):
            raise ValueError("Invalid snapshot coverage in checkpoint")
        if len({bag["cycle"] for bag in state["bags"].values()}) > 1:
            raise ValueError("Snapshot bags belong to different coverage cycles")
        for group, bag in self.bags.items():
            bag.restore(state["bags"][group])
            drawn = set(bag.ids[: bag.cursor])
            if any(
                coverage[anchor] + (anchor in pending) != bag.cycle + (anchor in drawn)
                for anchor in bag.ids
            ):
                raise ValueError("Snapshot reservations do not match bag positions")
        self.pending, self.coverage = pending, coverage
        self.used = set(coverage)
        self.matched = sum(coverage.values())
        self.episodes, self.scheduled = state["episodes"], state["scheduled"]
