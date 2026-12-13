"""按来源、练习类别和双方角色建立索引，保留工作进程需要的原池行号。"""

from collections.abc import Mapping, Sequence
from random import Random


class SnapshotSampler:
    """训练方固定妖梦，按对手绑定的角色抽样。无匹配时明确计入缺失率。"""

    def __init__(
        self, rows: Sequence[Mapping[str, str]], source: str, category: str, fresh_ratio: float
    ):
        self.groups: dict[int, list[str]] = {}
        for row in rows:
            if row["sourceType"] != source or (category and row.get("category") != category):
                continue
            if int(row.get("targetChar", "5")) == 5:
                self.groups.setdefault(int(row.get("opponent", "5")), []).append(row["id"])
        if rows and not self.groups:
            raise ValueError("No matching sourceType, category or target character")
        self.fresh_ratio = fresh_ratio
        self.episodes = self.scheduled = self.matched = 0
        self.used: set[str] = set()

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
