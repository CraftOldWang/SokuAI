"""【ml/train/recipes/ 配方存档层】
将实际使用的配方按原有键序写入运行目录，便于复现实验。
TrainingRun 初始化时调用，写入前用配方解析器复核序列化结果。
"""

import json
from dataclasses import asdict
from pathlib import Path

from .schema import Recipe, parse_recipe


def write_snapshot(recipe: Recipe, run_dir: Path) -> Path:
    """将配方转成 JSON 后重新解析校验，创建目录并写出 recipe.snapshot.json，交回文件路径。"""
    text = json.dumps(asdict(recipe), indent=2, sort_keys=False, allow_nan=False) + "\n"
    parse_recipe(json.loads(text))
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "recipe.snapshot.json"
    path.write_text(text, encoding="utf8")
    return path
