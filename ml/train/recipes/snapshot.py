import json
from dataclasses import asdict
from pathlib import Path

from .schema import Recipe, parse_recipe


def write_snapshot(recipe: Recipe, run_dir: Path) -> Path:
    text = json.dumps(asdict(recipe), indent=2, sort_keys=True, allow_nan=False) + "\n"
    parse_recipe(json.loads(text))
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "recipe.snapshot.json"
    path.write_text(text, encoding="utf8")
    return path
