"""统一训练命令行，按配方选择 BC、PPO 或 GRPO。"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ml.datasets import BCDataset

from .bc.trainer import train_updates
from .online import train_online
from .recipes import parse_recipe
from .run import FailedBcGate, TrainingRun, resolve_device
from .throttle import add_thread_limits, apply_threads, quiet_limits


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive thread count")
    return number


def main(argv: list[str] | None = None) -> None:
    """覆盖项按 JSON 解析，普通字符串和文件路径可直接填写。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--resume",
        type=Path,
        help="restore the checkpoint and add the configured number of updates",
    )
    source.add_argument("--init-weights", type=Path)
    parser.add_argument("--quiet", action="store_true")
    add_thread_limits(parser, _positive_int)
    parser.add_argument("--override", action="append", default=[], metavar="key=value")
    args = parser.parse_args(argv)
    raw = json.loads(args.recipe.read_text(encoding="utf-8-sig"))
    for option in args.override:
        key, sep, value = option.partition("=")
        if not sep or not key:
            parser.error("Expected --override key=value")
        try:
            raw[key] = json.loads(value)
        except json.JSONDecodeError:
            raw[key] = value
    if args.init_weights:
        raw["initWeights"] = str(args.init_weights)
    recipe = parse_recipe(raw)
    explicit_threads = args.torch_threads is not None or args.torch_interop_threads is not None
    flags = 0
    if args.quiet:
        recipe = replace(
            recipe, workers=min(4, recipe.workers), quietCooldownMs=recipe.quietCooldownMs or 150
        )
        flags = quiet_limits(resolve_device(recipe), args.torch_threads, args.torch_interop_threads)
    elif explicit_threads:
        workers = 0 if recipe.algorithm == "bc" else recipe.workers
        apply_threads(
            resolve_device(recipe), workers, args.torch_threads, args.torch_interop_threads
        )
    if recipe.algorithm == "bc" and not recipe.datasetPath:
        parser.error("BC requires datasetPath")
    try:
        run = TrainingRun(recipe.algorithm, recipe, args.out, resume=args.resume)
    except FailedBcGate as error:
        parser.error(str(error))
    if recipe.algorithm == "bc":
        root = Path(recipe.datasetPath)
        data = BCDataset.load(
            root,
            block_ids=recipe.blockIds,
            basic_hold_cadence=recipe.basicHoldCadence,
            hold_cadence=recipe.holdCadence,
            cycle_head=recipe.cycleHead,
            join_rounds=not recipe.recurrentSemantics["resetOnRound"],
            macro_mode=recipe.macroMode,
            char_id=recipe.charId,
        )
        episodes = json.loads((root / "meta.json").read_text(encoding="utf8"))["episodes"]
        train = data.partition(episodes, "train", recipe.seed)
        val = data.partition(episodes, "val", recipe.seed) if train is not data else None
        del data
        train_updates(run, train, val)
    elif args.quiet or explicit_threads:
        train_online(run, flags, threads_configured=True)
    else:
        train_online(run, flags)
    if not args.quiet:
        print(f"{recipe.algorithm} step {run.step}  {args.out / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
