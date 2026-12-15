import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("ml", "dashboard", "battle", "env", "scenarios", "macro", "features", "agents", "tools")
RULES = {
    "contracts": (*DOMAINS, "metrics"),
    "metrics": (*DOMAINS, "contracts"),
    "dashboard": (
        "ml.train",
        "ml.rollout",
        "ml.networks",
        "ml.sampling",
        "ml.datasets",
        "ml.eval",
        "battle",
        "env",
        "tools",
    ),
    "ml.networks": ("ml.train", "ml.rollout", "ml.eval"),
    "ml.rollout": ("ml.train", "ml.eval"),
    "ml.sampling": ("ml.train", "ml.eval"),
    "ml.train.ppo": ("ml.train.bc",),
    "ml.train.grpo": ("ml.train.bc",),
    "ml.train": ("ml.eval",),
    "ml.datasets": ("ml.eval",),
    "ml.reporting": ("ml.eval",),
    "ml.analyzers": ("ml.eval",),
    "ml": ("dashboard", "tools"),
}


def dependencies(tree: ast.AST, package: str) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                yield node.lineno, name.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for name in node.names:
                yield node.lineno, module + "." + name.name
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and ast.unparse(node.func) in {"importlib.import_module", "import_module", "__import__"}
        ):
            yield node.lineno, resolve_name(node.args[0].value, package)


def within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def test_python_boundaries() -> None:
    violations = []
    for domain in ("contracts", "metrics", "ml", "dashboard"):
        files = list((ROOT / domain).rglob("*.py"))
        assert files
        for file in files:
            relative = file.relative_to(ROOT)
            package = ".".join(relative.parent.parts)
            tree = ast.parse(file.read_text(encoding="utf-8-sig"), filename=str(file))
            for line, target in dependencies(tree, package):
                for prefix, forbidden in RULES.items():
                    if within(package, prefix) and any(within(target, p) for p in forbidden):
                        violations.append(f"{relative}:{line} -> {target}")
    assert not violations, violations


def test_relative_and_aliased_dependencies() -> None:
    tree = ast.parse(
        "from .. import bc as trainer\nfrom ...eval import metric\nimport dashboard.render as view"
    )
    assert list(dependencies(tree, "ml.train.ppo")) == [
        (1, "ml.train.bc"),
        (2, "ml.eval.metric"),
        (3, "dashboard.render"),
    ]


def test_shared_training_stages_do_not_require_the_league_entrypoint() -> None:
    """续训、计时和单项消融可独立运行，只有联盟负责组织代际对手。"""
    for file in (
        "ml/train/stages.py",
        "tools/bench_league.py",
        "tools/cycle_pair.py",
        "tools/mask_pair.py",
    ):
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8-sig"), filename=file)
        for line, target in dependencies(tree, ".".join(Path(file).parent.parts)):
            assert not within(target, "ml.train.league"), f"{file}:{line} -> {target}"
