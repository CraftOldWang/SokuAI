"""Format unstaged changes made during a single, non-overlapping Codex turn."""

import difflib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".format-cache"
SOURCES = [
    ":(glob)analysis/**/*.mjs",
    ":(glob)battle/**/*.mjs",
    ":(glob)ml/**/*.mjs",
    ":(glob)tests/**/*.mjs",
    "tools/replay-video/convert.mjs",
    ":(glob)ml/**/*.py",
    ":(glob)tests/**/*.py",
    ":(exclude,glob)analysis/headless*.mjs",
]


def run(args, source=None):
    result = subprocess.run(
        args, input=source, capture_output=True, cwd=ROOT, timeout=10, check=True
    )
    return result.stdout.decode("utf-8")


def files(*args):
    output = run(["git", "--no-optional-locks", *args, "-z", "--", *SOURCES])
    return set(output.split("\0")) - {""}


def read(name):
    path = ROOT / name
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        return None
    return path.read_bytes().decode("utf-8")


def format_changes(name, old, current):
    lines = current.splitlines(keepends=True)
    if old is None:
        ranges = [(0, len(lines))]
    else:
        edits = difflib.SequenceMatcher(
            None, old.splitlines(), current.splitlines(), autojunk=False
        )
        ranges = [(a, b) for tag, _, _, a, b in edits.get_opcodes() if tag != "equal" and b > a]

    result = current
    # Work backwards so earlier offsets survive inserted line breaks.
    for start, end in reversed(ranges):
        prefix = "".join(lines[:start])
        selection = "".join(lines[start:end])
        if not result.startswith(prefix + selection):
            continue  # A later range already expanded into this statement.
        if name.endswith(".py"):
            args = [
                "uv",
                "run",
                "--offline",
                "--cache-dir",
                str(CACHE / "uv"),
                "--no-project",
                "--with",
                "ruff==0.17.6",
                "ruff",
                "format",
                "--stdin-filename",
                name,
            ]
            if old is not None:
                column = len(lines[end - 1].rstrip("\r\n")) + 1
                args += ["--range", f"{start + 1}:1-{end}:{column}"]
            args.append("-")
        else:
            args = ["node", "node_modules/prettier/bin/prettier.cjs", "--stdin-filepath", name]
            if old is not None:
                # Prettier offsets count UTF-16 code units, including CRLF.
                first = len(prefix.encode("utf-16-le")) // 2
                last = first + len(selection.rstrip("\r\n").encode("utf-16-le")) // 2
                args += ["--range-start", str(first), "--range-end", str(last)]
        result = run(args, result.encode("utf-8"))
        if current.strip() and not result.strip():
            raise ValueError("Formatter returned empty output")
    return result


def replace_if_current(name, current, formatted):
    path = ROOT / name
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        temporary.write_bytes(formatted.encode("utf-8"))
        temporary.chmod(path.stat().st_mode)
        if read(name) == current:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def start(db, key):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM turns WHERE session=? AND turn=?", key).fetchone():
            return
        # Recover an interrupted session whose cleanup hook never ran.
        db.execute("DELETE FROM turns WHERE session=? OR started<?", (key[0], time.time() - 86400))
        if db.execute("SELECT 1 FROM turns").fetchone():
            db.execute("UPDATE turns SET baseline=NULL")
            baseline = None
        else:
            names = files("ls-files", "--cached", "--others", "--exclude-standard")
            before = {name: read(name) for name in names}
            baseline = zlib.compress(json.dumps(before, ensure_ascii=False).encode(), 1)
        db.execute("INSERT INTO turns VALUES (?, ?, ?, ?)", (*key, baseline, time.time()))


def stop(db, key):
    query = "SELECT baseline FROM turns WHERE session=? AND turn=?"
    row = db.execute(query, key).fetchone()
    if not row or row[0] is None:
        return
    before = json.loads(zlib.decompress(row[0]))
    names = files("diff", "--name-only") | files("ls-files", "--others", "--exclude-standard")
    staged = files("diff", "--cached", "--name-only")
    failures = []
    for name in sorted(names - staged):
        current = read(name)
        if current is None or current == before.get(name):
            continue
        try:
            formatted = format_changes(name, before.get(name), current)
            if formatted == current:
                continue
            with db:
                db.execute("BEGIN IMMEDIATE")
                active = db.execute(
                    "SELECT 1 FROM turns WHERE session=? AND turn=? AND baseline IS NOT NULL", key
                ).fetchone()
                if not active:
                    return
                if name not in files("diff", "--cached", "--name-only"):
                    replace_if_current(name, current, formatted)
        except (OSError, subprocess.SubprocessError, ValueError):
            failures.append(name)
    if failures:
        print(json.dumps({"systemMessage": "Formatting failed: " + ", ".join(failures[:5])}))


def main():
    event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    if event.get("permission_mode") == "plan":
        return
    key = (event["session_id"], event["turn_id"])
    CACHE.mkdir(exist_ok=True)
    db = sqlite3.connect(CACHE / "format-turns.sqlite")
    db.execute(
        "CREATE TABLE IF NOT EXISTS turns (session TEXT PRIMARY KEY, turn TEXT, baseline BLOB, started REAL)"
    )
    if event["hook_event_name"] == "UserPromptSubmit":
        start(db, key)
    else:
        try:
            if event["hook_event_name"] == "Stop":
                stop(db, key)
        finally:
            with db:
                db.execute("DELETE FROM turns WHERE session=? AND turn=?", key)


if __name__ == "__main__":
    main()
