#!/usr/bin/env python3
"""Check that a change brings a test that fails without it.

Kasal is built contract first, then tests, then code (CLAUDE.md, "How we build").
A test written after the code can pass whatever the code does, and nobody sees
it. So this runs the changed tests against the OLD code: at least one has to
fail there, on each side (backend, frontend) whose code changed.

    uv run python check_tests_first.py --base <branch the change goes into>

Work that is not committed yet is included. A change with nothing to test
(formatting, code that only moved) says so in its commit message, and the
reason then covers the files of that commit:

    Tests-First: not needed - <reason>
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = "src/backend/"
FRONTEND = "src/frontend/"

_BACKEND_SOURCE = re.compile(
    r"(src/backend/src/|packaging/).+\.py|src/(backend/)?[^/]+\.py"
)
_FRONTEND_TEST = re.compile(r"src/frontend/src/(.+\.test\w*\.tsx?|(.+/)?__mocks__/.+)")
_FRONTEND_SOURCE = re.compile(r"src/frontend/src/.+(?<!\.d)\.tsx?")
_RUNNABLE = re.compile(r"(.*/)?test_[^/]*\.py|.+\.test\.tsx?")
_REASON = re.compile(r"not needed\s*[-:–—]+\s*\S", re.IGNORECASE)
_PYTEST_FAILURE = re.compile(r"^(?:FAILED|ERROR) (\S+?\.py)", re.MULTILINE)


def kind_of(path: str) -> str | None:
    """``source``, ``test`` (a test or what only tests use), or neither."""
    if path.startswith("src/backend/tests/") or _FRONTEND_TEST.fullmatch(path):
        return "test"
    if _BACKEND_SOURCE.fullmatch(path) or _FRONTEND_SOURCE.fullmatch(path):
        return "source"
    return None


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _files(root: Path, *arguments: str) -> set[str]:
    return set(_git(root, *arguments).splitlines())


def _explained(root: Path, base: str, uncommitted: set[str]) -> set[str]:
    """The files changed only by commits that say why they need no test."""
    explained: set[str] = set()
    other = set(uncommitted)
    trailer = "--format=%(trailers:key=Tests-First,valueonly)"
    for commit in _git(root, "rev-list", "--no-merges", f"{base}..HEAD").split():
        reason = _git(root, "show", "-s", trailer, commit)
        names = _files(root, "diff-tree", "--no-commit-id", "--name-only", "-r", commit)
        (explained if _REASON.search(reason) else other).update(names)
    return explained - other


@contextmanager
def _old_code(root: Path, base: str, tests: Sequence[str]) -> Iterator[Path]:
    """The old code in a folder of its own, with the changed tests put into it."""
    folder = Path(tempfile.mkdtemp(prefix="kasal-old-code-"))
    old = folder / "code"
    try:
        _git(root, "worktree", "add", "--quiet", "--detach", str(old), base)
        for path in tests:
            (old / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, old / path)
        yield old
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(old)],
            cwd=root,
            capture_output=True,
        )
        shutil.rmtree(folder, ignore_errors=True)


def _failing_backend(old: Path, files: Sequence[str]) -> set[str]:
    command = [sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider"]
    command.append("--continue-on-collection-errors")
    if len(files) > 3:
        command += ["-n", "4", "--dist", "loadfile"]
    # A pytest that started this one must not pass its own settings on.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_"))}
    done = subprocess.run(
        [*command, *(path.removeprefix(BACKEND) for path in files)],
        cwd=old / BACKEND,
        env=env,
        capture_output=True,
        text=True,
    )
    if done.returncode not in (0, 1):
        sys.exit(f"pytest could not run on the old code:\n{done.stdout}{done.stderr}")
    return {BACKEND + path for path in _PYTEST_FAILURE.findall(done.stdout)}


def failing_in_vitest_report(report: Path, files: Sequence[str]) -> set[str]:
    results = json.loads(report.read_text())["testResults"]
    failed = [row["name"] for row in results if row["status"] == "failed"]
    return {path for path in files if any(name.endswith(path) for name in failed)}


def _failing_frontend(root: Path, old: Path, files: Sequence[str]) -> set[str]:
    modules = root / FRONTEND / "node_modules"
    if not modules.is_dir():
        sys.exit("run `npm ci` in src/frontend first: its tests have to run")
    (old / FRONTEND / "node_modules").symlink_to(modules, target_is_directory=True)
    report = old.parent / "vitest.json"
    command = ["npx", "vitest", "run", "--testTimeout=30000", "--reporter=json"]
    done = subprocess.run(
        [
            *command,
            f"--outputFile={report}",
            *(path.removeprefix(FRONTEND) for path in files),
        ],
        cwd=old / FRONTEND,
        capture_output=True,
        text=True,
    )
    if not report.is_file():
        sys.exit(f"vitest could not run on the old code:\n{done.stdout}{done.stderr}")
    return failing_in_vitest_report(report, files)


def _verdict(root: Path, base: str, side: str, changed: set[str]) -> bool:
    """Say how the tests of one side do on the old code; False when it is not enough."""
    name = "frontend" if side == FRONTEND else "backend"
    tests = sorted(
        path
        for path in changed
        if kind_of(path) == "test" and path.startswith(FRONTEND) == (side == FRONTEND)
    )
    runnable = [path for path in tests if _RUNNABLE.fullmatch(path)]
    if not runnable:
        print(f"{name}: no test was added or changed.")
        return False
    with _old_code(root, base, tests) as old:
        failing = (
            _failing_frontend(root, old, runnable)
            if side == FRONTEND
            else _failing_backend(old, runnable)
        )
    print(
        f"{name}: {len(failing)} of {len(runnable)} changed test files "
        "fail on the old code."
    )
    passing = [path for path in runnable if path not in failing]
    if passing:
        print("  These pass there too, so they do not show that the change works:")
        print("\n".join(f"    {path}" for path in passing))
    return bool(failing)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="the branch the change goes into")
    given = parser.parse_args(argv).base
    try:
        base = _git(root, "merge-base", given, "HEAD").strip()
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot compare with {given!r}: {error.stderr.strip()}")

    untracked = _files(root, "ls-files", "--others", "--exclude-standard")
    changed = _files(root, "diff", "--name-only", "--diff-filter=d", base) | untracked
    uncommitted = _files(root, "diff", "--name-only", "HEAD") | untracked
    sources = {path for path in changed if kind_of(path) == "source"}
    sources -= _explained(root, base, uncommitted)

    enough = True
    for side in (BACKEND, FRONTEND):
        needs_test = sorted(
            path for path in sources if path.startswith(FRONTEND) == (side == FRONTEND)
        )
        if needs_test and not _verdict(root, base, side, changed):
            enough = False
            print("  Changed code that needs a test which fails without it:")
            print("\n".join(f"    {path}" for path in needs_test))
    if not sources:
        print("No changed code needs a test.")
    return 0 if enough else 1


if __name__ == "__main__":
    sys.exit(main())
