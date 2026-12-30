#!/usr/bin/env python3
"""Check that no code file has more than 800 lines (CLAUDE.md, "File Size Limits").

    python3 check_file_sizes.py                    # the files as they are now
    python3 check_file_sizes.py <commit>...        # the files of these commits
    python3 check_file_sizes.py --new <commit>...  # only what they bring

It covers all code of the repository, tests included. The size ratchet
(``tests/unit/architecture/test_size_ratchet.py``) uses it in CI. The pre-push
hook (``.githooks/pre-push``) runs it with ``--new``: a push answers for the
files changed by commits that no server has yet, so a branch of somebody else
can be pushed on whatever is in it.

It needs git and any Python 3.9 or newer, so the hook works without the
backend's environment.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 800
CODE = frozenset(
    (".py", ".ts", ".tsx", ".js", ".jsx", ".cjs", ".mjs", ".sh", ".css", ".sql")
)
_SYMLINK = b"120000"


def is_code(path: str) -> bool:
    return PurePosixPath(path).suffix in CODE


def _git(root: Path, *arguments: str, stdin: bytes = b"") -> bytes:
    done = subprocess.run(
        ["git", *arguments], cwd=root, input=stdin, capture_output=True
    )
    if done.returncode:
        reason = done.stderr.decode(errors="replace").strip()
        sys.exit(f"git {' '.join(arguments)}: {reason}")
    return done.stdout


def _now(root: Path) -> Iterator[tuple[str, bytes]]:
    """The code in the folder, new files that git does not ignore included."""
    listed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for path in sorted(set(listed.decode().split("\0"))):
        file = root / path
        if is_code(path) and file.is_file() and not file.is_symlink():
            yield path, file.read_bytes()


def _committed(root: Path, commit: str) -> Iterator[tuple[str, bytes]]:
    """The code in ``commit``."""
    blobs = []
    for entry in _git(root, "ls-tree", "-r", "-z", commit).split(b"\0"):
        about, _, path = entry.partition(b"\t")
        if is_code(path.decode()):
            mode, kind, blob = about.split()
            if kind == b"blob" and mode != _SYMLINK:
                blobs.append((path.decode(), blob))
    contents = _git(
        root, "cat-file", "--batch", stdin=b"".join(blob + b"\n" for _, blob in blobs)
    )
    start = 0
    for path, _blob in blobs:  # each one is "<id> blob <size>\n<content>\n"
        header = contents.index(b"\n", start)
        size = int(contents[start:header].split()[2])
        yield path, contents[header + 1 : header + 1 + size]
        start = header + 1 + size + 1


def too_long(root: Path = ROOT, commit: str | None = None) -> dict[str, int]:
    """The code files over the limit, as ``{path: lines}``: of ``commit``, or as
    they are in the folder now."""
    files = _now(root) if commit is None else _committed(root, commit)
    lines = {path: content.count(b"\n") for path, content in files}
    return {path: count for path, count in lines.items() if count > LIMIT}


def changed_by_new_commits(root: Path, commit: str) -> set[str]:
    """The files changed by ``commit`` and the ones before it that are on no
    server yet; by a merge, only those it changes itself."""
    command = ["-c", "log.showRoot=true", "log", "-z", "--cc", "--name-only"]
    names = _git(root, *command, "--format=", commit, "--not", "--remotes")
    return set(names.decode().split("\0"))


def main(arguments: Sequence[str], root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("commits", nargs="*", metavar="commit")
    parser.add_argument("--new", action="store_true", help="only what they bring")
    options = parser.parse_args(arguments)

    found: dict[str, int] = {}
    for commit in options.commits or [None]:
        long = too_long(root, commit)
        if options.new and commit and long:
            new = changed_by_new_commits(root, commit)
            long = {path: count for path, count in long.items() if path in new}
        found.update(long)
    if not found:
        return 0
    print(f"Code files over {LIMIT} lines:")
    for path, count in sorted(found.items()):
        print(f"  {path}: {count} lines")
    print("Split them along a real seam: CLAUDE.md, 'File Size Limits'.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
