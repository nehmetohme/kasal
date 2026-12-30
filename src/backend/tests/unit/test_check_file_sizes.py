"""check_file_sizes.py and the hook that runs it: no code file over 800 lines.

Each case is a small git repository. The last ones really push it, to a second
repository next to it.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import check_file_sizes

REPOSITORY = Path(__file__).resolve().parents[4]
HOOK = ".githooks/pre-push"
SCRIPT = "src/backend/check_file_sizes.py"
AT_THE_LIMIT = "x\n" * 800
TOO_LONG = "x\n" * 801


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir()
        self.git("init", "-q", "-b", "main")
        self.write("README.md", "read me\n")
        self.commit()

    def git(self, *arguments: str, check: bool = True):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.run(
            ["git", *identity, *arguments],
            cwd=self.root,
            check=check,
            capture_output=True,
            text=True,
        )

    def write(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")

    def check(self, *commits: str) -> int:
        return check_file_sizes.main(list(commits), root=self.root)


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path / "work")


@pytest.mark.parametrize(
    "path",
    [
        "src/backend/src/services/a.py",
        "src/backend/tests/unit/test_a.py",
        "src/backend/check_a.py",
        "src/backend/migrations/versions/a.py",
        "src/entrypoint.py",
        "packaging/kasal/cli.py",
        "hatch_build.py",
        "src/frontend/src/App.tsx",
        "src/frontend/vite.config.ts",
        "src/frontend/src/chat.css",
        "src/scripts/tasks.cjs",
        ".github/scripts/tag.sh",
        "a folder/größe.py",
    ],
)
def test_code_over_the_limit_is_refused_wherever_it_is(repo, capsys, path):
    repo.write(path, TOO_LONG)

    assert repo.check() == 1  # a new file, before it is even added
    repo.commit()
    assert repo.check() == 1
    assert repo.check("HEAD") == 1
    assert f"{path}: 801 lines" in capsys.readouterr().out


def test_a_file_at_the_limit_is_accepted(repo):
    repo.write("src/a.py", AT_THE_LIMIT)
    repo.commit()

    assert (repo.check(), repo.check("HEAD")) == (0, 0)


@pytest.mark.parametrize("path", ["docs/a.md", "src/uv.lock", "src/data.json"])
def test_what_is_not_code_may_be_longer(repo, path):
    repo.write(path, TOO_LONG)
    repo.commit()

    assert (repo.check(), repo.check("HEAD")) == (0, 0)


def test_what_git_ignores_is_not_checked(repo):
    repo.write(".gitignore", "node_modules/\n")
    repo.write("src/frontend/node_modules/a.js", TOO_LONG)

    assert repo.check() == 0


def test_a_commit_is_checked_as_it_is_and_not_as_the_folder_is_now(repo):
    repo.write("src/a.py", TOO_LONG)
    repo.commit()
    repo.write("src/a.py", AT_THE_LIMIT)

    assert (repo.check("HEAD"), repo.check()) == (1, 0)
    repo.commit()
    repo.write("src/a.py", TOO_LONG)
    assert (repo.check("HEAD"), repo.check()) == (0, 1)


def test_every_commit_that_is_named_is_checked(repo):
    repo.git("switch", "-q", "-c", "long")
    repo.write("src/a.py", TOO_LONG)
    repo.commit()

    assert repo.check("main") == 0
    assert repo.check("main", "long") == repo.check("long", "main") == 1


def test_a_deleted_file_is_no_problem(repo):
    repo.write("src/a.py", TOO_LONG)
    repo.commit()
    (repo.root / "src/a.py").unlink()

    assert repo.check() == 0


def test_a_commit_that_does_not_exist_is_an_error(repo):
    with pytest.raises(SystemExit) as stopped:
        repo.check("no-such-commit")

    assert "no-such-commit" in str(stopped.value.code)


@pytest.fixture
def clone(repo, tmp_path: Path) -> Repo:
    """A clone with the hook switched on, and the server it pushes to."""
    for path in (HOOK, SCRIPT):
        (repo.root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPOSITORY / path, repo.root / path)  # with its permissions
    repo.commit()
    subprocess.run(["git", "init", "-q", "--bare", tmp_path / "server"], check=True)
    repo.git("remote", "add", "origin", str(tmp_path / "server"))
    repo.git("config", "core.hooksPath", ".githooks")
    return repo


def _on_the_server(clone: Repo) -> str:
    return clone.git("ls-remote", "--heads", "origin").stdout


def test_a_push_with_a_file_over_the_limit_is_stopped(clone):
    clone.write("packaging/kasal/cli.py", TOO_LONG)
    clone.commit()

    pushed = clone.git("push", "origin", "main", check=False)

    assert pushed.returncode != 0
    assert "packaging/kasal/cli.py: 801 lines" in pushed.stdout + pushed.stderr
    assert _on_the_server(clone) == ""


def test_other_pushes_go_through(clone):
    clone.write("src/a.py", AT_THE_LIMIT)
    clone.commit()
    clone.write("src/b.py", TOO_LONG)  # not committed, so not pushed

    clone.git("push", "origin", "main", "main:second")
    clone.git("push", "origin", "--delete", "second")

    assert _on_the_server(clone).split() == [
        clone.git("rev-parse", "main").stdout.strip(),
        "refs/heads/main",
    ]


def test_every_pushed_branch_is_checked(clone):
    clone.git("branch", "short")
    clone.write("src/a.py", TOO_LONG)
    clone.commit()

    pushed = clone.git("push", "origin", "main", "short", check=False)

    assert (pushed.returncode != 0, _on_the_server(clone)) == (True, "")


@pytest.fixture
def behind(clone, tmp_path: Path) -> Repo:
    """The clone, with a second server that has a file over the limit."""
    clone.git("switch", "-q", "-c", "theirs")
    clone.write("src/theirs.py", TOO_LONG)
    clone.commit()
    subprocess.run(["git", "init", "-q", "--bare", tmp_path / "upstream"], check=True)
    clone.git("remote", "add", "upstream", str(tmp_path / "upstream"))
    clone.git("push", "-q", "--no-verify", "upstream", "theirs")
    return clone


def test_what_another_server_already_has_can_be_pushed(behind):
    """A fork is brought up to date, whatever is in there."""
    behind.git("push", "origin", "theirs")

    assert "refs/heads/theirs" in _on_the_server(behind)


def test_a_long_file_stops_only_the_push_that_changes_it(behind):
    behind.write("src/mine.py", AT_THE_LIMIT)
    behind.commit()
    behind.git("push", "origin", "theirs")

    behind.write("src/theirs.py", TOO_LONG + "x\n")
    behind.commit()
    pushed = behind.git("push", "origin", "theirs", check=False)

    assert pushed.returncode != 0
    assert "src/theirs.py: 802 lines" in pushed.stdout + pushed.stderr


def test_a_merge_answers_for_what_it_changes_itself(behind):
    behind.git("switch", "-q", "main")
    behind.write("src/mine.py", AT_THE_LIMIT)
    behind.commit()
    behind.git("merge", "-q", "--no-edit", "theirs")
    behind.git("push", "origin", "main")

    behind.git("switch", "-q", "-c", "other", "HEAD~1")
    behind.git("merge", "-q", "--no-commit", "--no-ff", "theirs")
    behind.write("src/mine.py", TOO_LONG)
    behind.commit()

    assert behind.git("push", "origin", "other", check=False).returncode != 0


def test_a_new_repository_is_checked_from_its_first_commit(clone, tmp_path: Path):
    clone.write("src/a.py", TOO_LONG)
    clone.git("switch", "-q", "--orphan", "first")
    clone.git("checkout", "main", "--", HOOK, SCRIPT)
    clone.write("src/a.py", TOO_LONG)
    clone.commit()

    assert clone.git("push", "origin", "first", check=False).returncode != 0


def test_the_hook_can_be_run():
    """Git skips a hook that is not executable, with no more than a hint."""
    listed = subprocess.run(
        ["git", "ls-files", "--stage", HOOK],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    assert listed.startswith("100755 ")


def test_the_size_ratchet_can_be_run_to_lower_its_baseline():
    """It is a test and a script, and both read the sizes from here."""
    script = "tests/unit/architecture/test_size_ratchet.py"
    done = subprocess.run(
        [sys.executable, script],
        cwd=REPOSITORY / "src/backend",
        capture_output=True,
        text=True,
    )

    assert done.stderr.startswith("usage:")
