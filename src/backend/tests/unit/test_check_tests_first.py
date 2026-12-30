"""check_tests_first.py: a change must bring a test that fails without it.

Each case is a small git repository with this repository's layout: a base
commit (the old code) and the change on top of it.
"""

import json
import subprocess
from pathlib import Path

import pytest

import check_tests_first

SOURCE = "src/backend/src/prices.py"
TEST = "src/backend/tests/unit/test_prices.py"
OLD_CODE = "def total(a, b):\n    return a\n"
NEW_CODE = "def total(a, b):\n    return a + b\n"
FAILS_ON_OLD = (
    "from src.prices import total\n\n\ndef test_total():\n    assert total(1, 2) == 3\n"
)
PASSES_ON_OLD = (
    "from src.prices import total\n\n\ndef test_total():\n    assert total(1, 0) == 1\n"
)
NO_TEST_NEEDED = "refactor: rename\n\nTests-First: not needed - only a rename"


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "-q", "-b", "main")
        self.write("src/backend/src/__init__.py", "")
        self.write(SOURCE, OLD_CODE)
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *arguments: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.run(
            ["git", *identity, *arguments],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def write(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, message: str) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def check(self) -> int:
        return check_tests_first.main(["--base", self.base], root=self.root)


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def test_a_test_that_fails_on_the_old_code_is_accepted(repo, capsys):
    repo.write(SOURCE, NEW_CODE)
    repo.write(TEST, FAILS_ON_OLD)
    repo.commit("feat: add the second price")

    assert repo.check() == 0
    assert "1 of 1" in capsys.readouterr().out


def test_a_test_that_passes_on_the_old_code_proves_nothing(repo, capsys):
    repo.write(SOURCE, NEW_CODE)
    repo.write(TEST, PASSES_ON_OLD)
    repo.commit("feat: add the second price")

    assert repo.check() == 1
    assert TEST in capsys.readouterr().out


def test_a_change_without_any_test_is_refused(repo, capsys):
    repo.write(SOURCE, NEW_CODE)
    repo.commit("feat: add the second price")

    assert repo.check() == 1
    assert SOURCE in capsys.readouterr().out


def test_a_test_for_a_module_that_did_not_exist_is_accepted(repo):
    repo.write("src/backend/src/tax.py", "RATE = 2\n")
    repo.write(
        "src/backend/tests/unit/test_tax.py",
        "from src.tax import RATE\n\n\ndef test_rate():\n    assert RATE == 2\n",
    )
    repo.commit("feat: tax")

    assert repo.check() == 0


def test_work_that_is_not_committed_yet_is_checked_too(repo):
    repo.write(SOURCE, NEW_CODE)
    assert repo.check() == 1

    repo.write(TEST, FAILS_ON_OLD)
    assert repo.check() == 0


def test_a_change_to_documents_or_tests_alone_needs_nothing(repo):
    repo.write("src/docs/PRICES.md", "# Prices\n")
    repo.write(TEST, PASSES_ON_OLD)
    repo.commit("docs: prices")

    assert repo.check() == 0


def test_a_commit_can_say_why_it_needs_no_test(repo):
    repo.write(SOURCE, OLD_CODE + "\n# renamed\n")
    repo.commit(NO_TEST_NEEDED)

    assert repo.check() == 0


def test_the_reason_must_be_written_out(repo):
    repo.write(SOURCE, NEW_CODE)
    repo.commit("feat: prices\n\nTests-First: not needed")

    assert repo.check() == 1


def test_a_reason_covers_only_the_files_of_its_own_commit(repo, capsys):
    repo.write("src/backend/src/names.py", "NAME = 1\n")
    repo.commit(NO_TEST_NEEDED)
    repo.write(SOURCE, NEW_CODE)
    repo.commit("feat: add the second price")

    assert repo.check() == 1
    out = capsys.readouterr().out
    assert SOURCE in out
    assert "names.py" not in out


def test_a_file_changed_again_without_a_reason_needs_a_test(repo):
    repo.write(SOURCE, OLD_CODE + "\n# renamed\n")
    repo.commit(NO_TEST_NEEDED)
    repo.write(SOURCE, NEW_CODE)
    repo.commit("feat: add the second price")

    assert repo.check() == 1


def test_the_checkout_is_left_as_it_was(repo):
    repo.write(SOURCE, NEW_CODE)
    repo.write(TEST, FAILS_ON_OLD)
    before = repo.git("status", "--porcelain")

    repo.check()

    assert repo.git("status", "--porcelain") == before
    assert len(repo.git("worktree", "list").splitlines()) == 1
    assert (repo.root / SOURCE).read_text() == NEW_CODE


def test_an_unknown_base_is_an_error_not_a_pass(repo):
    with pytest.raises(SystemExit, match="no-such-branch"):
        check_tests_first.main(["--base", "no-such-branch"], root=repo.root)


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("src/backend/src/services/x.py", "source"),
        ("packaging/kasal/sdk/runner.py", "source"),
        ("src/deploy.py", "source"),
        ("src/backend/check_types.py", "source"),
        ("src/frontend/src/store/x.ts", "source"),
        ("src/frontend/src/features/X.tsx", "source"),
        ("src/backend/tests/unit/test_x.py", "test"),
        ("src/backend/tests/unit/conftest.py", "test"),
        ("src/frontend/src/features/X.test.tsx", "test"),
        ("src/frontend/src/features/X.testUtils.ts", "test"),
        ("src/frontend/src/__mocks__/apiConfig.ts", "test"),
        ("src/frontend/src/types/json.d.ts", None),
        ("src/backend/migrations/versions/x.py", None),
        ("src/docs/flows.md", None),
        ("src/backend/uv.lock", None),
    ],
)
def test_what_counts_as_source_and_as_test(path, kind):
    assert check_tests_first.kind_of(path) == kind


def test_the_frontend_report_names_the_failing_files(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "testResults": [
                    {"name": "/old/src/frontend/src/a.test.ts", "status": "failed"},
                    {"name": "/old/src/frontend/src/b.test.ts", "status": "passed"},
                ]
            }
        )
    )
    files = ["src/frontend/src/a.test.ts", "src/frontend/src/b.test.ts"]

    failing = check_tests_first.failing_in_vitest_report(report, files)

    assert failing == {"src/frontend/src/a.test.ts"}
