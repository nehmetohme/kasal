"""No function deletes the rows of every teamspace at once.

A ``delete_all`` that takes nothing cannot know whose rows it may touch. It is one
wrong call away from emptying the installation, so it must name what it deletes
from: a teamspace, a flow, a session.
"""

import ast
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[3] / "src"


def _takes_nothing(function: ast.AsyncFunctionDef | ast.FunctionDef) -> bool:
    given = function.args
    names = [arg.arg for arg in given.posonlyargs + given.args + given.kwonlyargs]
    return not [name for name in names if name not in ("self", "cls")]


def test_a_delete_all_says_whose_rows_it_deletes():
    unlimited = [
        f"{path.relative_to(SRC)}:{node.name}"
        for layer in ("repositories", "services")
        for path in sorted((SRC / layer).rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
        and node.name.startswith("delete_all")
        and _takes_nothing(node)
    ]

    assert unlimited == []
