"""AST check that ARGUMENTS matches GRAPH_ARGUMENTS and CALL_ARGUMENTS of singlomers-serve (T4)."""

from __future__ import annotations

import ast
from pathlib import Path

from singlomers_web.runs import ARGUMENTS


def _read_dict_from_ast(path: Path, name: str) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    assert isinstance(node.value, ast.Dict)
                    out: dict[str, str] = {}
                    for k, v in zip(node.value.keys, node.value.values, strict=True):
                        assert isinstance(k, ast.Constant) and isinstance(k.value, str)
                        assert isinstance(v, ast.Name)
                        out[k.value] = v.id
                    return out
    raise AssertionError(f"{name} not found in {path}")


def test_arguments_match_server_py() -> None:
    server_py = Path(__file__).resolve().parents[2] / "src" / "singlomers_serve" / "server.py"
    graph_args = _read_dict_from_ast(server_py, "GRAPH_ARGUMENTS")
    call_args = _read_dict_from_ast(server_py, "CALL_ARGUMENTS")

    server_all = {**graph_args, **call_args}
    # sample_key and coordinates_key are managed by the backend from run.input
    expected = {k: v for k, v in server_all.items() if k not in ("sample_key", "coordinates_key", "gene_key")}
    actual = {k: v.__name__ for k, v in ARGUMENTS.items()}
    assert actual == expected
