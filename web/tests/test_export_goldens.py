"""T16: the golden files of the Go exports are the bytes that the Python functions write now."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "write_export_goldens.py"


def test_t16_goldens_are_current() -> None:
    spec = importlib.util.spec_from_file_location("write_export_goldens", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    stored = {
        path.relative_to(script.TESTDATA).as_posix(): path.read_bytes()
        for path in script.TESTDATA.rglob("*")
        if path.is_file()
    }
    made = script.goldens()
    hint = "run `uv run python scripts/write_export_goldens.py`"
    assert sorted(stored) == sorted(made), hint
    assert [name for name in made if made[name] != stored[name]] == [], hint
