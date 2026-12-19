"""The plugin manifest and the skills match the tools of singlomers-mcp (designs/agent-mcp.org, T21)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "server" / "internal" / "mcp" / "tools" / "testdata" / "tools.golden.json"
SKILLS = ("singlomers-inference", "singlomers-training")


def _tools() -> dict[str, set[str]]:
    tools = json.loads(GOLDEN.read_text())
    return {
        t["name"]: set(t["inputSchema"].get("properties", {})) | set(t["outputSchema"].get("properties", {}))
        for t in tools
    }


def _texts() -> dict[Path, str]:
    return {p: p.read_text() for p in sorted((ROOT / "skills").rglob("*.md"))}


def test_t21_plugin_manifest() -> None:
    manifest = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["mcpServers"]["singlomers"] == {"type": "http", "url": "https://singlomers.com/mcp"}
    assert (ROOT / manifest["skills"]).resolve() == (ROOT / "skills").resolve()
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert market["name"] == "singlomers" and market["owner"]["name"]
    assert [(p["name"], p["source"]) for p in market["plugins"]] == [(manifest["name"], "./")]


def test_t21_skills_and_symlinks() -> None:
    for name in SKILLS:
        skill = ROOT / "skills" / name / "SKILL.md"
        head = skill.read_text().split("---")[1]
        assert f"name: {name}" in head and "description: " in head
        link = ROOT / ".agents" / "skills" / name
        assert link.is_symlink() and link.resolve() == skill.parent.resolve()
        for ref in re.findall(r"`(references/[a-z-]+\.md)`", skill.read_text()):
            assert (skill.parent / ref).is_file(), ref


def test_t21_tool_and_field_names_exist() -> None:
    tools = _tools()
    fields = set().union(*tools.values())
    assert len(tools) == 19
    for path, text in _texts().items():
        for name in re.findall(r"\bsinglomers_[a-z_]+\b", text):
            assert name in tools, f"{path.name}: no tool {name}"
        # A camelCase word in backticks is an input or output field of a tool.
        for word in re.findall(r"`([a-z]+[A-Z][A-Za-z]*)`", text):
            assert word in fields, f"{path.name}: no tool field {word}"
