"""Testes unitários de `core/soul.py` (SOUL.md estático + edição transparente)."""

import json
from pathlib import Path

from core.soul import MAX_SOUL_CHARS, load_soul_text, update_soul


def test_load_soul_prefers_local_over_example(tmp_path: Path) -> None:
    local = tmp_path / "SOUL.md"
    example = tmp_path / "SOUL.example.md"
    example.write_text("# Example Soul\n", encoding="utf-8")

    assert load_soul_text(local_path=local, example_path=example) == "# Example Soul"

    local.write_text("# Local Soul\n", encoding="utf-8")
    assert load_soul_text(local_path=local, example_path=example) == "# Local Soul"


def test_update_soul_creates_backup_changelog_and_enforces_limit(tmp_path: Path) -> None:
    local = tmp_path / "SOUL.md"
    changelog = tmp_path / "soul_changelog.jsonl"
    local.write_text("# v1\n", encoding="utf-8")

    too_big = json.loads(update_soul("x" * (MAX_SOUL_CHARS + 1), "overflow", local_path=local, changelog_path=changelog))
    assert too_big["success"] is False

    ok = json.loads(update_soul("# v2\nDireta e honesta.", "ajuste de tom", local_path=local, changelog_path=changelog))
    assert ok["success"] is True
    assert "AVISE" in ok["notice"]
    assert (tmp_path / "SOUL.md.bak").read_text(encoding="utf-8") == "# v1\n"
    assert local.read_text(encoding="utf-8") == "# v2\nDireta e honesta.\n"
    assert "ajuste de tom" in changelog.read_text(encoding="utf-8")
