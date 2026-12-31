"""Testes de isolamento multi-usuário na camada de armazenamento de memória."""

from pathlib import Path

from memory.storage import normalize_storage_user_id


def test_normalize_storage_user_id_scopes_local_only() -> None:
    assert normalize_storage_user_id("local:nora") == "local:owner"
    assert normalize_storage_user_id("local:owner") == "local:owner"
    assert normalize_storage_user_id("") == "local:owner"
    assert normalize_storage_user_id(None) == "local:owner"
    assert normalize_storage_user_id("discord:999888777") == "discord:999888777"
    assert normalize_storage_user_id("telegram:123") == "telegram:123"


def test_storage_has_no_owner_leak_or_clause() -> None:
    src = Path("memory/storage.py").read_text(encoding="utf-8")
    assert "OR user_id = 'local:owner'" not in src
