"""Testes unitários de `core/capabilities.py` e bloqueio de ferramentas no sandbox."""

from core.capabilities import PUBLIC_GUEST_TOOLS, allowed_tools_for_user, is_tool_allowed
from core.code_mode import run_sandbox


def test_owner_has_full_access_and_guest_is_restricted() -> None:
    assert allowed_tools_for_user("local:owner") is None
    assert allowed_tools_for_user("local:nora") is None
    assert allowed_tools_for_user(None) is None
    assert is_tool_allowed("execute_command", "local:owner") is True

    guest = allowed_tools_for_user("discord:123456789")
    assert guest == set(PUBLIC_GUEST_TOOLS)
    assert is_tool_allowed("web_search", "discord:123456789") is True
    assert is_tool_allowed("execute_command", "discord:123456789") is False
    assert is_tool_allowed("delete_file", "discord:123456789") is False
    assert is_tool_allowed("update_soul", "discord:123456789") is False
    assert is_tool_allowed("read_email_body", "discord:123456789") is False


def test_sandbox_hard_blocks_disallowed_tool_for_guest() -> None:
    called: list[str] = []

    def fake_exec(name: str, args: dict) -> dict:
        called.append(name)
        return {"ok": True}

    res = run_sandbox(
        "call_tool('delete_file', path='/tmp/x')",
        tool_executor=fake_exec,
        allowed_tools=allowed_tools_for_user("discord:999"),
    )
    assert called == []
    assert "não permitida" in (res.get("output") or "") or res.get("success") is False
