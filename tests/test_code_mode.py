"""Testes unitários do protótipo Code Mode local isolado via bubblewrap."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import client as core_client  # noqa: E402
from core.code_mode import (  # noqa: E402
    CODE_MODE_TOOL_SCHEMAS,
    make_async_safe_executor,
    measure_schema_savings,
    run_sandbox,
    search_tools,
)


def test_code_mode_schema_savings_exceeds_85_percent() -> None:
    stats = measure_schema_savings()
    assert stats["react_tools_count"] >= 20
    assert stats["codemode_tools_count"] == 2
    assert stats["reduction_pct"] >= 85.0


def test_search_tools_returns_compact_stubs() -> None:
    res = json.loads(search_tools("email", max_results=3))
    assert res["success"] is True
    assert any("read_email_body" in stub for stub in res["matches"])

    res_obs = json.loads(search_tools("daily", max_results=3))
    assert any("read_daily_notes_context" in stub for stub in res_obs["matches"])


def test_run_sandbox_executes_rpc_and_filters_locally() -> None:
    def _fake_exec(name: str, args: dict[str, Any]) -> Any:
        if name == "list_files":
            return {"items": ["a.py", "b.md", "c.py", "d.txt"]}
        raise ValueError(f"unexpected {name}")

    code = (
        "res = call_tool('list_files', path='.')\n"
        "pys = [x for x in res['items'] if x.endswith('.py')]\n"
        "print(f'count={len(pys)} files={pys}')\n"
    )
    out = run_sandbox(code, tool_executor=_fake_exec, allowed_tools={"list_files"})
    assert out["success"] is True, out
    assert out["tool_calls_made"] == 1
    assert "count=2" in out["output"]
    assert "a.py" in out["output"] and "c.py" in out["output"]


def test_run_sandbox_blocks_host_files_and_enforces_limits(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    # 1. Não consegue ler arquivo do host fora do sandbox
    code_read = f"open({str(secret)!r}).read()\n"
    res_read = run_sandbox(code_read, allowed_tools=set())
    assert res_read["success"] is False
    assert "FileNotFoundError" in res_read["error"]

    # 2. Não consegue chamar ferramenta fora da allowlist
    res_deny = run_sandbox("call_tool('execute_command', command='id')\n", allowed_tools={"list_files"})
    assert res_deny["success"] is False
    assert "não permitida" in res_deny["error"]

    # 3. Respeita teto de chamadas RPC
    code_loop = "for _ in range(5): call_tool('ping')\n"
    res_cap = run_sandbox(
        code_loop,
        tool_executor=lambda n, a: "pong",
        allowed_tools={"ping"},
        max_calls=2,
    )
    assert res_cap["success"] is False
    assert "Limite de 2 chamadas" in res_cap["error"]


def test_make_async_safe_executor_inside_bwrap() -> None:
    async def _async_echo(msg: str) -> str:
        await asyncio.sleep(0)
        return json.dumps({"success": True, "echo": msg.upper()})

    async def _runner() -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        exec_fn = make_async_safe_executor(loop, {"async_echo": _async_echo})
        return await asyncio.to_thread(
            run_sandbox,
            "r = call_tool('async_echo', msg='aigis')\nprint(r['echo'])\n",
            tool_executor=exec_fn,
            allowed_tools={"async_echo"},
        )

    out = asyncio.run(_runner())
    assert out["success"] is True, out
    assert out["output"].strip() == "AIGIS"
    assert out["tool_calls_made"] == 1


def test_code_mode_default_flag_and_client_stream_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIGIS_CODE_MODE", raising=False)
    assert core_client.is_code_mode_enabled() is True
    monkeypatch.setenv("AIGIS_CODE_MODE", "false")
    assert core_client.is_code_mode_enabled() is False
    monkeypatch.setenv("AIGIS_CODE_MODE", "true")

    seen_tools: list[Any] = []
    turn_counter = {"n": 0}

    class _FakeStream:
        def __init__(self, chunks: list[Any]) -> None:
            self._chunks = chunks

        def __aiter__(self):
            self._it = iter(self._chunks)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    def _chunk(content: str | None = None, tc: list[Any] | None = None):
        delta = SimpleNamespace(content=content, tool_calls=tc)
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    async def _fake_completion(router, route, payload_messages, tools, stream):
        seen_tools.append(tools)
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            tc = [
                SimpleNamespace(
                    index=0,
                    id="call_cm_1",
                    function=SimpleNamespace(name="search_tools", arguments='{"query":"email"}'),
                )
            ]
            return _FakeStream([_chunk(tc=tc)]), route
        return _FakeStream([_chunk(content="Resultado "), _chunk(content="final pronto!")]), route

    class _FakeRouter:
        async def select_route(self, user_text: str, estimated_chars: int):
            return SimpleNamespace(provider="local", model="qwen-coder", is_fallback=False, reason="local")

        async def maybe_restore_prefix_kv(self, model: str, prompt: str):
            return False

        async def maybe_save_prefix_kv(self, model: str, prompt: str):
            return False

    monkeypatch.setattr(core_client, "ModelRouter", SimpleNamespace(get_instance=lambda: _FakeRouter()))
    monkeypatch.setattr(core_client, "_create_completion_with_failover", _fake_completion)

    async def _no_op(*args, **kwargs):
        return ""

    import memory.idle_dreamer as dreamer_mod

    monkeypatch.setattr(dreamer_mod.IdleDreamer, "record_user_interaction", _no_op)
    monkeypatch.setattr(core_client, "obter_contexto_cognitivo_completo", _no_op)

    async def _collect() -> str:
        parts = []
        async for tok in core_client.chat([{"role": "user", "content": "oi"}]):
            parts.append(tok)
        return "".join(parts)

    reply = asyncio.run(_collect())
    assert reply == "Resultado final pronto!"
    # Ambas as chamadas mantêm CODE_MODE_TOOL_SCHEMAS -> zero KV Cache thrashing
    assert len(seen_tools) == 2
    assert all(t is CODE_MODE_TOOL_SCHEMAS for t in seen_tools)


def test_run_sandbox_auto_captures_last_call_tool_without_print() -> None:
    def _fake_exec(name: str, args: dict) -> dict:
        return {"success": False, "error": "Erro HTTP 999 ao acessar a URL."}

    res = run_sandbox(
        "call_tool('fetch_url', url='https://example.com')",
        tool_executor=_fake_exec,
        allowed_tools={"fetch_url"},
    )
    assert res["success"] is True
    assert res["tool_calls_made"] == 1
    assert "HTTP 999" in res["output"]
