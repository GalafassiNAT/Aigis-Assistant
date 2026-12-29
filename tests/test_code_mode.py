"""Testes unitários do protótipo Code Mode local isolado via bubblewrap."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.code_mode import measure_schema_savings, run_sandbox, search_tools  # noqa: E402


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
