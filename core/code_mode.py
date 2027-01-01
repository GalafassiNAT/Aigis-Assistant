"""Protótipo de Code Mode local isolado via `bubblewrap` (`bwrap`) para o TCC.

Comprime o catálogo completo de 24 ferramentas OpenAI (~3.065 tokens) em apenas 2 schemas
(`search_tools` e `run_sandbox`, ~300 tokens), executando código Python gerado pelo LLM
dentro de um user-namespace Linux sem rede e sem escrita no disco do host (`--unshare-all`).

A comunicação entre o sandbox e as ferramentas reais do host ocorre por JSON-RPC linha a
linha via `stdin`/`stdout` (pipes), mantendo isolamento total de arquivos/credenciais.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.system import ALL_TOOL_SCHEMAS, AVAILABLE_TOOLS

DEFAULT_BWRAP_BIN = "/usr/bin/bwrap"

CODE_MODE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_tools",
            "description": (
                "Pesquisa ferramentas disponíveis da Aigis por palavra-chave e retorna "
                "assinaturas Python compactas para usar dentro de `run_sandbox`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Termo de busca (ex.: 'arquivo', 'email', 'obsidian', 'codigo').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Número máximo de stubs retornados (padrão 6).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sandbox",
            "description": (
                "Executa Python em sandbox isolado (`bubblewrap`, sem rede nem escrita no host). "
                "Use `call_tool(nome, **kwargs)` para acionar ferramentas descobertas via `search_tools` "
                "e `print()` apenas com o resumo final necessário."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Código Python curto que usa `call_tool(...)` e imprime o resultado.",
                    },
                },
                "required": ["code"],
            },
        },
    },
]

_SANDBOX_BOOTSTRAP = r"""
import contextlib, io, json, sys, traceback

_rpc_out = sys.__stdout__
_rpc_in = sys.__stdin__
_user_code = json.loads(_rpc_in.readline())["code"]

_last_result = [None]

def call_tool(name, **kwargs):
    _rpc_out.write(json.dumps({"__rpc__": "call", "name": name, "args": kwargs}, ensure_ascii=False) + "\n")
    _rpc_out.flush()
    line = _rpc_in.readline()
    if not line:
        raise RuntimeError("Canal RPC fechado pelo host.")
    resp = json.loads(line)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or f"Erro ao chamar tool {name}")
    _last_result[0] = resp.get("result")
    return _last_result[0]

_buf = io.StringIO()
_err = ""
try:
    with contextlib.redirect_stdout(_buf):
        exec(compile(_user_code, "<codemode_sandbox>", "exec"), {"call_tool": call_tool, "json": json})
except BaseException:
    _err = traceback.format_exc(limit=4)

_out = _buf.getvalue()
if not _out and not _err and _last_result[0] is not None:
    _out = json.dumps(_last_result[0], ensure_ascii=False) if not isinstance(_last_result[0], str) else _last_result[0]

_rpc_out.write(json.dumps({"__rpc__": "done", "output": _out, "error": _err}, ensure_ascii=False) + "\n")
_rpc_out.flush()
"""


def _tool_schema_to_stub(schema: dict[str, Any]) -> str:
    fn = schema.get("function") or {}
    name = str(fn.get("name") or "")
    desc = str(fn.get("description") or "").replace("\n", " ").strip()
    if len(desc) > 110:
        desc = desc[:107] + "..."
    params_obj = fn.get("parameters") or {}
    props = params_obj.get("properties") or {}
    required = set(params_obj.get("required") or [])
    arg_parts: list[str] = []
    for pname, pmeta in props.items():
        ptype = str((pmeta or {}).get("type") or "any")
        opt = "" if pname in required else ", optional"
        arg_parts.append(f"{pname}=<{ptype}{opt}>")
    if arg_parts:
        return f"call_tool('{name}', {', '.join(arg_parts)})  # {desc}"
    return f"call_tool('{name}')  # {desc}"


def search_tools(
    query: str,
    max_results: int = 6,
    schemas: list[dict[str, Any]] | None = None,
) -> str:
    """Retorna stubs Python compactos das ferramentas mais relevantes para `query`."""
    catalog = schemas if schemas is not None else ALL_TOOL_SCHEMAS
    terms = [t for t in (query or "").lower().split() if t]
    scored: list[tuple[int, str]] = []
    for schema in catalog:
        fn = schema.get("function") or {}
        name = str(fn.get("name") or "")
        desc = str(fn.get("description") or "")
        props = " ".join((fn.get("parameters") or {}).get("properties", {}).keys())
        haystack = f"{name} {desc} {props}".lower()
        score = sum(3 if t in name.lower() else (1 if t in haystack else 0) for t in terms)
        if score > 0 or not terms:
            scored.append((score, _tool_schema_to_stub(schema)))
    scored.sort(key=lambda item: (-item[0], item[1]))
    limit = max(1, min(int(max_results or 6), len(catalog)))
    matches = [stub for _, stub in scored[:limit]]
    return json.dumps(
        {
            "success": True,
            "query": query,
            "matches": matches,
            "usage_hint": "Dentro de run_sandbox, chame via call_tool('nome_da_tool', arg=valor). Nao use 'import tool' nem rede direta (requests/urllib).",
            "total_catalog": len(catalog),
        },
        ensure_ascii=False,
    )


def build_bwrap_command(bwrap_bin: str | None = None) -> list[str]:
    """Monta comando `bwrap` com isolamento máximo (`--unshare-all`, sem home/rede do host)."""
    bwrap = bwrap_bin or shutil.which("bwrap") or DEFAULT_BWRAP_BIN
    py_exe = sys.executable
    py_prefix = str(Path(py_exe).resolve().parent.parent)

    cmd = [
        bwrap,
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--tmpfs",
        "/tmp",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
    ]

    # Monta somente o prefixo Python read-only caso esteja fora de /usr (ex.: micromamba/venv)
    if not py_prefix.startswith("/usr"):
        cmd.extend(["--ro-bind", py_prefix, py_prefix])

    # Garante symlink /etc mínimo apenas para codecs/SSL locais? Não necessário sem rede.
    cmd.extend([py_exe, "-I", "-u", "-c", _SANDBOX_BOOTSTRAP])
    return cmd


def _unknown_tool_error(name: str, registry: dict[str, Callable[..., Any]]) -> ValueError:
    """Sugere ferramentas reais próximas quando o modelo erra o nome no sandbox."""
    names = sorted(registry.keys())
    query_tokens = {tok for tok in name.lower().split("_") if len(tok) >= 3}
    scored: list[tuple[int, str]] = []
    for cand in names:
        cand_tokens = {tok for tok in cand.lower().split("_") if len(tok) >= 3}
        overlap = len(query_tokens & cand_tokens)
        if overlap:
            scored.append((overlap, cand))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    suggestions = [cand for _, cand in scored[:3]]
    for match in difflib.get_close_matches(name, names, n=3, cutoff=0.35):
        if match not in suggestions:
            suggestions.append(match)
        if len(suggestions) >= 3:
            break
    if suggestions:
        return ValueError(
            f"Ferramenta não registrada: '{name}'. "
            f"Use search_tools() ou tente uma das próximas: {', '.join(suggestions)}"
        )
    return ValueError(f"Ferramenta não registrada: '{name}'. Use search_tools() para descobrir nomes válidos.")


def _default_tool_executor(name: str, args: dict[str, Any]) -> Any:
    fn = AVAILABLE_TOOLS.get(name)
    if fn is None:
        raise _unknown_tool_error(name, AVAILABLE_TOOLS)
    raw = fn(**args)
    if isinstance(raw, str):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(raw)
    return raw


def make_async_safe_executor(
    loop: asyncio.AbstractEventLoop,
    tools: dict[str, Callable[..., Any]] | None = None,
    timeout_s: float = 30.0,
) -> Callable[[str, dict[str, Any]], Any]:
    """Cria executor thread-safe que suporta ferramentas síncronas e `async def` no sandbox."""
    registry = tools if tools is not None else AVAILABLE_TOOLS

    def _exec(name: str, args: dict[str, Any]) -> Any:
        fn = registry.get(name)
        if fn is None:
            raise _unknown_tool_error(name, registry)
        if inspect.iscoroutinefunction(fn):
            fut = asyncio.run_coroutine_threadsafe(fn(**args), loop)
            raw = fut.result(timeout=timeout_s)
        else:
            raw = fn(**args)
        if isinstance(raw, str):
            with contextlib.suppress(json.JSONDecodeError):
                return json.loads(raw)
        return raw

    return _exec


def run_sandbox(
    code: str,
    tool_executor: Callable[[str, dict[str, Any]], Any] | None = None,
    allowed_tools: set[str] | None = None,
    max_calls: int = 10,
    timeout_s: float = 15.0,
    max_output_chars: int = 4000,
    bwrap_bin: str | None = None,
) -> dict[str, Any]:
    """Executa código Python em sandbox `bubblewrap` mediando chamadas via RPC em pipes."""
    t0 = time.perf_counter()
    if not (code or "").strip():
        return {
            "success": False,
            "error": (
                "Parâmetro 'code' veio vazio (JSON de argumentos inválido ou truncado). "
                "Reenvie com um script Python válido e mais curto ou divida a escrita em partes."
            ),
            "output": "",
            "tool_calls_made": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    bwrap = bwrap_bin or shutil.which("bwrap") or DEFAULT_BWRAP_BIN
    if not os.path.exists(bwrap):
        return {
            "success": False,
            "error": f"bubblewrap não encontrado em {bwrap}.",
            "output": "",
            "tool_calls_made": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    executor = tool_executor or _default_tool_executor
    allow = allowed_tools if allowed_tools is not None else set(AVAILABLE_TOOLS.keys())
    cmd = build_bwrap_command(bwrap_bin=bwrap)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    tool_calls_made = 0
    deadline = t0 + max(1.0, float(timeout_s))
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"code": code}, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        while True:
            if time.perf_counter() > deadline:
                proc.kill()
                return {
                    "success": False,
                    "error": f"Timeout de {timeout_s:.1f}s atingido no sandbox.",
                    "output": "",
                    "tool_calls_made": tool_calls_made,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            line = proc.stdout.readline()
            if not line:
                stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
                return {
                    "success": False,
                    "error": f"Sandbox encerrou inesperadamente: {stderr_txt.strip()[:400]}",
                    "output": "",
                    "tool_calls_made": tool_calls_made,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            msg = json.loads(line)
            kind = msg.get("__rpc__")
            if kind == "call":
                tool_calls_made += 1
                t_name = str(msg.get("name") or "")
                t_args = msg.get("args") or {}
                if tool_calls_made > max_calls:
                    reply = {"ok": False, "error": f"Limite de {max_calls} chamadas excedido."}
                elif t_name not in allow:
                    reply = {"ok": False, "error": f"Ferramenta não permitida no sandbox: {t_name}"}
                else:
                    try:
                        res = executor(t_name, t_args if isinstance(t_args, dict) else {})
                        reply = {"ok": True, "result": res}
                    except Exception as exc:  # noqa: BLE001
                        reply = {"ok": False, "error": str(exc)}
                proc.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif kind == "done":
                err = str(msg.get("error") or "").strip()
                if "ModuleNotFoundError" in err and any(m in err for m in ("tool", "tools", "requests", "bs4", "httpx")):
                    err += "\nDica: nao importe bibliotecas de tool/rede no sandbox; use call_tool('nome_da_tool', arg=valor)."
                out = str(msg.get("output") or "")
                if len(out) > max_output_chars:
                    out = out[:max_output_chars] + "\n...[truncado]"
                return {
                    "success": not bool(err),
                    "output": out,
                    "error": err,
                    "tool_calls_made": tool_calls_made,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
    finally:
        with contextlib.suppress(Exception):
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2)
        with contextlib.suppress(Exception):
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


def measure_schema_savings() -> dict[str, Any]:
    """Calcula a redução exata de chars/tokens estimados entre ReAct (24 tools) e Code Mode (2 tools)."""
    react_chars = len(json.dumps(ALL_TOOL_SCHEMAS, ensure_ascii=False))
    cm_chars = len(json.dumps(CODE_MODE_TOOL_SCHEMAS, ensure_ascii=False))
    return {
        "react_tools_count": len(ALL_TOOL_SCHEMAS),
        "react_chars": react_chars,
        "react_est_tokens": react_chars // 4,
        "codemode_tools_count": len(CODE_MODE_TOOL_SCHEMAS),
        "codemode_chars": cm_chars,
        "codemode_est_tokens": cm_chars // 4,
        "reduction_pct": round((1.0 - cm_chars / react_chars) * 100.0, 2) if react_chars else 0.0,
    }
