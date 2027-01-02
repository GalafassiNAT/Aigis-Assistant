"""Cliente LLM principal da Aigis: orçamento de contexto, failover e loop streaming.

Módulos extraídos (Etapa R1):
- `core/prompt_builder.py`: System Prompt estático, limpeza de blocos passivos e contexto RAG/temporal.
- `core/tool_parser.py`: parser de chamadas de ferramenta, roteamento legado ReAct e guardrail.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from dotenv import load_dotenv
from loguru import logger
from openai import APIConnectionError, AsyncOpenAI, BadRequestError

from core.capabilities import allowed_tools_for_user, is_tool_allowed
from core.code_mode import (
    CODE_MODE_TOOL_SCHEMAS,
    make_async_safe_executor,
    run_sandbox,
    search_tools,
)
from core.model_router import (
    LocalModelOfflineError,
    ModelRouter,
    RouteDecision,
    sanitize_messages_for_cloud,
)
from core.prompt_builder import (
    build_turn_temporal_prefix,
    invalidate_system_prompt_cache,
    load_system_prompt,
    obter_contexto_cognitivo_completo,
    recuperar_contexto_memoria,
    strip_passive_blocks,
)
from core.tool_parser import (
    evaluate_hallucination_guard,
    extract_stream_result,
    extrair_tool_call,
    should_enable_tools,
)
from tools.system import ALL_TOOL_SCHEMAS, AVAILABLE_TOOLS

__all__ = [
    "LOCAL_CTX_CHARS_BUDGET",
    "MODEL_ALIAS",
    "chat",
    "client",
    "extrair_tool_call",
    "invalidate_system_prompt_cache",
    "is_code_mode_enabled",
    "load_system_prompt",
    "obter_contexto_cognitivo_completo",
    "recuperar_contexto_memoria",
    "should_enable_tools",
    "strip_passive_blocks",
]

load_dotenv()

client = AsyncOpenAI(
    base_url=os.getenv("LLAMA_SERVER_URL", "http://localhost:8080/v1"),
    api_key="no_need",
)

MODEL_ALIAS = os.getenv("LLAMA_MODEL_ALIAS", "qwen-coder")
LOCAL_CTX_CHARS_BUDGET = 16000


def is_code_mode_enabled() -> bool:
    """Define se o Code Mode (`search_tools` + `run_sandbox` via bubblewrap) está ativo por padrão."""
    return os.getenv("AIGIS_CODE_MODE", "true").strip().lower() in ("1", "true", "yes", "on")


def _prepare_outbound_messages(messages: list[dict], is_fallback: bool) -> list[dict]:
    return sanitize_messages_for_cloud(messages) if is_fallback else messages


def _estimate_chars(msgs: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in msgs)


def _pop_oldest_history_entry(msgs: list[dict]) -> bool:
    """Remove a entrada mais antiga preservando `system[0]` e a última query `user`."""
    if len(msgs) <= 2 or max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1) <= 1:
        return False
    removed = msgs.pop(1)
    while removed.get("tool_calls") and len(msgs) > 2 and msgs[1].get("role") == "tool":
        if max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1) <= 1:
            break
        msgs.pop(1)
    return True


def _trim_messages_for_budget(msgs: list[dict], max_chars: int) -> int:
    from core.compaction import compact_messages_for_budget

    return compact_messages_for_budget(msgs, max_chars)


def _is_context_overflow_error(err: Exception) -> bool:
    text = str(err).lower()
    return "exceeds the available context size" in text or "context_length_exceeded" in text


def _compute_local_message_budget(msgs: list[dict], tools: list[dict] | None) -> int:
    """Mantém pelo menos `system[0]` + 2500 chars de folga para histórico/turno atual."""
    sys_chars = _estimate_chars(msgs[:1])
    tools_overhead = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    return max(sys_chars + 2500, LOCAL_CTX_CHARS_BUDGET - tools_overhead)


async def _create_completion_with_failover(
    router: ModelRouter,
    route: RouteDecision,
    payload_messages: list[dict],
    tools: list[dict] | None,
    stream: bool,
) -> tuple[Any, RouteDecision]:
    """Executa Chat Completions com failover automático e recovery de estouro de contexto."""
    if not route.is_fallback:
        tools_overhead = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
        local_budget = _compute_local_message_budget(payload_messages, tools)
        trimmed = _trim_messages_for_budget(payload_messages, local_budget)
        if trimmed:
            logger.debug(
                f"[BrainTrim] Removidas {trimmed} msgs antigas "
                f"(budget={local_budget} chars, tools={tools_overhead} chars)."
            )

    req_kwargs: dict[str, Any] = {
        "model": route.model,
        "messages": _prepare_outbound_messages(payload_messages, route.is_fallback),
        "temperature": 0.2,
        "max_tokens": 2048,
        "stream": stream,
    }
    if tools is not None:
        req_kwargs["tools"] = tools

    try:
        resp = await route.client.chat.completions.create(**req_kwargs)
        return resp, route
    except BadRequestError as br_err:
        if route.provider != "local" or not _is_context_overflow_error(br_err):
            raise
        removed = sum(1 for _ in range(3) if _pop_oldest_history_entry(payload_messages))
        if removed == 0:
            raise
        logger.warning(f"[BrainTrim] Overflow local; removidas {removed} msgs e repetindo.")
        req_kwargs["messages"] = _prepare_outbound_messages(payload_messages, False)
        resp = await route.client.chat.completions.create(**req_kwargs)
        return resp, route
    except (APIConnectionError, httpx.ConnectError) as conn_err:
        if route.provider != "local":
            raise conn_err
        router.invalidate_local_health()
        fb = router.get_fallback_route(reason="local_error")
        if fb is None:
            raise LocalModelOfflineError() from conn_err
        req_kwargs["model"] = fb.model
        req_kwargs["messages"] = _prepare_outbound_messages(payload_messages, True)
        resp = await fb.client.chat.completions.create(**req_kwargs)
        return resp, fb


async def _stream_with_metrics(stream: Any, route: RouteDecision) -> AsyncGenerator[str, None]:
    """Itera tokens em streaming registrando TTFT e vazão média sem adicionar latência."""
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if t_first is None:
                t_first = (time.perf_counter() - t_start) * 1000
            chunks += 1
            yield chunk.choices[0].delta.content
    if chunks > 0 and t_first is not None:
        dt_s = max(time.perf_counter() - t_start, 1e-6)
        logger.debug(
            f"[BrainMetrics] provider={route.provider} model={route.model} "
            f"TTFT={t_first:.1f}ms chunks={chunks} rate={chunks / dt_s:.1f} chunks/s"
        )


async def _maybe_save_kv(router: ModelRouter, route: RouteDecision, prefix: str) -> None:
    if route.provider == "local" and prefix:
        try:
            await router.maybe_save_prefix_kv(route.model, prefix)
        except Exception:
            pass


async def _execute_tool_call(
    func_name: str, func_args: dict[str, Any], code_mode_on: bool,
    running_loop: asyncio.AbstractEventLoop, on_tool_start: Any, user_id: str | None = None,
) -> str:
    if on_tool_start is not None:
        try:
            res_cb = on_tool_start(func_name, func_args)
            if asyncio.iscoroutine(res_cb):
                asyncio.create_task(res_cb)
        except Exception:
            pass

    try:
        if code_mode_on and func_name == "search_tools":
            return await asyncio.to_thread(
                search_tools,
                str(func_args.get("query") or ""),
                int(func_args.get("max_results") or 6),
            )
        if code_mode_on and func_name == "run_sandbox":
            sb_exec = make_async_safe_executor(running_loop, AVAILABLE_TOOLS)
            sb_res = await asyncio.to_thread(
                run_sandbox, str(func_args.get("code") or ""),
                tool_executor=sb_exec, allowed_tools=allowed_tools_for_user(user_id),
            )
            return json.dumps(sb_res, ensure_ascii=False)
        if not is_tool_allowed(func_name, user_id):
            return json.dumps({"success": False, "error": f"Permissão negada para '{func_name}'."}, ensure_ascii=False)
        funcao = AVAILABLE_TOOLS[func_name]
        if inspect.iscoroutinefunction(funcao):
            return str(await funcao(**func_args))
        return str(await asyncio.to_thread(funcao, **func_args))
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


async def chat(
    messages: list[dict],
    max_tool_steps: int = 3,
    user_id: str | None = None,
    on_tool_start: Any = None,
    executed_tools_collector: list[dict] | None = None,
) -> AsyncGenerator[str, None]:
    """Loop principal preservando Prefix KV Cache, Code Mode padrão e fallback ReAct."""
    from core.clock import get_now_ptbr
    from memory.idle_dreamer import IdleDreamer

    await IdleDreamer.record_user_interaction()
    payload_messages = [dict(m) for m in messages]
    if not payload_messages or payload_messages[0].get("role") != "system":
        payload_messages.insert(0, {"role": "system", "content": load_system_prompt()})

    raw_user_query = ""
    clean_user_query = ""
    if payload_messages and payload_messages[-1].get("role") == "user":
        pergunta = payload_messages[-1].get("content") or ""
        raw_user_query = pergunta
        clean_user_query = strip_passive_blocks(raw_user_query)
        contexto_cognitivo = await obter_contexto_cognitivo_completo(
            clean_user_query or pergunta[:400], user_id=user_id
        )
        temporal_info = await build_turn_temporal_prefix(
            now_str=get_now_ptbr(),
            contexto_cognitivo=contexto_cognitivo,
            user_id=user_id,
        )
        payload_messages[-1] = {
            "role": "user",
            "content": f"{temporal_info}\n\n[Mensagem Atual do Usuário]:\n{pergunta}" if temporal_info else pergunta,
        }

    is_voice = raw_user_query.startswith("[Voz no PC]") or raw_user_query.startswith("[Comando por Voz no PC]")
    router = ModelRouter.get_instance()
    route = await router.select_route(user_text=clean_user_query, estimated_chars=_estimate_chars(payload_messages))

    system_prefix_prompt = (
        str(payload_messages[0].get("content") or "")
        if payload_messages and payload_messages[0].get("role") == "system"
        else ""
    )
    if route.provider == "local" and system_prefix_prompt:
        try:
            await router.maybe_restore_prefix_kv(route.model, system_prefix_prompt)
        except Exception:
            pass

    _trim_messages_for_budget(payload_messages, 80000 if route.is_fallback else LOCAL_CTX_CHARS_BUDGET)

    badge_emitted = False

    def _maybe_badge(current_route: RouteDecision) -> str | None:
        nonlocal badge_emitted
        if current_route.is_fallback and not is_voice and not badge_emitted:
            badge_emitted = True
            return f"☁️ *[Fallback externo: {current_route.reason}]*\n\n"
        return None

    code_mode_on = is_code_mode_enabled()
    active_tools: list[dict] | None = (
        CODE_MODE_TOOL_SCHEMAS
        if code_mode_on
        else (ALL_TOOL_SCHEMAS if should_enable_tools(raw_user_query, payload_messages) else None)
    )

    if active_tools is None:
        stream, route = await _create_completion_with_failover(router, route, payload_messages, None, True)
        if badge := _maybe_badge(route):
            yield badge
        async for token in _stream_with_metrics(stream, route):
            yield token
        await _maybe_save_kv(router, route, system_prefix_prompt)
        return

    valid_tool_names = {"search_tools", "run_sandbox"} if code_mode_on else set(AVAILABLE_TOOLS.keys())
    effective_max_steps = max(max_tool_steps, 4) if code_mode_on else max_tool_steps
    running_loop = asyncio.get_running_loop()
    executed_tools_in_turn = 0

    for _ in range(effective_max_steps):
        if code_mode_on:
            stream, route = await _create_completion_with_failover(router, route, payload_messages, active_tools, True)
            content_parts: list[str] = []
            tc_map: dict[int, dict[str, Any]] = {}
            pending_buf = ""
            streaming_text = False
            saw_tool_call = False
            t_req = time.perf_counter()
            t_first: float | None = None

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "tool_calls", None):
                    saw_tool_call = True
                    for tc_delta in delta.tool_calls:
                        idx = int(getattr(tc_delta, "index", 0) or 0)
                        entry = tc_map.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc_delta, "id", None):
                            entry["id"] = tc_delta.id
                        fn_d = getattr(tc_delta, "function", None)
                        if fn_d is not None:
                            entry["name"] += getattr(fn_d, "name", None) or ""
                            entry["arguments"] += getattr(fn_d, "arguments", None) or ""
                    continue
                tok = getattr(delta, "content", None) or ""
                if not tok:
                    continue
                if t_first is None:
                    t_first = (time.perf_counter() - t_req) * 1000
                content_parts.append(tok)
                if saw_tool_call:
                    continue
                if streaming_text:
                    yield tok
                else:
                    pending_buf += tok
                    stripped = pending_buf.lstrip()
                    if stripped.startswith("<"):
                        continue
                    if len(stripped) >= 12 or ("\n" in stripped and not stripped.startswith("{")):
                        if badge := _maybe_badge(route):
                            yield badge
                        streaming_text = True
                        yield pending_buf
                        pending_buf = ""

            func_name, func_args, tool_id, conteudo = extract_stream_result(content_parts, tc_map)
            if t_first is not None and not saw_tool_call:
                logger.debug(f"[CodeModeStream] TTFT={t_first:.1f}ms model={route.model}")
            if streaming_text and (not func_name or func_name not in valid_tool_names):
                directive = evaluate_hallucination_guard(
                    user_query=clean_user_query,
                    assistant_content=conteudo,
                    executed_tools_count=executed_tools_in_turn,
                    code_mode_on=code_mode_on,
                )
                if not directive:
                    await _maybe_save_kv(router, route, system_prefix_prompt)
                    return
                payload_messages.append({"role": "assistant", "content": conteudo})
                payload_messages.append({"role": "user", "content": directive})
                yield "\n\n---\n⚠️ *Verificando com ferramenta real antes de confirmar...*\n\n"
                continue
        else:
            response, route = await _create_completion_with_failover(router, route, payload_messages, active_tools, False)
            response_message = response.choices[0].message
            func_name, func_args, tool_id = extrair_tool_call(response_message)
            conteudo = response_message.content or ""

        if not func_name or func_name not in valid_tool_names:
            directive = evaluate_hallucination_guard(
                user_query=clean_user_query,
                assistant_content=conteudo,
                executed_tools_count=executed_tools_in_turn,
                code_mode_on=code_mode_on,
            )
            if directive:
                payload_messages.append({"role": "user", "content": directive})
                continue

            if "<tool_call>" in conteudo or "<function" in conteudo:
                conteudo = re.sub(r"<(?:tool_call|function)[^>]*>.*", "", conteudo, flags=re.DOTALL).strip()
            if badge := _maybe_badge(route):
                yield badge
            yield conteudo or "Comando processado com sucesso."
            await _maybe_save_kv(router, route, system_prefix_prompt)
            return

        args_dict = func_args if isinstance(func_args, dict) else {}
        resultado = await _execute_tool_call(func_name, args_dict, code_mode_on, running_loop, on_tool_start, user_id)

        call_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_id or "call_0",
                    "type": "function",
                    "function": {"name": func_name, "arguments": json.dumps(args_dict)},
                }
            ],
        }
        tool_msg = {
            "role": "tool",
            "tool_call_id": tool_id or "call_0",
            "content": f"[Fonte: tool:{func_name}]\n{resultado}",
        }
        messages.append(call_msg)
        messages.append(tool_msg)
        payload_messages.append(call_msg)
        payload_messages.append(tool_msg)
        executed_tools_in_turn += 1
        if code_mode_on and streaming_text:
            yield "\n\n"
        if executed_tools_collector is not None:
            executed_tools_collector.append({"tool_call": call_msg["tool_calls"][0], "result": tool_msg})

    payload_messages.append(
        {"role": "user", "content": "Responda agora ao pedido original em texto final com base no que já obteve, sem chamar mais ferramentas."}
    )
    stream, route = await _create_completion_with_failover(router, route, payload_messages, None, True)
    if badge := _maybe_badge(route):
        yield badge
    async for token in _stream_with_metrics(stream, route):
        yield token
    await _maybe_save_kv(router, route, system_prefix_prompt)
