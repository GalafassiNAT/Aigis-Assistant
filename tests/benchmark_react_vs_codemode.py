"""Benchmark TCC: Qwen2.5-7B vs Qwen3.5-9B e ReAct (24 tools) vs Code Mode (bubblewrap, 2 tools).

Execute no terminal nativo (onde `localhost:8080` não passa pelo proxy do sandbox):
    python tests/benchmark_react_vs_codemode.py --models qwen-coder,aigis-qwen35

Grava resultados estruturados em `docs/benchmarks/react_vs_codemode.jsonl`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.client import load_system_prompt  # noqa: E402
from core.code_mode import (  # noqa: E402
    CODE_MODE_TOOL_SCHEMAS,
    measure_schema_savings,
    run_sandbox,
    search_tools,
)
from tools.system import ALL_TOOL_SCHEMAS  # noqa: E402

BASE_URL = (os.getenv("LLAMA_SERVER_URL") or "http://localhost:8080/v1").rstrip("/")
OUT_JSONL = ROOT / "docs" / "benchmarks" / "react_vs_codemode.jsonl"

MOCK_TASKS: list[dict[str, str]] = [
    {
        "id": "rapidvideocr_path",
        "prompt": "não tenho o RapidVideOCR, queria usar ele no path /home/user/videos/aula.mkv",
        "expect_tool": "execute_command",
    },
    {
        "id": "list_and_filter_py",
        "prompt": "Liste os arquivos de '.' e diga quantos arquivos .py existem.",
        "expect_tool": "list_files",
    },
    {
        "id": "obsidian_daily",
        "prompt": "Cheque minhas notas diárias dos últimos 3 dias sobre foco.",
        "expect_tool": "read_daily_notes_context",
    },
]


def _read_amd_mib(metric: str) -> float | None:
    for path in sorted(glob.glob(f"/sys/class/drm/card*/device/{metric}")):
        try:
            return round(int(Path(path).read_text(encoding="utf-8").strip()) / (1024 * 1024), 1)
        except Exception:
            continue
    return None


def _mock_tool_executor(name: str, args: dict[str, Any]) -> Any:
    if name == "list_files":
        return {"success": True, "items": ["main.py", "README.md", "cli.py", "bus.py", "config.json"]}
    if name == "execute_command":
        return {"success": True, "stdout": "", "stderr": "which: no rapidvideocr"}
    if name == "read_daily_notes_context":
        return {"success": True, "days": [{"date": "2026-12-28", "focus": "Benchmarks Qwen3.5"}]}
    return {"success": True, "mock": True, "tool": name, "args": args}


def _run_speed_probe(client: httpx.Client, model: str, sys_prompt: str) -> dict[str, Any]:
    rows = []
    prompts = [
        ("cold", "Liste 5 vantagens curtas de atenção linear híbrida em 8 GB VRAM."),
        ("warm_1", "Resuma em 4 pontos por que OCR em CPU evita disputa de VRAM."),
        ("warm_2", "Cite 4 ganhos de busca híbrida BM25 + vetor no PostgreSQL."),
    ]
    for label, prompt in prompts:
        t0 = time.perf_counter()
        ttft_ms = None
        timings: dict[str, Any] = {}
        with client.stream(
            "POST",
            f"{BASE_URL}/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 200,
                "temperature": 0.2,
                "stream": True,
            },
            timeout=120.0,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("timings"):
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content") and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
        rows.append(
            {
                "pass": label,
                "ttft_ms": round(ttft_ms or 0.0, 1),
                "total_ms": round((time.perf_counter() - t0) * 1000, 1),
                "prompt_n": timings.get("prompt_n"),
                "pred_n": timings.get("predicted_n"),
                "pred_tps": round(float(timings.get("predicted_per_second") or 0.0), 2),
            }
        )
    return {
        "passes": rows,
        "vram_used_mib": _read_amd_mib("mem_info_vram_used"),
        "gtt_used_mib": _read_amd_mib("mem_info_gtt_used"),
    }


def _run_mode_task(client: httpx.Client, model: str, sys_prompt: str, task: dict[str, str], mode: str) -> dict[str, Any]:
    tools = ALL_TOOL_SCHEMAS if mode == "react" else CODE_MODE_TOOL_SCHEMAS
    t0 = time.perf_counter()
    resp = client.post(
        f"{BASE_URL}/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task["prompt"]},
            ],
            "tools": tools,
            "max_tokens": 300,
            "temperature": 0.1,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    timings = data.get("timings") or {}
    sandbox_ok = None
    called_names = [tc.get("function", {}).get("name") for tc in tool_calls]

    if mode == "codemode" and tool_calls:
        first_fn = tool_calls[0].get("function", {})
        raw_args = first_fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if first_fn.get("name") == "run_sandbox":
            sb = run_sandbox(str(args.get("code") or ""), tool_executor=_mock_tool_executor)
            sandbox_ok = bool(sb.get("success"))
        elif first_fn.get("name") == "search_tools":
            _ = search_tools(str(args.get("query") or ""))
            sandbox_ok = True

    return {
        "task_id": task["id"],
        "mode": mode,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "prompt_n": timings.get("prompt_n"),
        "pred_n": timings.get("predicted_n"),
        "called_tools": called_names,
        "expected_tool": task["expect_tool"],
        "sandbox_ok": sandbox_ok,
        "matched_expected": (task["expect_tool"] in called_names) if mode == "react" else sandbox_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen-coder,aigis-qwen35")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print("Schema savings:", json.dumps(measure_schema_savings(), ensure_ascii=False))
    sys_prompt = load_system_prompt(force_reload=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client() as client:
        for model in models:
            print(f"\n=== Benchmarking {model} ===")
            speed = _run_speed_probe(client, model, sys_prompt)
            for r in speed["passes"]:
                print(f"  [{r['pass']}] TTFT={r['ttft_ms']}ms | pred={r['pred_tps']} tok/s | pp_n={r['prompt_n']}")
            print(f"  VRAM={speed['vram_used_mib']} MiB | GTT={speed['gtt_used_mib']} MiB")

            task_results = []
            for task in MOCK_TASKS:
                for mode in ("react", "codemode"):
                    tr = _run_mode_task(client, model, sys_prompt, task, mode)
                    task_results.append(tr)
                    print(f"  [{mode}] {task['id']}: pp_n={tr['prompt_n']} | {tr['latency_ms']}ms | ok={tr['matched_expected']} | tools={tr['called_tools']}")

            record = {
                "timestamp": datetime.now().isoformat(),
                "model": model,
                "schema_savings": measure_schema_savings(),
                "speed": speed,
                "tasks": task_results,
            }
            with OUT_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nSalvo em {OUT_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
