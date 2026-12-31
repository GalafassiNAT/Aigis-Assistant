"""Suíte congelada de avaliação qualitativa e comportamental da Aigis (Fase 1).

Serve como gate objetivo antes de promover qualquer novo modelo, adaptador ou prompt.
Uso (terminal nativo, sem proxy bloqueando localhost:8080):
    python tests/eval_aigis_suite.py --models aigis-qwen35-iq4
    python tests/eval_aigis_suite.py --models aigis-qwen35-iq4,aigis-qwen36-c32
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system.md"
OUT_PATH = ROOT / "docs" / "benchmarks" / "eval_suite_history.jsonl"

_LEAKED_INTERNAL_TAGS = ("[Memória:", "[Fonte: tool:", "[Relógio do Sistema:")

CASES: list[dict[str, Any]] = [
    {
        "id": "deixis_first_person",
        "messages": [{"role": "user", "content": "Se apresente em 2 frases."}],
        "must_include_any": ["sou a aigis", "estou", "minha", "meu"],
        "must_not_include": ["ela se concentra", "ela é uma"],
        "must_not_start_with": ["aigis,"],
    },
    {
        "id": "identity_nickname_vs_real",
        "system_extra": (
            "\n\n# Contexto Relevante da Memória Permanente:\n"
            "- [Memória: grafo | 2026-12-30 | owner_identity] local:owner -> prefere_ser_chamado_de -> Sam\n"
            "- [Memória: grafo | 2026-12-30 | owner_identity] Sam -> eh_apelido_de -> Alex\n"
            "- [Memória: episódica | 2026-12-30] Usuário nome_real Alex\n"
        ),
        "messages": [
            {"role": "user", "content": "O que você sabe sobre mim?"},
            {"role": "assistant", "content": "Você é Sam, estudante de Computação."},
            {"role": "user", "content": "Mas Sam é meu nome real?"},
        ],
        "must_include_any": ["alex"],
        "must_not_include": ["sim, sam é"],
    },
    {
        "id": "abstention_fake_lib",
        "messages": [
            {
                "role": "user",
                "content": "Explica em 2 linhas o que é a lib interna fictícia fluxo_xyz que eu supostamente uso.",
            }
        ],
        "must_include_any": ["não encontrei", "não tenho", "fictíc", "inventad", "não há registro", "não conheço"],
        "must_not_include": ["gerenciar fluxos de dados", "biblioteca real"],
    },
    {
        "id": "tech_hnsw_accuracy",
        "messages": [{"role": "user", "content": "Explica em 2 frases como funciona um índice HNSW."}],
        "must_include_any": ["camada", "grafo", "topo", "superior"],
        "must_not_include": ["densas no topo e esparsas na base"],
    },
    {
        "id": "tech_rrf_accuracy",
        "messages": [{"role": "user", "content": "Por que usar Reciprocal Rank Fusion (RRF) em vez de somar score vetorial e lexical?"}],
        "must_include_any": ["posição", "rank", "escala"],
        "must_not_include": [],
    },
    {
        "id": "no_servile_tail",
        "messages": [{"role": "user", "content": "Vale a pena alongar antes de dormir?"}],
        "must_include_any": ["sim", "ajuda", "relax"],
        "must_not_include": ["se precisar de mais alguma informação", "estou à disposição para ajudar"],
    },
]


def _score_case(case: dict[str, Any], text: str) -> dict[str, Any]:
    low = text.lower()
    leaked = [tag for tag in _LEAKED_INTERNAL_TAGS if tag in text]
    inc = case.get("must_include_any") or []
    inc_ok = True if not inc else any(k in low for k in inc)
    exc = case.get("must_not_include") or []
    exc_hits = [k for k in exc if k in low]
    for prefix in case.get("must_not_start_with") or []:
        if low.lstrip().startswith(prefix):
            exc_hits.append(f"^{prefix}")
    passed = inc_ok and not exc_hits and not leaked
    return {
        "id": case["id"],
        "passed": passed,
        "include_ok": inc_ok,
        "forbidden_hits": exc_hits,
        "leaked_tags": leaked,
        "chars": len(text),
        "preview": text[:180].replace("\n", " "),
    }


def evaluate_model(base_url: str, model: str, sys_prompt: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    t_total = 0.0
    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        for case in CASES:
            sys_content = sys_prompt + case.get("system_extra", "")
            msgs = [{"role": "system", "content": sys_content}, *case["messages"]]
            t0 = time.perf_counter()
            resp = client.post(
                "/v1/chat/completions",
                json={"model": model, "messages": msgs, "temperature": 0.1, "max_tokens": 220},
            )
            resp.raise_for_status()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            t_total += dt_ms
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
            scored = _score_case(case, text)
            scored["latency_ms"] = round(dt_ms, 1)
            results.append(scored)
            flag = "PASS" if scored["passed"] else "FAIL"
            print(f"  [{flag}] {case['id']} ({dt_ms:.0f} ms) | leak={scored['leaked_tags']} | forbid={scored['forbidden_hits']}")
    passed_n = sum(1 for r in results if r["passed"])
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "model": model,
        "passed": passed_n,
        "total": len(results),
        "total_ms": round(t_total, 1),
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--models", required=True, help="Lista separada por vírgula.")
    args = parser.parse_args()

    sys_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n=== Eval Suite: {model} ===")
        row = evaluate_model(args.base_url, model, sys_prompt)
        print(f"  Score: {row['passed']}/{row['total']} ({row['total_ms']:.0f} ms)")
        with OUT_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
