"""Benchmark acadêmico e operacional de velocidade (TTFT, tok/s, VRAM/RAM e isolamento OCR CPU).

Executa contra `LLAMA_SERVER_URL`:
1. 1 rodada fria (`cold_prefix`) com o `prompts/system.md` estático;
2. N rodadas aquecidas (`--warm-runs`, padrão 3) reutilizando o mesmo prefixo para medir hit de KV Cache;
3. Opcionalmente (`--include-vision`), executa `VisionService` (OCR frio + quente em CPU) com o LLM
   carregado na VRAM, registrando o delta de VRAM na GPU AMD para comprovar isolamento 0-VRAM.

Salva automaticamente os resultados em:
- `docs/benchmarks/metrics_history.jsonl` (métricas completas estruturadas em JSONL)
- `docs/benchmarks/BENCHMARK_LOG.md` (tabela bilíngue PT-BR)
- `docs/benchmarks/BENCHMARK_LOG_EN.md` (tabela bilíngue EN)
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

BASE_URL = (os.getenv("LLAMA_SERVER_URL") or "http://localhost:8080/v1").rstrip("/")
MODEL_ALIAS = (os.getenv("LLAMA_MODEL_ALIAS") or "qwen-coder").strip()
TARGET_TOK_S = 50.0
BENCHMARK_DIR = ROOT / "docs" / "benchmarks"

WARM_PROMPTS = [
    "Liste 5 boas práticas curtas para evitar alucinações em agentes locais com ferramentas.",
    "Explique em 5 tópicos objetivos por que separar OCR em CPU de LLMs em GPU ajuda hardware modesto.",
    "Resuma em 5 pontos como o KV Cache estático reduz a latência em assistentes de voz locais.",
    "Cite 5 cuidados essenciais ao sincronizar memória episódica entre PostgreSQL e Redis.",
]


def read_amd_vram_mib() -> tuple[float | None, float | None]:
    """Lê VRAM usada e total (MiB) via sysfs drm/amdgpu quando disponível."""
    for used_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        total_path = used_path.replace("mem_info_vram_used", "mem_info_vram_total")
        try:
            used_b = int(Path(used_path).read_text(encoding="utf-8").strip())
            total_b = (
                int(Path(total_path).read_text(encoding="utf-8").strip())
                if Path(total_path).exists()
                else 0
            )
            return round(used_b / (1024 * 1024), 2), (
                round(total_b / (1024 * 1024), 2) if total_b > 0 else None
            )
        except Exception:
            continue
    return None, None


def read_cpu_model() -> str:
    """Obtém o modelo exato da CPU a partir de `/proc/cpuinfo`."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return os.uname().machine


def read_llama_process_rss_mib() -> float | None:
    """Soma a memória RSS (MiB) de processos `llama-server` ativos."""
    total_rss = 0
    found = False
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            if "llama-server" in name or "llama-server" in cmdline:
                mem = proc.info.get("memory_info")
                if mem is not None:
                    total_rss += int(mem.rss)
                    found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_rss / (1024 * 1024), 2) if found else None


def read_git_commit() -> str:
    """Retorna hash curto do commit atual do repositório."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


async def _run_pass(
    client: httpx.AsyncClient,
    label: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": MODEL_ALIAS,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    completion_tokens = 0
    server_gen_tok_s: float | None = None
    server_prompt_tok_s: float | None = None
    cache_n: int | None = None

    async with client.stream("POST", f"{BASE_URL}/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            usage = data.get("usage") or {}
            if usage.get("completion_tokens"):
                completion_tokens = int(usage["completion_tokens"])

            timings = data.get("timings") or {}
            if timings:
                if timings.get("predicted_per_second") is not None:
                    server_gen_tok_s = round(float(timings["predicted_per_second"]), 2)
                if timings.get("prompt_per_second") is not None:
                    server_prompt_tok_s = round(float(timings["prompt_per_second"]), 2)
                if timings.get("cache_n") is not None:
                    cache_n = int(timings["cache_n"])

            choices = data.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok = delta.get("content") or ""
                if tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1

    t_end = time.perf_counter()
    ttft_ms = round(((t_first or t_end) - t_start) * 1000.0, 2)
    total_ms = round((t_end - t_start) * 1000.0, 2)
    gen_elapsed = max(0.001, t_end - (t_first or t_start))
    effective_tokens = completion_tokens or chunks
    client_tok_s = round(effective_tokens / gen_elapsed, 2)
    effective_tok_s = server_gen_tok_s if server_gen_tok_s is not None else client_tok_s

    return {
        "label": label,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "tokens": effective_tokens,
        "client_tok_s": client_tok_s,
        "server_gen_tok_s": server_gen_tok_s,
        "server_prompt_tok_s": server_prompt_tok_s,
        "cache_n": cache_n,
        "tok_s": effective_tok_s,
    }


def _create_benchmark_png(path: Path) -> None:
    img = Image.new("RGB", (1100, 240), color=(248, 249, 250))
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 26)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((24, 32), "Aigis CPU Vision Benchmark - RapidOCR ONNX", fill=(20, 24, 30), font=font)
    draw.text(
        (24, 96),
        "VRAM RX 7600 isolada para LLM Qwen2.5-7B (~50 tok/s)",
        fill=(20, 24, 30),
        font=font,
    )
    img.save(path, format="PNG")


async def _run_vision_isolation_benchmark() -> dict[str, Any]:
    from perception.vision_service import VisionService

    vram_before_mib, _ = read_amd_vram_mib()
    tmp_path = Path(f"/tmp/aigis_bench_vision_{os.getpid()}.png")
    try:
        _create_benchmark_png(tmp_path)
        vs = VisionService.get_instance()
        cold_res = await vs.analyze_image(tmp_path)
        warm_res = await vs.analyze_image(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    vram_after_mib, _ = read_amd_vram_mib()
    vram_delta = (
        round(vram_after_mib - vram_before_mib, 2)
        if vram_before_mib is not None and vram_after_mib is not None
        else None
    )

    return {
        "engine_used": warm_res.engine_used,
        "cold_ms": cold_res.elapsed_ms,
        "warm_ms": warm_res.elapsed_ms,
        "ocr_confidence": round(warm_res.ocr_confidence, 4),
        "ocr_chars": len(warm_res.ocr_text or ""),
        "vram_before_mib": vram_before_mib,
        "vram_after_mib": vram_after_mib,
        "vram_delta_mib": vram_delta,
    }


def _ensure_markdown_header(md_path: Path, lang: str) -> None:
    if md_path.exists() and md_path.stat().st_size > 0:
        return
    md_path.parent.mkdir(parents=True, exist_ok=True)
    if lang == "pt":
        header = (
            "# Registro Acadêmico de Benchmarks — Project AIGIS\n\n"
            "Métricas empíricas de inferência local (`llama-server`), reutilização de KV Cache, consumo de memória e "
            "isolamento do Córtex Visual em CPU (`RapidOCR`), coletadas via [`tests/benchmark_llm_speed.py`](../../tests/benchmark_llm_speed.py).\n\n"
            "- **Metodologia:** 1 rodada fria (`cold_prefix`) + N rodadas aquecidas (`warm_1..N`) sobre o prefixo estático de `prompts/system.md`.\n"
            "- **Dados brutos estruturados:** [`metrics_history.jsonl`](metrics_history.jsonl).\n\n"
            "| Data/Hora | Label | Commit | KV Type | Cold TTFT (ms) | Warm TTFT mean±std (ms) | Warm Speed mean±std (tok/s) | VRAM Used (MiB) | RAM RSS (MiB) | Vision OCR / VRAM Δ | Notas |\n"
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |\n"
        )
    else:
        header = (
            "# Academic Benchmark Ledger — Project AIGIS\n\n"
            "Empirical metrics for local LLM inference (`llama-server`), KV Cache reuse, memory footprint, and "
            "CPU Vision Cortex isolation (`RapidOCR`), recorded via [`tests/benchmark_llm_speed.py`](../../tests/benchmark_llm_speed.py).\n\n"
            "- **Methodology:** 1 cold prefix pass (`cold_prefix`) + N warm passes (`warm_1..N`) reusing the static `prompts/system.md` prefix.\n"
            "- **Raw structured ledger:** [`metrics_history.jsonl`](metrics_history.jsonl).\n\n"
            "| Date/Time | Label | Commit | KV Type | Cold TTFT (ms) | Warm TTFT mean±std (ms) | Warm Speed mean±std (tok/s) | VRAM Used (MiB) | RAM RSS (MiB) | Vision OCR / VRAM Δ | Notes |\n"
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |\n"
        )
    md_path.write_text(header, encoding="utf-8")


def save_benchmark_record(record: dict[str, Any]) -> None:
    """Persiste o registro no JSONL estruturado e nas tabelas Markdown bilíngues."""
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    jsonl_path = BENCHMARK_DIR / "metrics_history.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    s = record["summary"]
    hw = record["hardware"]
    vis = record.get("vision")

    if vis:
        delta_str = f"{vis['vram_delta_mib']:+.1f} MiB" if vis.get("vram_delta_mib") is not None else "N/A"
        vis_col = f"cold {vis['cold_ms']}ms / warm {vis['warm_ms']}ms ({delta_str})"
    else:
        vis_col = "—"

    vram_col = f"{hw['vram_used_mib']:.1f}" if hw.get("vram_used_mib") is not None else "N/A"
    rss_col = f"{hw['llama_rss_mib']:.1f}" if hw.get("llama_rss_mib") is not None else "N/A"
    notes_col = (record.get("notes") or "—").replace("|", "/")

    row = (
        f"| {record['timestamp']} "
        f"| `{record['label']}` "
        f"| `{record['git_commit']}` "
        f"| `{record['kv_type']}` "
        f"| {s['cold_ttft_ms']:.1f} "
        f"| {s['warm_ttft_ms_mean']:.1f} ± {s['warm_ttft_ms_std']:.1f} "
        f"| **{s['warm_tok_s_mean']:.2f} ± {s['warm_tok_s_std']:.2f}** "
        f"| {vram_col} "
        f"| {rss_col} "
        f"| {vis_col} "
        f"| {notes_col} |\n"
    )

    for fname, lang in (("BENCHMARK_LOG.md", "pt"), ("BENCHMARK_LOG_EN.md", "en")):
        md_path = BENCHMARK_DIR / fname
        _ensure_markdown_header(md_path, lang)
        with md_path.open("a", encoding="utf-8") as fh:
            fh.write(row)


async def run_benchmark(args: argparse.Namespace) -> int:
    root_url = BASE_URL[:-3] if BASE_URL.endswith("/v1") else BASE_URL
    async with httpx.AsyncClient(timeout=120.0) as client:
        healthy = False
        for health_url in (f"{root_url}/health", f"{BASE_URL}/models"):
            try:
                r = await client.get(health_url, timeout=2.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except httpx.HTTPError:
                continue

        if not healthy:
            print(f"[OFFLINE] llama-server não está respondendo em {BASE_URL}.")
            print("Inicie com `./start_brain.sh` antes de rodar o benchmark.")
            return 1

        if args.short_prompt:
            system_prompt = (
                "Você é a Aigis, assistente pessoal técnica de Natanael. Responda de forma objetiva em PT-BR."
            )
        else:
            sys_path = ROOT / "prompts" / "system.md"
            system_prompt = (
                sys_path.read_text(encoding="utf-8")
                if sys_path.exists()
                else "Você é a Aigis, assistente pessoal técnica de Natanael."
            )

        cold = await _run_pass(
            client,
            "cold_prefix",
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"[BenchRun {int(time.time())}] Liste 6 vantagens práticas de separar OCR em CPU de LLMs em GPU no Linux.",
                },
            ],
            max_tokens=args.max_tokens,
        )

        warm_passes: list[dict[str, Any]] = []
        for idx in range(max(1, args.warm_runs)):
            prompt_text = WARM_PROMPTS[idx % len(WARM_PROMPTS)]
            wp = await _run_pass(
                client,
                f"warm_{idx + 1}",
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"(Execução {idx + 1}) {prompt_text}"},
                ],
                max_tokens=args.max_tokens,
            )
            warm_passes.append(wp)

    vision_metrics = await _run_vision_isolation_benchmark() if args.include_vision else None

    vram_used_mib, vram_total_mib = read_amd_vram_mib()
    rss_mib = read_llama_process_rss_mib()
    vm = psutil.virtual_memory()

    warm_ttfts = [p["ttft_ms"] for p in warm_passes]
    warm_speeds = [p["tok_s"] for p in warm_passes]

    warm_ttft_mean = round(statistics.mean(warm_ttfts), 2)
    warm_ttft_std = round(statistics.stdev(warm_ttfts), 2) if len(warm_ttfts) > 1 else 0.0
    warm_tok_mean = round(statistics.mean(warm_speeds), 2)
    warm_tok_std = round(statistics.stdev(warm_speeds), 2) if len(warm_speeds) > 1 else 0.0
    kv_speedup = round(cold["ttft_ms"] / max(0.01, warm_ttft_mean), 2)

    record: dict[str, Any] = {
        "timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "label": args.label,
        "git_commit": read_git_commit(),
        "endpoint": BASE_URL,
        "model": MODEL_ALIAS,
        "kv_type": args.kv_type,
        "short_prompt": bool(args.short_prompt),
        "max_tokens": args.max_tokens,
        "warm_runs": len(warm_passes),
        "notes": args.notes,
        "hardware": {
            "cpu": read_cpu_model(),
            "ram_total_gib": round(vm.total / (1024**3), 2),
            "ram_available_gib": round(vm.available / (1024**3), 2),
            "vram_used_mib": vram_used_mib,
            "vram_total_mib": vram_total_mib,
            "llama_rss_mib": rss_mib,
        },
        "cold_pass": cold,
        "warm_passes": warm_passes,
        "summary": {
            "cold_ttft_ms": cold["ttft_ms"],
            "cold_tok_s": cold["tok_s"],
            "warm_ttft_ms_mean": warm_ttft_mean,
            "warm_ttft_ms_std": warm_ttft_std,
            "warm_tok_s_mean": warm_tok_mean,
            "warm_tok_s_std": warm_tok_std,
            "kv_cache_speedup_x": kv_speedup,
        },
        "vision": vision_metrics,
    }

    if not args.no_save:
        save_benchmark_record(record)

    print("\n=== Benchmark Acadêmico LLM + Visão CPU (Aigis) ===")
    print(
        f"Label: {args.label} | KV: {args.kv_type} | Commit: {record['git_commit']} | Meta: >= {TARGET_TOK_S:.0f} tok/s"
    )
    print(
        f"CPU: {record['hardware']['cpu']} | VRAM Usada: {vram_used_mib} / {vram_total_mib} MiB | llama RSS: {rss_mib} MiB\n"
    )
    print(
        f"- {'cold_prefix':14s} | TTFT: {cold['ttft_ms']:7.1f} ms | "
        f"Tokens: {cold['tokens']:4d} | Vazão: {cold['tok_s']:6.2f} tok/s (client {cold['client_tok_s']:.2f})"
    )
    for wp in warm_passes:
        print(
            f"- {wp['label']:14s} | TTFT: {wp['ttft_ms']:7.1f} ms | "
            f"Tokens: {wp['tokens']:4d} | Vazão: {wp['tok_s']:6.2f} tok/s (client {wp['client_tok_s']:.2f}, cache_n={wp['cache_n']})"
        )
    print(
        f"\nResumo Warm ({len(warm_passes)} runs): TTFT = {warm_ttft_mean:.1f} ± {warm_ttft_std:.1f} ms "
        f"(KV Speedup {kv_speedup:.2f}x) | Vazão = {warm_tok_mean:.2f} ± {warm_tok_std:.2f} tok/s"
    )
    if vision_metrics:
        print(
            f"Visão CPU ({vision_metrics['engine_used']}): Cold = {vision_metrics['cold_ms']}ms | "
            f"Warm = {vision_metrics['warm_ms']}ms | Conf = {vision_metrics['ocr_confidence']:.2f} | "
            f"VRAM Δ = {vision_metrics['vram_delta_mib']} MiB"
        )
    if not args.no_save:
        print(f"Métricas salvas em: {BENCHMARK_DIR}/metrics_history.jsonl e BENCHMARK_LOG*.md")
    print()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark acadêmico LLM local + Visão CPU")
    parser.add_argument("--label", default="qwen2.5-7b_local", help="Identificador da execução")
    parser.add_argument(
        "--kv-type",
        default=os.getenv("LLAMA_KV_CACHE_TYPE", "unknown"),
        help="Tipo do KV cache (ex: f16, q8_0)",
    )
    parser.add_argument("--warm-runs", type=int, default=3, help="Número de rodadas aquecidas")
    parser.add_argument("--max-tokens", type=int, default=180, help="Limite de tokens por rodada")
    parser.add_argument(
        "--include-vision",
        action="store_true",
        help="Roda OCR em CPU concorrente e mede o delta de VRAM na GPU",
    )
    parser.add_argument(
        "--short-prompt",
        action="store_true",
        help="Usa system prompt curto (~60 tokens) para medir teto de vazão da GPU em contexto baixo",
    )
    parser.add_argument("--notes", default="", help="Observações adicionais do experimento")
    parser.add_argument("--no-save", action="store_true", help="Não grava arquivos em docs/benchmarks/")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_benchmark(parse_args())))
