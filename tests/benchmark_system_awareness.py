"""Benchmark acadêmico Fase 1: latência de SystemAtlas (`fd`/`rg`/psutil), TemporalStateLedger e 0-VRAM."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.temporal_state import TemporalStateLedger  # noqa: E402
from perception.system_atlas import SystemAtlas, read_amd_vram_usage_mib  # noqa: E402

BENCHMARK_DIR = ROOT / "docs" / "benchmarks"
JSONL_PATH = BENCHMARK_DIR / "system_awareness_metrics.jsonl"
ITERATIONS = 5


def _measure_sync(fn, *args: Any) -> dict[str, float]:
    samples: list[float] = []
    for _ in range(ITERATIONS):
        t0 = time.perf_counter()
        fn(*args)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(statistics.mean(samples), 2),
        "std_ms": round(statistics.stdev(samples), 2) if len(samples) > 1 else 0.0,
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
    }


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                text=True,
                timeout=2,
                stderr=subprocess.DEVNULL,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _append_phase1_markdown(record: dict[str, Any]) -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    m = record["metrics"]
    vram_delta = record["vram_delta_mib"]
    vram_str = f"{vram_delta:+.1f} MiB" if vram_delta is not None else "N/A"

    for fname, lang in (("BENCHMARK_LOG.md", "pt"), ("BENCHMARK_LOG_EN.md", "en")):
        md_path = BENCHMARK_DIR / fname
        existing = md_path.read_text(encoding="utf-8") if md_path.exists() else ""

        section_marker = (
            "## Fase 1 — Introspecção de Sistema & Estado Temporal (0% GPU)"
            if lang == "pt"
            else "## Phase 1 — System Introspection & Temporal Ledger (0% GPU)"
        )
        if section_marker not in existing:
            if lang == "pt":
                header = (
                    f"\n---\n\n{section_marker}\n\n"
                    f"Métricas coletadas via [`tests/benchmark_system_awareness.py`](../../tests/benchmark_system_awareness.py) "
                    f"(dados brutos em [`system_awareness_metrics.jsonl`](system_awareness_metrics.jsonl)).\n\n"
                    "| Data/Hora | Commit | `inspect_machine_state` (ms) | `fd` Tree (ms) | `rg` Search (ms) | Projects Atlas (ms) | Ledger Cold / Warm (ms) | RSS (MiB) | VRAM Δ |\n"
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
                )
            else:
                header = (
                    f"\n---\n\n{section_marker}\n\n"
                    f"Metrics captured via [`tests/benchmark_system_awareness.py`](../../tests/benchmark_system_awareness.py) "
                    f"(raw data in [`system_awareness_metrics.jsonl`](system_awareness_metrics.jsonl)).\n\n"
                    "| Date/Time | Commit | `inspect_machine_state` (ms) | `fd` Tree (ms) | `rg` Search (ms) | Projects Atlas (ms) | Ledger Cold / Warm (ms) | RSS (MiB) | VRAM Δ |\n"
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
                )
            with md_path.open("a", encoding="utf-8") as fh:
                fh.write(header)

        row = (
            f"| {record['timestamp']} "
            f"| `{record['git_commit']}` "
            f"| {m['inspect_machine_state']['mean_ms']:.2f} ± {m['inspect_machine_state']['std_ms']:.2f} "
            f"| {m['inspect_directory_tree_fd']['mean_ms']:.2f} ± {m['inspect_directory_tree_fd']['std_ms']:.2f} "
            f"| {m['search_codebase_rg']['mean_ms']:.2f} ± {m['search_codebase_rg']['std_ms']:.2f} "
            f"| {m['build_projects_atlas']['mean_ms']:.2f} ± {m['build_projects_atlas']['std_ms']:.2f} "
            f"| {m['temporal_ledger_cold_ms']:.2f} / {m['temporal_ledger_warm']['mean_ms']:.2f} "
            f"| {record['process_rss_mib']:.1f} "
            f"| {vram_str} |\n"
        )
        with md_path.open("a", encoding="utf-8") as fh:
            fh.write(row)


async def run() -> int:
    atlas = SystemAtlas.get_instance()
    ledger = TemporalStateLedger.get_instance()
    vram_before = read_amd_vram_usage_mib().get("used_mib")

    m_machine = _measure_sync(atlas.inspect_machine_state, 8)
    m_tree = _measure_sync(atlas.inspect_directory_tree, str(ROOT), 3, 80)
    m_rg = _measure_sync(atlas.search_codebase, "ModelRouter", str(ROOT), "*.py", 30)
    m_projects = _measure_sync(atlas.build_projects_atlas)

    ledger.invalidate_cache("local:owner")
    t_cold = time.perf_counter()
    await ledger.compile_state(user_id="local:owner", force_refresh=True)
    cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

    warm_samples: list[float] = []
    for _ in range(ITERATIONS):
        t0 = time.perf_counter()
        await ledger.compile_state(user_id="local:owner", force_refresh=False)
        warm_samples.append((time.perf_counter() - t0) * 1000.0)

    vram_after = read_amd_vram_usage_mib().get("used_mib")
    vram_delta = (
        round(vram_after - vram_before, 2)
        if vram_before is not None and vram_after is not None
        else None
    )
    rss_mib = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)

    record = {
        "timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(),
        "iterations": ITERATIONS,
        "process_rss_mib": rss_mib,
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "vram_delta_mib": vram_delta,
        "metrics": {
            "inspect_machine_state": m_machine,
            "inspect_directory_tree_fd": m_tree,
            "search_codebase_rg": m_rg,
            "build_projects_atlas": m_projects,
            "temporal_ledger_cold_ms": cold_ms,
            "temporal_ledger_warm": {
                "mean_ms": round(statistics.mean(warm_samples), 3),
                "std_ms": round(statistics.stdev(warm_samples), 3),
            },
        },
    }

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    _append_phase1_markdown(record)

    print("\n=== Benchmark Fase 1 — SystemAtlas & TemporalStateLedger (0% GPU) ===")
    print(f"RSS Processo: {rss_mib:.1f} MiB | VRAM Delta: {vram_delta} MiB\n")
    print(f"- inspect_machine_state : {m_machine['mean_ms']:6.2f} ± {m_machine['std_ms']:.2f} ms")
    print(f"- inspect_directory_tree: {m_tree['mean_ms']:6.2f} ± {m_tree['std_ms']:.2f} ms (fd)")
    print(f"- search_codebase       : {m_rg['mean_ms']:6.2f} ± {m_rg['std_ms']:.2f} ms (rg)")
    print(f"- build_projects_atlas  : {m_projects['mean_ms']:6.2f} ± {m_projects['std_ms']:.2f} ms")
    print(
        f"- temporal_ledger       : cold={cold_ms:.2f} ms | warm(TTL)={record['metrics']['temporal_ledger_warm']['mean_ms']:.3f} ms"
    )
    print(f"\nSalvo em: {JSONL_PATH} e BENCHMARK_LOG*.md\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
