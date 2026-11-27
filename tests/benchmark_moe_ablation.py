"""Harness acadêmico da Fase 2: ablação Híbrida CPU-MoE + GPU no `llama-server`.

Permite baixar (sob comando explícito `--download`) um modelo Mixture-of-Experts GGUF
(`unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF`) e executar uma varredura controlada de
`--cpu-moe` / `--n-cpu-moe N`, gravando todas as métricas em `docs/benchmarks/`.

Exemplos:
    # Apenas baixar quantização recomendada (16.48 GiB):
    /home/nora/micromamba/envs/aigis/bin/python tests/benchmark_moe_ablation.py --download UD-Q4_K_XL --download-only

    # Executar varredura MoE completa (all, 44, 40) e comparar contra Qwen2.5-7B:
    /home/nora/micromamba/envs/aigis/bin/python tests/benchmark_moe_ablation.py --sweep all,44,40 --warm-runs 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
HF_REPO_DEFAULT = "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF"

QUANT_FILENAMES = {
    "UD-Q4_K_XL": "Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf",
    "Q4_K_M": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
    "IQ4_XS": "Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf",
    "UD-Q3_K_XL": "Qwen3-30B-A3B-Instruct-2507-UD-Q3_K_XL.gguf",
    "Q3_K_M": "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
}


def download_moe_model(quant: str, repo_id: str = HF_REPO_DEFAULT) -> Path:
    from huggingface_hub import hf_hub_download

    filename = QUANT_FILENAMES.get(quant, quant)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Download] Baixando {repo_id}/{filename} para {MODELS_DIR} ...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(MODELS_DIR),
    )
    return Path(downloaded)


def discover_local_moe_model(explicit_path: str | None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        return p if p.exists() else None
    for pat in ("*30B*A3B*.gguf", "*moe*.gguf", "*MoE*.gguf"):
        matches = sorted(MODELS_DIR.glob(pat))
        if matches:
            return matches[0]
    return None


def wait_server_health(proc: subprocess.Popen, timeout_s: int = 90) -> bool:
    for _ in range(timeout_s):
        if proc.poll() is not None:
            return False
        try:
            r = httpx.get("http://localhost:8080/health", timeout=1.5)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    return False


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    subprocess.run(["pkill", "-x", "llama-server"], check=False, stderr=subprocess.DEVNULL)


def run_single_sweep(
    model_path: Path,
    cpu_moe_val: str,
    kv_type: str,
    warm_runs: int,
    include_short: bool,
    reasoning: str = "",
    reasoning_budget: str = "",
) -> bool:
    log_path = Path(f"/tmp/aigis_moe_{cpu_moe_val}.log")
    env = dict(os.environ)
    env.update(
        {
            "LLAMA_PROFILE": "moe",
            "LLAMA_MODEL_PATH": str(model_path),
            "LLAMA_CPU_MOE": str(cpu_moe_val),
            "LLAMA_KV_CACHE_TYPE": kv_type,
        }
    )
    if reasoning:
        env["LLAMA_REASONING"] = reasoning
    if reasoning_budget != "":
        env["LLAMA_REASONING_BUDGET"] = reasoning_budget

    suffix = ""
    if reasoning == "off" or reasoning_budget == "0":
        suffix = "_nothink"

    print(
        f"\n=== Iniciando Sweep MoE: cpu_moe={cpu_moe_val} | kv={kv_type} | "
        f"reasoning={reasoning or 'auto'} (budget={reasoning_budget or 'default'}) | model={model_path.name} ==="
    )
    proc: subprocess.Popen | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                ["bash", str(ROOT / "start_brain.sh")],
                cwd=str(ROOT),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            if not wait_server_health(proc, timeout_s=90):
                print(f"[FALHA] llama-server não subiu com cpu_moe={cpu_moe_val} (possível OOM VRAM).")
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                for ln in tail:
                    print("  |", ln)
                return False

        model_tag = model_path.stem.lower()
        bench_py = sys.executable

        cmd_full = [
            bench_py,
            str(ROOT / "tests" / "benchmark_llm_speed.py"),
            "--label",
            f"{model_tag}_cmoe-{cpu_moe_val}{suffix}",
            "--kv-type",
            f"{kv_type} (cmoe={cpu_moe_val}{suffix})",
            "--warm-runs",
            str(warm_runs),
            "--notes",
            f"Phase 2 Hybrid CPU-MoE ablation: cpu_moe={cpu_moe_val}, reasoning={reasoning or 'auto'}, full system.md",
        ]
        subprocess.run(cmd_full, cwd=str(ROOT), check=True)

        if include_short:
            cmd_short = [
                bench_py,
                str(ROOT / "tests" / "benchmark_llm_speed.py"),
                "--label",
                f"{model_tag}_cmoe-{cpu_moe_val}{suffix}_short",
                "--kv-type",
                f"{kv_type} (cmoe={cpu_moe_val}{suffix})",
                "--warm-runs",
                str(warm_runs),
                "--short-prompt",
                "--notes",
                f"Phase 2 Hybrid CPU-MoE ablation: cpu_moe={cpu_moe_val}, reasoning={reasoning or 'auto'}, short prompt (~60 tok)",
            ]
            subprocess.run(cmd_short, cwd=str(ROOT), check=True)
        return True
    finally:
        stop_server(proc)
        if log_path.exists():
            log_path.unlink(missing_ok=True)
        time.sleep(2.0)


def print_baseline_comparison() -> None:
    jsonl = ROOT / "docs" / "benchmarks" / "metrics_history.jsonl"
    if not jsonl.exists():
        return
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return
    print("\n=== Comparativo Consolidado (Baseline 7B GPU vs Fase 2 MoE Híbrido) ===")
    for r in rows:
        if any(k in r["label"] for k in ("kv-f16", "cmoe-")):
            s = r["summary"]
            hw = r["hardware"]
            print(
                f"- {r['label']:52s} | Warm TTFT: {s['warm_ttft_ms_mean']:6.1f} ms | "
                f"Speed: {s['warm_tok_s_mean']:5.2f} tok/s | VRAM: {hw['vram_used_mib']} MiB | RSS: {hw['llama_rss_mib']} MiB"
            )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablação acadêmica Fase 2: CPU-MoE + GPU")
    parser.add_argument("--model", default="", help="Caminho para o arquivo GGUF MoE local")
    parser.add_argument(
        "--download",
        choices=list(QUANT_FILENAMES.keys()),
        help="Baixa a quantização escolhida de unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
    )
    parser.add_argument("--download-only", action="store_true", help="Apenas baixa o GGUF sem rodar benchmark")
    parser.add_argument("--sweep", default="all,44,40", help="Lista separada por vírgula de valores LLAMA_CPU_MOE")
    parser.add_argument("--kv-type", default="q8_0", help="Tipo de KV cache durante ablação MoE (padrão: q8_0)")
    parser.add_argument("--warm-runs", type=int, default=3, help="Rodadas aquecidas por ponto da varredura")
    parser.add_argument("--include-short", action="store_true", help="Inclui medição em prompt curto (~60 tokens)")
    parser.add_argument("--reasoning", default="", choices=["", "on", "off", "auto"], help="Controla modo thinking/reasoning do llama-server")
    parser.add_argument("--reasoning-budget", default="", help="Orçamento de tokens de thinking (ex: 0 para desligar)")
    args = parser.parse_args()

    model_path = download_moe_model(args.download) if args.download else discover_local_moe_model(args.model)
    if args.download_only:
        print(f"[OK] Modelo disponível em: {model_path}")
        return 0

    if model_path is None or not model_path.exists():
        print("[ERRO] Nenhum modelo MoE GGUF encontrado em `models/`.")
        print("Use `--download UD-Q4_K_XL` (16.48 GiB) ou `--download IQ4_XS` (15.25 GiB) ou `--model /caminho.gguf`.")
        return 1

    for val in [v.strip() for v in args.sweep.split(",") if v.strip()]:
        run_single_sweep(
            model_path=model_path,
            cpu_moe_val=val,
            kv_type=args.kv_type,
            warm_runs=args.warm_runs,
            include_short=args.include_short,
            reasoning=args.reasoning,
            reasoning_budget=args.reasoning_budget,
        )

    print_baseline_comparison()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
