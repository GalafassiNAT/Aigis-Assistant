# Registro Acadêmico de Benchmarks — Project AIGIS

Métricas empíricas de inferência local (`llama-server`), reutilização de KV Cache, consumo de memória e isolamento do Córtex Visual em CPU (`RapidOCR`), coletadas via [`tests/benchmark_llm_speed.py`](../../tests/benchmark_llm_speed.py).

- **Metodologia:** 1 rodada fria (`cold_prefix`) + N rodadas aquecidas (`warm_1..N`) sobre o prefixo estático de `prompts/system.md`.
- **Dados brutos estruturados:** [`metrics_history.jsonl`](metrics_history.jsonl).

| Data/Hora | Label | Commit | KV Type | Cold TTFT (ms) | Warm TTFT mean±std (ms) | Warm Speed mean±std (tok/s) | VRAM Used (MiB) | RAM RSS (MiB) | Vision OCR / VRAM Δ | Notas |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 2026-11-19 21:48:22 | `qwen2.5-7b-q4km_vulkan_kv-f16` | `dd16c54` | `f16` | 4222.5 | 144.5 ± 60.7 | **42.74 ± 0.04** | 6440.3 | 404.8 | cold 834ms / warm 387ms (+0.0 MiB) | Baseline f16 KV + FlashAttn + cache-reuse 256 + CPU RapidOCR concurrent test |
| 2026-11-19 22:46:49 | `qwen2.5-7b-q4km_vulkan_kv-q8_0` | `dd16c54` | `q8_0` | 4043.0 | 140.7 ± 43.1 | **41.77 ± 0.25** | 6210.0 | 447.3 | — | Quantized q8_0 KV + FlashAttn + cache-reuse 256 (full system.md ~3.3k tokens) |
| 2026-11-19 22:47:05 | `qwen2.5-7b-q4km_vulkan_kv-q8_0_short` | `dd16c54` | `q8_0` | 172.9 | 98.7 ± 0.3 | **43.65 ± 0.31** | 6210.5 | 571.8 | — | Short system prompt (~60 tokens) peak decode ceiling test on RX 7600 Vulkan |
| 2026-11-19 22:47:39 | `qwen2.5-7b-q4km_vulkan_kv-f16_short` | `dd16c54` | `f16` | 140.1 | 101.5 ± 2.6 | **44.54 ± 0.33** | 6401.4 | 461.2 | — | Short system prompt (~60 tokens) peak decode ceiling test for f16 winner on RX 7600 Vulkan |
| 2026-11-19 22:49:52 | `qwen2.5-7b-q4km_vulkan_kv-f16_fa-off` | `dd16c54` | `f16 (fa=off)` | 4969.4 | 130.7 ± 27.4 | **39.01 ± 0.12** | 6807.4 | 448.2 | — | Ablation: FlashAttn OFF + f16 KV + cache-reuse 256 (full system.md) |
| 2026-11-19 22:50:11 | `qwen2.5-7b-q4km_vulkan_kv-f16_fa-off_short` | `dd16c54` | `f16 (fa=off)` | 955.3 | 882.4 ± 45.9 | **43.77 ± 0.24** | 6808.0 | 680.0 | — | Ablation: FlashAttn OFF + f16 KV short prompt (~60 tokens) peak decode |
| 2026-11-19 22:50:32 | `qwen2.5-7b-q4km_vulkan_orig-flags_short` | `dd16c54` | `f16 (orig)` | 143.1 | 101.6 ± 2.0 | **44.54 ± 0.16** | 6379.3 | 462.1 | — | Control: original start_brain.sh flags without -t 8 or --cache-reuse |

---

## Fase 1 — Introspecção de Sistema & Estado Temporal (0% GPU)

Métricas coletadas via [`tests/benchmark_system_awareness.py`](../../tests/benchmark_system_awareness.py) (dados brutos em [`system_awareness_metrics.jsonl`](system_awareness_metrics.jsonl)).

| Data/Hora | Commit | `inspect_machine_state` (ms) | `fd` Tree (ms) | `rg` Search (ms) | Projects Atlas (ms) | Ledger Cold / Warm (ms) | RSS (MiB) | VRAM Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-11-24 22:58:38 | `dd16c54` | 169.44 ± 7.98 | 7.64 ± 0.13 | 4.54 ± 0.18 | 27.20 ± 0.75 | 31.16 / 0.00 | 99.5 | +8.5 MiB |
