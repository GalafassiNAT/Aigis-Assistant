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
| 2026-11-26 23:07:25 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-all` | `fa29cc0` | `q8_0 (cmoe=all)` | 16963.0 | 1552.9 ± 115.6 | **19.36 ± 0.03** | 3324.2 | 16696.8 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=all, full system.md |
| 2026-11-26 23:08:06 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-all_short` | `fa29cc0` | `q8_0 (cmoe=all)` | 1804.6 | 1442.6 ± 10.5 | **19.66 ± 0.16** | 3322.7 | 16834.7 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=all, short prompt (~60 tok) |
| 2026-11-26 23:09:06 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-44` | `fa29cc0` | `q8_0 (cmoe=44)` | 15315.9 | 1386.6 ± 22.5 | **20.51 ± 0.07** | 4715.6 | 15313.4 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=44, full system.md |
| 2026-11-26 23:09:47 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-44_short` | `fa29cc0` | `q8_0 (cmoe=44)` | 1714.8 | 1360.5 ± 11.7 | **20.82 ± 0.05** | 4717.6 | 15509.9 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=44, short prompt (~60 tok) |
| 2026-11-26 23:10:44 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-40` | `fa29cc0` | `q8_0 (cmoe=40)` | 14244.6 | 1278.4 ± 14.9 | **21.75 ± 0.10** | 6088.1 | 13895.2 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=40, full system.md |
| 2026-11-26 23:11:22 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-40_short` | `fa29cc0` | `q8_0 (cmoe=40)` | 1573.3 | 1249.5 ± 1.6 | **21.90 ± 0.19** | 6118.1 | 14119.0 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=40, short prompt (~60 tok) |
| 2026-11-26 23:33:35 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-38` | `fa29cc0` | `q8_0 (cmoe=38)` | 13678.8 | 1212.5 ± 11.4 | **22.49 ± 0.21** | 6823.0 | 13196.2 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=38, full system.md |
| 2026-11-26 23:34:28 | `qwen3-30b-a3b-instruct-2507-ud-q4_k_xl_cmoe-36` | `fa29cc0` | `q8_0 (cmoe=36)` | 13148.5 | 1156.4 ± 14.7 | **23.30 ± 0.05** | 7471.8 | 12525.0 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=36, full system.md |
| 2026-11-26 23:39:22 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-all` | `fa29cc0` | `q8_0 (cmoe=all)` | 21546.8 | 8096.1 ± 82.2 | **23.58 ± 0.32** | 3530.0 | 14000.9 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=all, full system.md |
| 2026-11-26 23:39:57 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-all_short` | `fa29cc0` | `q8_0 (cmoe=all)` | 9489.8 | 8360.0 ± 347.0 | **23.91 ± 0.07** | 3405.2 | 14302.6 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=all, short prompt (~60 tok) |
| 2026-11-26 23:40:42 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-24` | `fa29cc0` | `q8_0 (cmoe=24)` | 18003.1 | 7113.1 ± 30.8 | **26.81 ± 0.12** | 5905.9 | 11668.0 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=24, full system.md |
| 2026-11-26 23:41:13 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-24_short` | `fa29cc0` | `q8_0 (cmoe=24)` | 8351.8 | 7300.7 ± 288.9 | **27.33 ± 0.04** | 5873.2 | 11951.7 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=24, short prompt (~60 tok) |
| 2026-11-26 23:41:55 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-20` | `fa29cc0` | `q8_0 (cmoe=20)` | 16167.0 | 6537.9 ± 15.0 | **29.11 ± 0.08** | 7491.2 | 9898.5 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=20, full system.md |
| 2026-11-26 23:42:22 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-20_short` | `fa29cc0` | `q8_0 (cmoe=20)` | 7481.1 | 6656.8 ± 200.2 | **29.79 ± 0.16** | 7480.4 | 10154.5 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=20, short prompt (~60 tok) |
| 2026-11-27 19:07:13 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-20_nothink` | `fa29cc0` | `q8_0 (cmoe=20_nothink)` | 10449.3 | 417.6 ± 4.8 | **27.98 ± 0.10** | 7639.5 | 9898.9 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=20, reasoning=off, full system.md |
| 2026-11-27 19:07:42 | `gemma-4-26b-a4b-it-qat-ud-q4_k_xl_cmoe-20_nothink_short` | `fa29cc0` | `q8_0 (cmoe=20_nothink)` | 1536.3 | 803.5 ± 30.0 | **28.48 ± 0.13** | 7643.7 | 10182.4 | — | Phase 2 Hybrid CPU-MoE ablation: cpu_moe=20, reasoning=off, short prompt (~60 tok) |

---

## Fase 4 — Ablação de 6 Modelos & `ReAct (25 tools)` vs `Code Mode (bubblewrap, 2 tools)` (2026-12-29)

Dados brutos: [`react_vs_codemode.jsonl`](react_vs_codemode.jsonl) (via [`tests/benchmark_react_vs_codemode.py`](../../tests/benchmark_react_vs_codemode.py)).

| Modelo | Ctx / KV | Cold TTFT (`prompt_n`) | Warm TTFT (`w1 / w2`) | Decode (`tok/s`) | VRAM usada (Livre) | GTT (MiB) | ReAct (3) | Code Mode (3) | Notas |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **`aigis-qwen35-4b`** (`UD-Q4_K_XL`, `2.8G`) | 16K / `q8_0` | 3796.5 ms (`1346t`) | 109.5 / 102.9 ms | **65.11** | **5232.8** (2943 livre) | 375.7 | `3/3` | **`3/3`** | Ultra-rápido; ideal para desktop/jogos paralelos |
| **`qwen-coder`** (`Qwen2.5-7B-Q4_K_M`, `4.4G`) | 8K / `f16` | **2726.5 ms** (`1343t`) | 213.5 / **82.6 ms** | **51.94** | 6945.2 (1231 livre) | 249.3 | `2/3`\* | **`3/3`**\* | Baseline atual (`fast`); medido às 16:32 |
| **`aigis-qwen3-8b`** (`IQ4_XS`, `4.3G`) | 8K / `f16` | 8356.8 ms (`1486t`) | 84.6 / **84.0 ms** | **50.47** | 7281.5 (895 livre) | 345.4 | `2/3` | **`3/3`** | Code Mode em `1.24–1.31 s`/step (mais rápido que 7B) |
| **`aigis-qwen35-iq4`** (`9B IQ4_XS`, `4.9G`) | 16K / `q8_0` | 7361.7 ms (`1346t`) | 143.1 / 135.8 ms | **44.96** | **6856.2** (1320 livre) | 371.6 | `3/3` | **`3/3`** | **`+13.4%` `tok/s` e `-738 MiB` VRAM vs `UD-Q4_K_XL`** |
| **`aigis-qwen35`** (`9B UD-Q4_K_XL`, `5.6G`) | 16K / `q8_0` | 5077.1 ms (`1199t`) | 145.8 / 137.9 ms | 39.65 | 7594.0 (582 livre) | 299.2 | `1/3`\* | `2/3`\* | Folga VRAM apertada; medido às 16:33 |
| **`aigis-qwen36-moe`** (`35B-A3B UD-IQ4_XS`, `17G`) | 8K / `q8_0` | 20935.1 ms (`1346t`) | 437.0 / 438.7 ms | **26.36** | **6046.1** (2130 livre) | 435.7 | `3/3` | **`3/3`** | `n-cpu-moe=36`; **`+13.1%` vs `Qwen3-30B-A3B`** |

> \* **Caveat metodológico:** `qwen-coder` e `aigis-qwen35` foram executados às `16:32–16:33` (24 tools, `12.262 chars`, `-92.03%`, pré-`83cf63a`); os 4 modelos novos rodaram às `20:10–20:13` (25 tools, `11.744 chars`, `-91.68%`, pós-`83cf63a` com `prompts/system.md` alinhado ao Code Mode). Métricas de `tok/s`/VRAM são diretamente comparáveis; para comparação estritamente controlada de acerto, re-executar `qwen-coder` no novo prompt.

---

## Fase 5 — Ablação Controlada Passo B: `Qwen3.5-9B-IQ4_XS` Base vs `--lora` SFT vs `--lora` SFT+DPO (2026-12-30)

Mesmo GGUF base (`Qwen3.5-9B-IQ4_XS`, 16K `q8_0`), mesmo prompt e mesmos adaptadores F16 (`56 MiB`, treinados na NVIDIA L4 — `164` SFT / `87` DPO anônimos).

| Variante | Cold TTFT | Warm TTFT (`w1 / w2`) | Decode (`tok/s`) | VRAM usada (Livre) | GTT (MiB) | ReAct (3) | Code Mode (3) | Latência Code Mode | `pred_n` médio CM |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: | ---: |
| **`aigis-qwen35-iq4`** *(Base)* | 4027 ms | 142.7 / 138.9 ms | **44.97** | 6835.9 (1340 livre) | 379.7 | `3/3` | **`3/3`** | `[4256, 1033, 1031] ms` | 57.0 tok |
| **`aigis-qwen35-sft`** *(+LoRA SFT)* | 4529 ms | 153.5 / 149.5 ms | **42.98** (`-4.4%`) | 6887.0 (+51 MiB) | 377.7 | `2/3` | **`3/3`** | `[3415, 1060, 781] ms` | **33.7 tok** |
| **`aigis-qwen35-dpo`** *(+LoRA SFT+DPO)* | 4478 ms | 153.9 / 149.7 ms | **42.98** (`-4.4%`) | 6883.7 (+48 MiB) | 371.7 | `2/3` | **`3/3`** | **`[3074, 1056, 779] ms`** | **29.0 tok** |
| **`aigis-qwen35-merged`** *(Merge+imatrix, `627e27c65`)* | 7443 ms | 113.7 / 108.1 ms | **46.45** (`-1.2%` vs Base `627e27c65`) | 6696.0 (1480 livre) | 394.0 | `2/3` | **`3/3`** | **`[2836, 938, 920] ms`** | **38.3 tok** |
| **`aigis-qwen35-iq4`** *(Base, `627e27c65` — controle)* | 4000 ms | **109.1 / 106.6 ms** | **47.00** (`+4.5%` vs `b12017`) | **6589.1** (1587 livre) | **264.1** | `3/3` | **`3/3`** | `[4001, 936, 977] ms` | 59.0 tok |
| **`aigis-qwen35-dpo`** *(v2 `--lora`, `627e27c65`)* | 11282 ms | 124.1 / 118.3 ms | **45.03** (`-4.2%` vs Base) | 6891.4 (1285 livre) | 298.1 | `2/3` | **`3/3`** | `[3074, 1025, 697] ms` | — |
| **`aigis-qwen35-dpo`** *(v2.1 `--lora`, 1ep/`lr=2e-6`/`beta=0.2`)* | 7354 ms | 122.1 / **115.8 ms** | **44.91** (`-4.4%` vs Base) | 6935.6 (1240 livre) | 304.1 | `2/3` | **`3/3`** | **`[2654, 978, 692] ms`** | — |

- **Achado:** `--lora` custou apenas `-4.4%` `tok/s` e `+48 MiB` VRAM, mas cortou tokens de chamada em **`-49%`** (`57.0 → 29.0 tok`) e acelerou a latência ponta-a-ponta do Code Mode em **`-24%` a `-28%`**, levando `list_and_filter_py` direto para `run_sandbox`.
- **Isolamento controlado (`llama.cpp 627e27c65`):** re-medir o `Base` (`aigis-qwen35-iq4`) na mesma build Vulkan isolou as duas fontes de ganho:
  1. **Motor (`b12017 → 627e27c65`):** trouxe **`+4.5%` `tok/s`** (`44.97 → 47.00`), **`-23.3%` warm TTFT** (`138.9 → 106.6 ms`), **`-247 MiB` VRAM** e **`-116 MiB` GTT**.
  2. **Fine-tuning `merge+imatrix` (vs Base na mesma build):** custo quase nulo de decode (**`-1.2%`**, `46.45` vs `47.00 tok/s`, vs `-4.4%` no `--lora`), mas cortou **`-35.1%` de tokens no Code Mode** (`59.0 → 38.3 tok`) e reduziu a latência média ponta-a-ponta em **`-20.6%`** (`1971 → 1564 ms`; `rapidvideocr_path`: **`-29.1%`**).

---

## Fase 6 — Ablação MoE `Qwen3.6-35B-A3B` (`n-cpu-moe` + `load-mode=none`, `627e27c65` — 2026-12-31)

| Preset | `n-cpu-moe` / `load-mode` | Warm TTFT (`w2`) | Decode (`tok/s`) | VRAM usada (Livre) | GTT (MiB) | ReAct (3) | Code Mode (3) | Latências CM (`ms`) |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `aigis-qwen36-moe` | `36` / default (`b12017`) | 438.7 ms | 25.92 | **6046.1** (2130 livre) | **435.7** | `3/3` | `3/3` | `[9306, 2034, 1994]` |
| **`aigis-qwen36-c34`** | `34` / `none` (`627e27c65`) | 414.0 ms | **29.95** (`+15.5%`) | 6494.3 (1682 livre) | 12874.5 | `3/3` | `3/3` | `[6351, 5858, 1741]` |
| **`aigis-qwen36-c32`** | `32` / `none` (`627e27c65`) | **409.0 ms** | **30.97** (`+19.5%`) | 7208.5 (968 livre) | 12158.5 | `3/3` | `3/3` | `[6122, 4617, 1700]` |

- **Achado:** com `load-mode = none`, `c32` alocando `~12.2 GiB` em GTT (32 GiB DDR4) chegou a **`30.97 tok/s`** (**`+32.9%` vs `Qwen3-30B-A3B` `23.30 tok/s`**), mantendo **`968 MiB` de VRAM livres** e `3/3` em ambos os paradigmas. Trade-off: `~12–13 GiB` de RAM/GTT comprometidos (piora em jogos pesados/desktop carregado).
