# AGENTS.md — Project Aigis Engineering Directives

Guidelines for any AI agent or contributor modifying `/home/nora/Projects/Aigis-Assistant`.

## 1. Modularity & File Size Limits
- **Keep files focused and small:** target **<= 400 lines** per module (hard review threshold: ~500 lines). Split by responsibility (e.g., prompt composition, tool parsing, storage queries, RAG ranking, tool implementations) instead of growing monoliths.
- **Single Responsibility:** never mix LLM streaming loops, regex parsing, DB schema DDL, and external API I/O in the same module.
- **Preserve public seams:** when decomposing a module, re-export symbols in the original facade or update all callers cleanly and verify with `pytest`.

## 2. Zero Fragile Keyword Lists & Zero Personal Hardcodes
- **Do NOT add hand-rolled `any(k in text for k in (...))` lists** for personal domain words, projects, courses, names, habits, or routing guesses.
- Prefer, in order:
  1. **Configurable external data** (`config/*.example.json` tracked in Git + `data/*.json` gitignored).
  2. **Hybrid retrieval / semantic routing** (`tsvector` + `pgvector` HNSW RRF, or embedding centroids via CPU `FastEmbed`, `0%` GPU).
  3. **On-demand Code Mode tools** (`search_tools` + `run_sandbox` via `bubblewrap`).
- **Privacy / Portability:** never commit machine-specific paths (`/home/...`, `C:\Users\...`), personal names/IDs, `.env`, `models_preset.ini`, `data/persona_state.json`, `data/user_seed.json`, `data/habits.json`, or `data/training/*.jsonl`.

## 3. Hardware-Aware Engineering (RX 7600 8 GB VRAM / Ryzen 7 5700X3D / 32 GB DDR4)
- **Preserve the static Prefix KV Cache:** never inject volatile timestamps, changing tool lists, or per-turn secrets into `messages[0]` (`system`). Default to `AIGIS_CODE_MODE=true` (2 fixed schemas, ~244 tokens) to avoid KV thrashing.
- **Keep perception, OCR, RAG, and sandboxing at `0%` GPU VRAM.** Measure VRAM (`mem_info_vram_used`), GTT spillover (`mem_info_gtt_used`), RAM, and token counts before adding models or prompt text.
- **No unnecessary extra services:** use PostgreSQL 16 + `pgvector` HNSW + `tsvector` and Redis 7 (already running at ~40 MiB and ~11 MiB RAM) before proposing standalone vector DBs or brokers.

## 4. Code-First Truth, Verification & Docs Sync
- Read actual source code before trusting comments or older docs.
- Never leave stray background test processes (e.g., temporary `llama-server` on alt ports).
- Before finishing any change, run:
  - `/home/nora/micromamba/envs/aigis/bin/ruff check` on all touched files (no regressions).
  - `/home/nora/micromamba/envs/aigis/bin/pytest` on affected/core suites.
- Document every completed architectural change or empirical measurement in the repo docs (PT-BR + EN when applicable) and in the Obsidian logbook (`Local Assistant/`).
