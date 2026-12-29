# Project AIGIS — Local Operation & Setup Guide

This document outlines the procedures to configure, boot, and run the **Aigis** ecosystem locally on Linux or Windows.

---

## 1. Prerequisites

- **Operating System:** Linux (Arch Linux / Ubuntu / Debian) or Windows 10/11 x64
- **Recommended Hardware:**
  - AMD Radeon GPU (e.g., RX 7600 with ROCm/DirectML/Vulkan) or NVIDIA GPU with CUDA
  - Calibrated microphone and stereo audio output
- **Software Environment:**
  - Python 3.10+ managed via Micromamba or Conda (`aigis`)
  - CPU Vision OCR: `rapidocr-onnxruntime` (0% GPU VRAM allocation) and `grim` (Wayland/Hyprland screen capture)
  - Docker & Docker Compose (for PostgreSQL with pgvector and Redis)
  - `llama-server` (llama.cpp compiled with GPU acceleration)

---

## 2. Service Startup Sequence

### Step 1: Launch Database & Event Bus (PostgreSQL + pgvector + Redis)
From the project root directory:
```bash
docker compose up -d
```
Two containers will start listening:
- `ai_assistant_postgres`: port **5433** (relational database, `pgvector` embeddings, shared timeline).
- `ai_assistant_redis`: port **6379** (low-latency Pub/Sub event bus and ephemeral cache).

### Step 2: Configure Google Workspace Integration (Optional but Recommended)
To enable Google Calendar, intelligent Gmail triage, and Google Drive:
1. Place your `credentials.json` file (downloaded from Google Cloud Console) in the root directory.
2. Run the local OAuth2 setup helper:
   ```bash
   python tools/setup_google_auth.py
   ```
3. The `token.json` file will be generated automatically with authorized scopes.

### Step 3: Start Local LLM Server
In a dedicated terminal, launch `llama-server` pointing to the Qwen2.5 model (default `LLAMA_PROFILE=fast`: `f16` KV Cache + Flash Attention `-fa on` + `--cache-reuse 256` for peak decode throughput; optionally pass `LLAMA_KV_CACHE_TYPE=q8_0` to save ~230 MiB VRAM):
```bash
./start_brain.sh
# Router Profile (RECOMMENDED — Automatic NVMe <-> VRAM hot-swap, 0 MB VRAM at idle):
# Before the first run, copy and customize your local preset file (gitignored):
# cp models_preset.ini.example models_preset.ini
# LLAMA_PROFILE=router ./start_brain.sh
# Presets defined in models_preset.ini:
#   - qwen-coder      (Qwen2.5-7B 100% GPU: ~42.7 tok/s, Warm TTFT ~144 ms)
#   - aigis-deep      (Gemma 4 26B-A4B QAT non-thinking, n-cpu-moe=24: ~26.8 tok/s, ~5.91 GiB VRAM / 2.27 GiB headroom)
#   - aigis-think     (Gemma 4 26B-A4B QAT thinking ON, n-cpu-moe=24: ideal for idle consolidation / deep reasoning)
#   - aigis-qwen3-moe (Qwen3-30B-A3B: ~23.3 tok/s, 12L GPU / 36L CPU)
# Dedicated Hybrid MoE Profile (manual):
# LLAMA_PROFILE=moe LLAMA_CPU_MOE=20 LLAMA_REASONING=off LLAMA_REASONING_BUDGET=0 ./start_brain.sh
# Or on Windows:
# .\start_brain.ps1
```
To measure live TTFT and token generation speed (`tok/s`) and record to `docs/benchmarks/`:
```bash
python tests/benchmark_llm_speed.py
# Or Phase 2 Hybrid CPU-MoE ablation sweep (with optional --reasoning off --reasoning-budget 0):
# python tests/benchmark_moe_ablation.py --model models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf --sweep 20 --warm-runs 3 --include-short --reasoning off --reasoning-budget 0
```

### Step 4: Launch Aigis Interfaces

- **To start the Standalone Always-On Core Daemon (Hyprland IPC Watcher, Project Atlas & Proactivity — 0% GPU / <100 MB RAM):**
  ```bash
  python interfaces/daemon.py
  ```
  *(Coordinates via Redis lease `daemon:core_owner` with the Discord Bot to avoid duplicate loops and keeps tracking activities even while `llama-server` is stopped).*
- **To start the Discord Bot (Channel Hub, Screenshot OCR & Fallback):**
  ```bash
  python interfaces/discord_bot.py
  ```
  *(When the standalone Core Daemon is not running separately, the Bot automatically spawns agenda, Gmail, focus-drift, and 60s cognitive reflection daemons).*
- **To run cognitive reflection manually in batch mode (optional):**
  ```bash
  python memory/worker.py
  ```
- **To start the PC Voice Assistant (Microphone + Speaker Loop):**
  ```bash
  python interfaces/voice_assistant.py
  ```
- **To start the Interactive Developer CLI:**
  ```bash
  python interfaces/cli.py
  ```

### Persistent Embedding Cache (FastEmbed)
`memory/embeddings.py` uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` with a persistent cache at `~/.cache/fastembed` (configurable via `FASTEMBED_CACHE_PATH`), preventing the model from being wiped from `/tmp/fastembed_cache` on reboot.

To pre-download the model once (or avoid HuggingFace `429 Too Many Requests` rate limits using an optional free `HF_TOKEN`):
```bash
HF_TOKEN=your_optional_hf_token python -c "from memory.embeddings import get_embedding; get_embedding('warmup')"
```

---

## 3. Environment Variables (`.env`)

The `.env` file in the root directory must include:

```ini
# PostgreSQL + pgvector
POSTGRES_USER=ai_user
POSTGRES_PASSWORD=ai_password
POSTGRES_DB=ai_assistant
POSTGRES_PORT=5433
DATABASE_URL=postgresql://ai_user:ai_password@localhost:5433/ai_assistant

# Redis Event Bus
REDIS_URL=redis://localhost:6379/0

# Local LLM (llama-server & Router Mode Presets — single source of truth in models_preset.ini via `; @role:` / `; @kv_cache:`)
LLAMA_SERVER_URL=http://localhost:8080/v1
LLAMA_MODELS_PRESET=models_preset.ini
LLAMA_MODEL_ALIAS=qwen-coder
LLAMA_ROUTER_PRESETS_ENABLED=true
AIGIS_KV_CACHE_DIR=data/kv_cache

# Idle Curiosity & Cognitive Dreaming (0% GPU guard)
IDLE_DREAMER_ENABLED=true
IDLE_MIN_INACTIVITY_MINUTES=15
IDLE_BOREDOM_COOLDOWN_SECONDS=10800
IDLE_DREAM_COOLDOWN_SECONDS=43200
IDLE_MAX_GTT_USED_MIB=1536
IDLE_DAILY_MOOD_HOUR=20

# Obsidian Knowledge Graph & `Aigis Brain` Subdirectory (persisted in data/obsidian_config.json)
OBSIDIAN_CONFIG_PATH=data/obsidian_config.json
OBSIDIAN_VAULT_PATH=/path/to/your/Obsidian-Vault

# Dedicated CPU Local VLM (Optional)
LOCAL_VLM_URL=
LOCAL_VLM_MODEL=local-vlm

# OpenAI-Compatible / Gemini Cloud Fallback (Optional)
GEMINI_API_KEY=
FALLBACK_LLM_API_KEY=
FALLBACK_LLM_URL=
FALLBACK_LLM_MODEL=gemini-2.5-flash
FALLBACK_VISION_MODEL=gemini-2.5-flash
FALLBACK_ENABLED=
FALLBACK_ALLOW_ON_LOCAL_OFFLINE=true
FALLBACK_ALLOW_BACKGROUND_WORKER=false
FALLBACK_LOCAL_MAX_CHARS=22000
FALLBACK_PRIVACY_REDACT=true

# Discord Integration
DISCORD_BOT_TOKEN=your_token_here
DISCORD_OWNER_ID=your_discord_user_id

# Local Embeddings (FastEmbed — persistent cache outside /tmp)
FASTEMBED_CACHE_PATH=~/.cache/fastembed
# HF_TOKEN=  # Optional: avoids HuggingFace 429 (Too Many Requests) on initial download

# Activity Perception & Optional User Seed
AIGIS_WINDOW_PROVIDER=auto   # auto | hyprland | sway | x11 | windows | none
AIGIS_USER_SEED_PATH=data/user_seed.json
AIGIS_HABITS_PATH=data/habits.json
AIGIS_ACTIVITY_RULES_PATH=data/activity_rules.json
PROJECTS_PATH=/path/to/your/projects
# AIGIS_URGENT_EMAIL_KEYWORDS=importante,urgente,prioridade,alerta  # Optional (overrides user_seed.json)
# AIGIS_PROACTIVE_TOPICS=\baigis\b                                 # Optional: comma-separated regex/terms
```

---

## 4. Code Standards, Linting & Tests

The repository enforces strict formatting via **Ruff** defined in `pyproject.toml` and tests via `pytest`. Before committing changes (with the `aigis` environment activated):

```bash
# Install CPU OCR dependency if needed
pip install rapidocr-onnxruntime

# Run test suites (Vision, Router, SystemAtlas, ActivityWatcher, Communication, Obsidian Graph, Seed, TTS Normalizer, Budget, Code Mode, RAG/Ontology, and Tools Facade)
python -m pytest tests/test_vision_and_router.py tests/test_temporal_and_atlas.py tests/test_messaging_and_providers.py tests/test_router_presets_and_dreamer.py tests/test_modular_router_comm_and_obsidian.py tests/test_generic_persona_habits_and_seed.py tests/test_text_normalizer.py tests/test_client_budget_and_routing.py tests/test_code_mode.py tests/test_ontology_and_rag.py tests/test_tools_facade_and_config.py -v

# Phase 1 benchmark (fd/rg/psutil/TemporalStateLedger latencies and 0-VRAM check)
python tests/benchmark_system_awareness.py

# Lint check rules and import sorting
python -m ruff check core interfaces memory perception tools

# Format code
python -m ruff format core interfaces memory perception tools
```

---

## 5. Continuous Dataset Curation & Living Persona State

Aigis continuously extracts training data and evolves its emotional state through organic usage without requiring hardcoded personal profiles in versioned code:
- **Optional User Seed, Custom Habits & Triggers (`config/user_seed.example.json` → `data/user_seed.json`, `data/habits.json`, `data/activity_rules.json`):** All private local configs live under gitignored `data/` paths. Beyond identity, vocabulary, habits, and initial facts, `user_seed.json` (or `AIGIS_URGENT_EMAIL_KEYWORDS` / `AIGIS_PROACTIVE_TOPICS` env vars) configures urgent-email matching (`core/proactive_hub.py`, `tools/google_workspace.py`) and proactive regex triggers (`interfaces/discord_bot.py`). When omitted, Aigis boots with neutral defaults, auto-discovers local Git repositories in `PROJECTS_PATH` (`discover_local_projects`), extracts Obsidian vault tags/hubs (`WorkspaceHub`), and learns organically via conversation and connectors. To optionally preload persona/habits/facts into PostgreSQL: `python -m memory.seed_loader`.
- **Modular Tools (`tools/system.py`):** Backwards-compatible facade exporting 25 tool schemas (26 entries in `AVAILABLE_TOOLS` including legacy `remember_fact` alias) split by domain into `tools/filesystem.py`, `tools/web_and_memory.py`, `tools/google_workspace.py`, and `tools/perception_tools.py`.
- **Decoupled PT-BR Voice Text Normalizer (`core/text_normalizer.py`, `config/pronunciation_ptbr.json`):** Pure-Python (`0% GPU`) numeric expansion and algorithmic acronym speller backed by a versioned JSON lexicon and optional gitignored overrides in `data/pronunciation_overrides.json` (`AIGIS_PRONUNCIATION_OVERRIDES_PATH`).
- **Dynamic Persona State (`data/persona_state.json`):** Created locally at first boot; tracks mood, affinity score, optional honorific, and learned insider vocabulary.
- **Optional Daily Note Template (`docs/templates/daily_note_example.md`):** Recommended Obsidian Daily Note starter (Aigis also adapts to any custom Markdown template via one-shot closed-set discovery in `ObsidianGraphIndex.discover_daily_schema_once`, distills free-form prose notes into `data/reflections/daily_mood_cache.json` after `IDLE_DAILY_MOOD_HOUR` cached by `mtime`, injects the O(1) TTL snapshot at prompt tail, and exposes on-demand RAG queries via `read_daily_notes_context` across the 25 tools).
- **SFT Dataset (`data/training/aigis_sft.jsonl`):** Multi-turn conversational sessions automatically captured for Supervised Fine-Tuning.
- **DPO Dataset (`data/training/aigis_dpo.jsonl`):** Preference pairs (`chosen`/`rejected`) captured whenever the user corrects or critiques an assistant turn.
- For fine-tuning execution details, refer to the [LoRA Fine-Tuning Plan](LORA_FINETUNING_PLAN_EN.md).
