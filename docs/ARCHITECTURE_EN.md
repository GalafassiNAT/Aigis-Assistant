# Project AIGIS — System Architecture & Engineering

**Aigis** is an autonomous, multimodal Personal Artificial Intelligence system designed to operate locally on Natanael's hardware (Windows 11, AMD Radeon RX 7600), featuring state awareness, persistent long-term memory, and direct operating system actuation capabilities.

---

## 1. Architectural Overview

The system is structured around **6 fundamental pillars**:

```mermaid
flowchart TD
    subgraph Interfaces ["1. Input & Output Interfaces"]
        MIC[Local Microphone / STT] --> VA[Voice Assistant]
        DISC[Discord Gateway / Bot] --> DB[Discord Bot]
        CLI[Developer CLI Terminal]
    end

    subgraph Bus ["2. Hybrid Event Bus (Ephemeral Pub/Sub + Durable Redis Streams)"]
        REDIS[(Redis 7: Pub/Sub + Streams XACK/DLQ)]
        VA <--> REDIS
        DB <--> REDIS
        PH[Proactive Life Hub] -->|stream:proactive_alerts| REDIS
    end

    subgraph Timeline ["3. Unified Shared Timeline"]
        VA <--> ST[Shared Timeline / Postgres]
        DB <--> ST
        ST --> Ctx[Context Manager / Dynamic Prompt]
    end

    subgraph Cognition ["4. Brain, Hybrid Routing & Reasoning Engine"]
        Ctx --> RTR[ModelRouter: Local-First + Fallback]
        RTR --> LLM[llama-server: Qwen2.5-7B-Instruct KV f16 + FA]
        RTR -. Fallback + Privacy Redaction .-> Cloud[Optional Cloud Fallback]
        Persona[(Persona State: data/persona_state.json)] <--> Ctx
        LLM --> Tools[Tool Execution Engine]
        Tools --> PS[PowerShell / Bash Runners]
        Tools --> FS[Filesystem, Screen & Web Tools]
        Tools --> GSuite[Google Workspace: Calendar, Gmail, Drive]
    end

    subgraph Vision ["5. Modular Vision & System Perception (0% GPU)"]
        DISC -->|Image Attachment| VS[VisionService: RapidOCR CPU]
        Tools -->|inspect_screen / analyze_image| VS
        VS -->|Ephemeral Grim + Hyprctl| Screen[Linux Desktop / Hyprland]
        AW[ActivityWatcher: Multi-OS WindowFocusProvider] --> REDIS
        AW --> PG_ACT[(Postgres: activity_sessions & task_ledger)]
        SA[SystemAtlas: fd / rg / psutil / Docker] --> Tools
        LEDGER[TemporalStateLedger: Past / Present / Future] -. "~120 tokens" .-> Ctx
        VS -. Optional CPU/Cloud VLM .-> Cloud
    end

    subgraph Memory ["6. Permanent Memory & Reflection"]
        LLM -. Background Daemon (60s) .-> MW[Cognitive Reflection Worker]
        MW --> KG[(Knowledge Graph: Triplets)]
        MW --> VEC[(pgvector: FastEmbed Embeddings)]
        MW --> EP[(Autobiographical Memory: user_profiles & episodic_memories)]
        MW --> DC[Dataset Curator: SFT / DPO]
        DC --> DTR[(data/training: SFT & DPO jsonl)]
        MW -. Evolves .-> Persona
        KG -. < 5ms Retrieval .-> Ctx
        VEC -. Semantic Similarity .-> Ctx
        EP -. Profiles & Episodes .-> Ctx
    end

    subgraph Voice ["7. Ultra-low Latency Voice Synthesis"]
        LLM --> TTS[Piper Dii PT-BR / Kokoro EN]
        TTS --> RVC[RVC v2 In-VRAM GPU / AMD RX 7600]
        RVC --> AudioOut[Audio Playback / Speakers]
    end
```

---

## 2. Core Modules

### 2.1. Local Brain & Hybrid Router (`core/client.py` & `core/model_router.py`)
- **Backend:** `llama-server` (port `8080`) serving **Qwen2.5-7B-Instruct** quantized in `Q4_K_M` with an **8192-token** context window, Flash Attention enabled (`-fa on`), `f16` KV Cache (`-ctk f16 -ctv f16`, empirically selected on RADV Vulkan over optional `q8_0` — which saves ~230 MiB VRAM at ~1 tok/s cost — and over `-fa off`), and `--cache-reuse 256` (~42.7 tok/s on full prompt and ~44.5 tok/s short-context, with 29.2x warm TTFT speedup). See [`docs/benchmarks/BENCHMARK_LOG_EN.md`](benchmarks/BENCHMARK_LOG_EN.md).
- **Local-First Hybrid Router (`ModelRouter`):** Probes local server health with a 5s TTL cache (zero steady-state overhead). Automatically escalates to an OpenAI-compatible cloud fallback only when the local server is offline/unreachable, context size exceeds `FALLBACK_LOCAL_MAX_CHARS`, or the user explicitly requests cloud routing, applying secret redaction (`sanitize_messages_for_cloud`) and displaying a transparent badge.
- **Reasoning Mode:** ReAct (Reasoning + Acting) via native OpenAPI Tool Schemas, non-blocking sync/async tool execution, and regex syntax extraction fallbacks.
- **Context-Aware Tool Router (`should_enable_tools` & `strip_passive_blocks`):** Strips visual/passive perception blocks (`[Percepção Visual ...]`) and attachment metadata lines prior to intent classification, preventing keywords like *"email"* inside screenshots from triggering spurious tool calls while keeping fast ~1s streaming intact.
- **Strictly Scoped Anti-Hallucination Interceptor:** Blocks text responses simulating actions without corresponding tool executions, strictly scoped to the exact domain requested by the user to avoid false-positive locks during conceptual discussions.
- **Channel Differentiation (Discord vs PC Voice):** Adapts response density dynamically by interface — comprehensive, analytical, structured plans in Discord (text) and ultra-concise 1-sentence cues for PC voice loops.
- **Dynamic Cognitive Injection Preserving KV Cache:** The system prompt (`prompts/system.md`) remains 100% static to maximize prefix KV cache reuse in `llama-server`. Dynamic cognitive context (living persona mood, user profile traits, recent episodic memory summaries, and semantic memories) is appended strictly to the tail of the final user message (`obter_contexto_cognitivo_completo()`).
- **Cognitive Co-Pilot & Brainstorming Partner:** Explicit directives in the system prompt establishing Aigis as an active intellectual co-pilot — constructively challenging assumptions, proposing architectural alternatives, and collaborating as a thought partner.
- **Immediate Tool Audio Hook (`on_tool_start`):** Vocally cues the user before starting long-running actions (e.g., *"Creating file..."*, *"Reading email..."*), reducing perceived latency to <50ms.

### 2.2. Interfaces (`interfaces/`)
- **PC Voice Assistant (`interfaces/voice_assistant.py`):**
  - **STT (Speech-to-Text):** Faster-Whisper `small` running on CPU/INT8 with calibrated energy VAD and automatic silence cutoffs.
  - **Audio Pipeline:** Hybrid two-stage synthesis: Piper Dii (PT-BR) / Kokoro ONNX (EN) + In-VRAM RVC v2 40kHz PyTorch GPU vocal tract on the AMD Radeon RX 7600 GPU.
  - **Technical Phonetic Normalization:** Over 80 anglicisms phonetically transcribed for natural Portuguese prosody without robotic glitches.
- **Discord Bot (`interfaces/discord_bot.py`):**
  - Continuous server presence with dedicated functional channels: `#aigis-agenda`, `#aigis-inbox`, `#aigis-feed`, `#aigis-status`.
  - Real-time Redis synchronization, automatic CPU OCR on image attachments, and code/file attachment handling.
- **Standalone Core Daemon (`interfaces/daemon.py`):**
  - Always-on lightweight orchestrator (<100 MB RAM, 0% GPU) running independently of `discord_bot.py` and `llama-server`. Hosts `ActivityWatcher`, periodic `SystemAtlas`/`WorkspaceHub` refreshes, `ProactiveLifeHub`, and `CognitiveWorker` coordinated via Redis lease `daemon:core_owner`.

### 2.3. Unified Session, Timeline & Temporal State Ledger (`core/timeline.py` & `core/temporal_state.py`)
- **Storage:** `shared_timeline`, `activity_sessions`, and `task_ledger` tables in PostgreSQL (port `5433`).
- **Functionality:** Ensures cross-interface memory coherence (`shared_timeline`) and feeds `TemporalStateLedger` — compiling **Past** (aggregated daily activity + completed tasks), **Present** (active window/project via Redis/Hyprland, mobile context, in-progress tasks, RAM/VRAM), and **Future** (`task_ledger` backlog + `daily_briefing`) with a 15s TTL cache (`~0.001ms` hit).
- **Tool Trace Persistence:** Retains full `tool_calls` and execution results within message metadata, enabling context continuity across multiple conversational turns.

### 2.4. Proactive Life Hub & Hybrid Messaging Bus (`core/proactive_hub.py` & `core/bus.py`)
- **Hybrid Messaging on Redis 7 (0 Extra MB):**
  - **Ephemeral Pub/Sub (*at-most-once*):** live presence and real-time UI/voice cues (`aigis:state`, `aigis:voice`, `aigis:discord`).
  - **Durable Redis Streams (*at-least-once* with Consumer Groups, `XACK`, `XAUTOCLAIM`, and Dead-Letter Queue `stream:dead_letter`):** guarantees offline-resilient delivery across `stream:proactive_alerts` (consumed by Discord Bot), `stream:jobs` (async background queue), and `stream:mobile_events` (Tailscale/mobile).
- **Agenda Reminders:** Continuous 60-second polling notifying `#aigis-agenda` 15 to 30 minutes ahead of scheduled events with owner pings.
- **Intelligent Gmail Triage:**
  - Automated newsletter and marketing blast pruning via RFC headers (`List-Unsubscribe`, `List-Id`) and heuristic sender analysis.
  - Prioritized visual alerts in `#aigis-inbox` with owner mentions for urgent emails.
  - **Persistent Disk Deduplication (`data/notified_emails.json`):** Bulletproof persistence preventing re-notifications across bot reboots.

### 2.5. Tool Engine (`tools/system.py`)
- **Google Calendar (`create_calendar_event`, `delete_calendar_event`):** Semantic weekday resolution, recurring events (`RRULE:FREQ=WEEKLY;BYDAY=...`), thematic category color coding (`colorId`), and duplicate-safe mass deletion.
- **Verified Email Reading (`read_email_body`):** True plaintext MIME extraction from Gmail via ID or flexible topic/urgency queries, protected by anti-hallucination guardrails.
- **Google Drive (`search_google_drive`, `read_google_drive_file`):** Search and read documents and spreadsheets directly within the user workspace.
- **Filesystem Tools (`create_file`, `delete_file`):** Atomic verified file operations with physical disk confirmation (`verified: true`).
- **On-Demand Vision & Screen Inspection (`analyze_image`, `inspect_screen`):** Local CPU OCR image analysis and ephemeral Hyprland desktop capture via `grim` + `hyprctl activewindow -j` with immediate temporary file deletion in `/tmp`.
- **System Introspection & Temporal Ledger (`inspect_machine_state`, `inspect_directory_tree`, `search_codebase`, `manage_task_ledger`, `get_activity_report`):** Real-time CPU/RAM/VRAM/Docker/port telemetry, ultra-fast directory listing via `fd`, codebase search via `rg`, `task_ledger` management, and consolidated category/project time reporting.
- **Persistent Shell Runners:** Interactive PowerShell daemon (Windows) and isolated Bash runner (Linux) with strict timeout deadlines.

### 2.6. Permanent & Autobiographical Memory (`memory/`)
- **Knowledge Graph:** Relational triplets (`subject -> predicate -> object`) in PostgreSQL for atomic, invariant facts about the world and the user.
- **Vector Search:** `pgvector` index with dense embeddings computed locally via FastEmbed ONNX for contextual semantic recall.
- **User Profiling (`user_profiles`):** Relational table keyed on `trait_key` capturing Natanael's ongoing sociopsychological profile (communication styles, late-night working habits, academic schedule, technical preferences, active projects) with confidence scoring (`confidence: 0.0 - 1.0`).
- **Episodic Memory (`episodic_memories`):** Structured log of past memorable sessions, architectural milestones, and personal moments, indexed by timestamp and subjective importance (`importance: 1 - 5`).

### 2.7. Living Persona State (`core/persona.py`)
- **State File:** `data/persona_state.json`.
- **Organic Evolution:** Models Aigis's real-time emotional and relational disposition:
  - `mood` (e.g., focused, cheerful, complicit, reflective, caring).
  - `energy` (0.0 to 1.0).
  - `affinity_level` (0.0 to 1.0, tracking intellectual bond and rapport).
  - `shared_vocabulary` (insider shorthand, codebase nicknames, and shared idioms formed over time).
  - `behavioral_adaptations` (learned behavioral patterns, e.g., staying extra concise during late-night debugging).

### 2.8. Cognitive Reflection Worker & Dataset Curator (`memory/worker.py` & `memory/dataset_curator.py`)
- **Continuous Reflection Loop:** Runs as a background daemon every 60 seconds within the Discord Bot process (`_cognitive_daemon`).
- **Unified Single-Pass LLM Extraction:** Evaluates unreflected `shared_timeline` batches in a single Qwen2.5 prompt, extracting concurrently:
  1. Atomic facts for the Knowledge Graph.
  2. Incremental user profile traits (`user_profiles`).
  3. Key interaction episodes (`episodic_memories`).
  4. Persona mood adjustments and shared vocabulary (`data/persona_state.json`).
  5. Detection of user corrections or negative feedback on previous assistant actions.
- **Continuous Dataset Curation for LoRA Alignment:**
  - **SFT (`data/training/aigis_sft.jsonl`):** High-quality multi-turn dialogues preserved in ChatML format.
  - **DPO (`data/training/aigis_dpo.jsonl`):** Preference pairs (`prompt`, `chosen`, `rejected`) automatically extracted whenever the user reprimands or corrects an assistant response.

### 2.9. Reality-Aware Autonomous Initiative Engine (`core/proactive_hub.py`)
- **Reality-Anchored Proactivity:** Integrates `state:current_activity` and `activity_sessions` into proactive nudges:
  - **Late-Night Sleep & Health Guardian (23:30–04:00):** Cites the active app/project when live focus is detected and suppresses unnecessary alerts when idle.
  - **Post-Habit Recognition (~09:00 Mandarin / ~22:00 LeetCode):** Checks logged daily `activity_sessions` first, reinforcing consistency whenever `>= 15 min` were already logged.
  - **Focus Drift Detection (`check_focus_drift`):** Issues a gentle single-fire reminder when `>= 15 min` are spent in `lazer` during an active Google Calendar block, guarded by a Redis cooldown key (`initiative:focus_drift_*`).
- **Anti-Spam Locks via Redis:** Distributed TTL keys (`initiative:sleep_check_*`, `initiative:mandarim_check_*`, etc.) ensure non-intrusive, single-fire execution.

### 2.10. Vision Cortex & System Perception (`perception/`)
- **Modular Vision Cortex (`perception/vision_service.py`):** CPU/RAM OCR (`RapidOCR`, 0% VRAM), line-sorted `[Percepção Visual do Anexo]` blocks, and optional escalation to `LOCAL_VLM_URL` or cloud vision fallback.
- **System Atlas (`perception/system_atlas.py`):** Sub-10ms directory & symbol inspection (`fd`, `rg`), Git/stack project inventory, `/proc` & AMD sysfs VRAM telemetry, Docker, TCP ports, and Hyprland window snapshots.
- **Cross-Platform Activity Watcher (`perception/activity_watcher.py` & `perception/window_providers.py`):** Decoupled via the Adapter pattern (`WindowFocusProvider`), auto-selecting **Hyprland** (`.socket2.sock`), **Sway** (`swaymsg`), **X11** (`xprop`), **Windows 10/11** (`ctypes` `GetForegroundWindow`), or **Fallback** (`none`/mobile-only), with a 15s anti-flicker threshold and optional `config/activity_rules.json` rules. Metrics recorded in [`docs/benchmarks/system_awareness_metrics.jsonl`](benchmarks/system_awareness_metrics.jsonl).

---

## 3. Infrastructure & Services

| Service | Technology | Address / Port | Role |
| :--- | :--- | :--- | :--- |
| **LLM Server** | llama.cpp / llama-server | `http://localhost:8080/v1` | Neural model inference (Qwen2.5-7B, KV f16 + FA) |
| **Vision Cortex (OCR)** | RapidOCR / ONNX CPU | CPU / RAM (0% VRAM) | Discord screenshot OCR and ephemeral capture (`grim`) |
| **Cloud Fallback** | OpenAI-compatible API (optional) | Configurable via `.env` | Seamless backup when local LLM/VLM is offline or limited |
| **Database** | PostgreSQL 16 + pgvector | `localhost:5433` (Docker: `ai_assistant_postgres`) | Knowledge graph, vectors, and shared timeline |
| **Event Bus & State** | Redis 7 | `localhost:6379` (Docker: `ai_assistant_redis`) | Real-time Pub/Sub and state management |
| **Google Workspace** | Google APIs OAuth2 | Local `token.json` | Calendar, Gmail, and Drive integrations |
| **Voice (Piper / Kokoro)** | ONNX Runtime | Local / RAM | High-speed base phonetic TTS |
| **Voice (RVC v2)** | PyTorch DirectML / ROCm | AMD Radeon RX 7600 GPU | Official Aigis vocal timbre (40kHz) |
