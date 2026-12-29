# Aigis Assistant 🤖✨

<p align="center">
  <a href="#-sobre-o-projeto-pt-br">Português</a> •
  <a href="#-about-the-project-en">English</a>
</p>

---

## 🇧🇷 Sobre o Projeto (PT-BR)

> **Nota de Contexto e Finalidade:**
> Este é um **projeto experimental e de aprendizado contínuo**. O objetivo principal é a exploração prática e o entendimento aprofundado de **engenharia de sistemas autônomos com LLMs locais**, estruturas cognitivas, ferramentas operacionais (*tool use / function calling*), integração multimodal (voz de baixíssima latência) e técnicas de alinhamento e treinamento (como **LoRA / Fine-Tuning**).

### A Ideia por trás da Aigis
A maioria dos assistentes de inteligência artificial atuais reside na nuvem e opera como chatbots passivos e isolados do ambiente do usuário. O projeto **Aigis** foi idealizado para explorar um paradigma diferente:
- **Inteligência Local e Incorporada:** Opera 100% no hardware do desenvolvedor (Linux ou Windows 11, GPU AMD Radeon RX 7600), com total privacidade, roteamento híbrido **Local-First + Fallback Opcional** (`core/model_router.py`, com redação automática de segredos antes de sair para a nuvem) e sem *lock-in* de provedores.
- **Córtex Visual Modular & Percepção de Sistema (0% GPU):**
  - **Visão em CPU (`perception/vision_service.py`):** OCR local via `RapidOCR` (ONNX `CPUExecutionProvider`) em anexos do Discord e captura efêmera da tela (`inspect_screen` via `grim`) sem alocar VRAM da GPU.
  - **Atlas de Sistema & Vigilância Multiplataforma (`perception/system_atlas.py`, `perception/activity_watcher.py`, `perception/window_providers.py`):** Telemetria instantânea (CPU, RAM, VRAM AMD, processos, Docker, portas), buscas sub-10ms em repositórios via `fd`/`rg`, adaptadores de janela ativa para **Hyprland, Sway, X11 e Windows 10/11** e **Core Daemon Always-On** (`interfaces/daemon.py`, <100 MB RAM).
  - **Livro-Razão Temporal (`core/temporal_state.py`):** Contrato contínuo **Passado · Presente · Futuro** (`activity_sessions` + `task_ledger`) injetado de forma compacta preservando o Prefix KV Cache (`~29.2x` speedup em TTFT).
- **Continuidade Multimodal, Mensageria Híbrida & Canais Desacoplados (`core/bus.py`, `core/communication_router.py`):** Linha do tempo unificada em PostgreSQL (`shared_timeline`) combinada a **Redis Pub/Sub**, **Redis Streams duráveis** (`XADD`/`XREADGROUP`/`XACK`/`DLQ`) e **CommunicationRouter** (*Content-Based Router* que roteia `ProactiveIntent` entre Voz — com fila não-intrusiva para pausas naturais — e Discord conforme presença ativa e modalidade).
- **Grafo do Obsidian & Segundo Cérebro da Aigis (`perception/obsidian_graph.py`):** Índice em memória `0% GPU` com configuração persistida em `data/obsidian_config.json`, extração de `[[wikilinks]]`/backlinks, janelamento diário/semanal (`YYYY-MM-DD (ddd)`), snapshot O(1) em TTL RAM (`< 1.1 ms`) injetado na cauda do prompt de forma segura (`strip_passive_blocks`), exclusões configuráveis (`exclude_paths`), consulta RAG sob demanda (`read_daily_notes_context`, total 25 ferramentas em `tools/system.py` fachada sobre `filesystem.py`, `web_and_memory.py`, `google_workspace.py` e `perception_tools.py`) e diretório confinado `Aigis Brain` dentro do vault para conectar sínteses próprias às notas do usuário.
- **Hub Proativo & Gestão de Vida (Google Workspace):**
  - **Google Calendar:** Agendamento inteligente com resolução de linguagem natural (dias da semana), eventos recorrentes (`RRULE:FREQ=WEEKLY;BYDAY=...`), coloração temática dinâmica (`colorId`) e exclusão idempotente. Lembretes automáticos com pings no Discord (`#aigis-agenda`) 15 a 30 minutos antes de compromissos.
  - **Triagem Inteligente de Gmail:** Filtragem profunda de newsletters e anúncios via cabeçalhos RFC (`List-Unsubscribe`, `List-Id`) e detecção heurística de remetentes automatizados. Alertas visuais ricos no Discord (`#aigis-inbox`) com menção ativa para e-mails urgentes e deduplicação persistente em disco (`data/notified_emails.json`).
  - **Leitura Verificada de E-mails:** Ferramenta dedicada (`read_email_body`) com guardrail anti-alucinação no LLM, forçando a leitura factual e inline do conteúdo real sem invenções.
  - **Google Drive:** Busca semântica e leitura de documentos no Workspace.
- **Atuadores no Sistema Operacional & Tool Calling Verificado:** Capacidade de agir no mundo real via ferramentas nativas verificadas no disco (`create_file`, `delete_file`, `list_files`, `read_file`) e execução de comandos shell com timeout resiliente e guardrail anti-alucinação.
- **Voz Neural em Tempo Real Acelerada por GPU:** Pipeline de fala residente em VRAM (`core/voice.py`, Piper Dii / Kokoro ONNX + Trato Vocal RVC v2 40kHz em PyTorch GPU), com feedback imediato (<50ms), streaming por sentença e normalizador modular em `core/text_normalizer.py` (expansão numérica PT-BR, soletrador algorítmico de siglas com stoplist e léxico declarativo em `config/pronunciation_ptbr.json` + overrides opcionais em `data/pronunciation_overrides.json`).
- **Memória Permanente Híbrida & Autobiográfica:** Grafo de Conhecimento relacional (tripletos atômicos) combinado com busca vetorial densa (`pgvector` + FastEmbed), histórico episódico (`episodic_memories`) e perfil sociopsicológico e hábitos do usuário (`user_profiles`).
- **Persona Viva & Parceria Cognitiva:**
  - **Estado Dinâmico da Persona (`core/persona.py`):** Monitora humor, afinidade e termos compartilhados (`data/persona_state.json`, com semente opcional em `data/user_seed.json` via `config/user_seed.example.json`), operando de forma neutra caso nenhuma semente seja fornecida e aprendendo o usuário organicamente via diálogo e conectores.
  - **Modo Co-piloto de Ideias:** Injeção de contexto cognitivo dinâmico com match lexical + vetorial (`recuperar_contexto_memoria`) preservando o Prefix KV Cache do `llama-server`.
  - **Iniciativa Autônoma Proativa:** Ações espontâneas orientadas por memória e configuração, como vigilância de sono cruzando eventos reais do Google Calendar e acompanhamento de hábitos customizados em `data/habits.json` com cooldown anti-spam no Redis, além de descoberta dinâmica de repositórios Git em `PROJECTS_PATH` e tópicos/hubs do vault via `ObsidianGraphIndex`.
  - **Curadoria Contínua de Datasets & Sonho Cognitivo (`memory/worker.py`, `memory/idle_dreamer.py`):** Mineração autônoma de conversas para SFT/DPO (`data/training/`) somada ao motor de **Tédio, Curiosidade e Auto-Avaliação em Ociosidade** (com guarda 0% GPU), que explora notas inéditas do Obsidian, correlaciona feedbacks com ações e formula perguntas proativas gentis para validação com o usuário (`data/reflections/dream_journal.jsonl`).

### Documentação Detalhada
- 📐 [Arquitetura do Sistema](docs/ARCHITECTURE.md)
- 📊 [Registro Empírico de Benchmarks (TTFT, tok/s, VRAM, MoE Híbrido, Visão & Sistema)](docs/benchmarks/BENCHMARK_LOG.md)
- 🎓 [Proposta de Pesquisa / TCC (UTFPR)](docs/TCC_RESEARCH_PROPOSAL.md)
- 🚀 [Guia de Operação e Setup Local (Perfis `fast` 7B & `moe` Híbrido 26B–30B)](docs/OPERATION_GUIDE.md)
- 📚 [Guia de Estudo, Papers & Ablação (Quantização, MoE, Self-Rewriting)](docs/LEARNING_RESOURCES.md)
- 🧠 [Plano de Fine-Tuning LoRA](docs/LORA_FINETUNING_PLAN.md)
- 🔌 [Análise de Acoplamento e Extensibilidade](docs/EXTENSIBILITY_AND_COUPLING.md)

---

## 🇺🇸 About the Project (EN)

> **Context & Educational Purpose:**
> This is an **experimental, research, and learning project**. The core objective is hands-on exploration and deep understanding of **local autonomous AI systems**, agentic cognitive architectures, tool use / function calling, low-latency multimodal voice pipelines, and neural model alignment/training techniques (such as **LoRA fine-tuning**).

### The Vision behind Aigis
Most modern AI assistants live in the cloud as passive, isolated text chatbots. The **Aigis** project explores a fundamentally different approach:
- **Local & Embodied Intelligence:** Runs locally on consumer hardware (Linux / Windows 11, AMD Radeon RX 7600 GPU), backed by a **Local-First Hybrid Router** (`core/model_router.py`) with optional cloud fallback and automatic secret redaction (`sanitize_messages_for_cloud`), avoiding vendor lock-in while preserving privacy.
- **Modular Vision Cortex & System Perception (0% GPU):**
  - **CPU Vision (`perception/vision_service.py`):** Local OCR via `RapidOCR` (ONNX `CPUExecutionProvider`) on Discord image attachments and ephemeral desktop screen inspection (`inspect_screen` via `grim`) with zero GPU VRAM allocation.
  - **System Atlas & Cross-Platform Activity Watcher (`perception/system_atlas.py`, `perception/activity_watcher.py`, `perception/window_providers.py`):** Instant machine telemetry (CPU, RAM, AMD VRAM, processes, Docker, ports), sub-10ms codebase/directory queries via `fd`/`rg`, pluggable focus adapters for **Hyprland, Sway, X11, and Windows 10/11**, and a lightweight **Always-On Core Daemon** (`interfaces/daemon.py`, <100 MB RAM).
  - **Temporal State Ledger (`core/temporal_state.py`):** Continuous **Past · Present · Future** context contract (`activity_sessions` + `task_ledger`) injected compactly at the prompt tail while preserving `llama-server` static Prefix KV Cache (`~29.2x` TTFT speedup).
- **Unified Multimodal Timeline, Hybrid Messaging & Decoupled Channels (`core/bus.py`, `core/communication_router.py`):** PostgreSQL-backed session manager (`shared_timeline`) paired with **Redis Pub/Sub**, **durable Redis Streams** (`XADD`/`XREADGROUP`/`XACK`/`DLQ`), and **CommunicationRouter** (a Content-Based Router that dispatches agnostic `ProactiveIntent` objects to Voice — via a non-barge-in pause queue — or Discord based on active presence and content modality).
- **Obsidian Knowledge Graph & Aigis Brain (`perception/obsidian_graph.py`):** Zero-GPU in-memory vault graph configured via `data/obsidian_config.json`, parsing `[[wikilinks]]`/backlinks, daily/weekly windows (`YYYY-MM-DD (ddd)`), O(1) RAM-TTL mood snapshot (`< 1.1 ms`) safely appended at prompt tail (`strip_passive_blocks`), configurable `exclude_paths`, on-demand Daily Notes RAG tool (`read_daily_notes_context`, 25 tools exposed via `tools/system.py` facade over `filesystem.py`, `web_and_memory.py`, `google_workspace.py`, and `perception_tools.py`), and a path-traversal-guarded `Aigis Brain` subdirectory for Aigis to organize structured notes linked back to the user's vault.
- **Proactive Life Hub & Google Workspace Hub:**
  - **Google Calendar:** Natural language date parsing (weekdays), recurrent event scheduling (`RRULE:FREQ=WEEKLY;BYDAY=...`), thematic category color coding (`colorId`), and conflict-safe deletion. Proactive alerts with owner mentions in `#aigis-agenda` 15 to 30 minutes before events.
  - **Intelligent Gmail Triage:** Strict RFC header filtering (`List-Unsubscribe`, `List-Id`) and heuristic automated sender blocks. Rich visual Discord embeds (`#aigis-inbox`) with active pings for high-priority emails and persistent disk deduplication (`data/notified_emails.json`).
  - **Verified Email Reading:** Dedicated tool (`read_email_body`) backed by strict inline tool-calling guardrails, eliminating hallucinations and ensuring verbatim email extraction.
  - **Google Drive:** Semantic search and document reading within user workspace notes.
- **Real OS Actuation & Verified Tool Calling:** Operating system actuation via verified filesystem tools (`create_file`, `delete_file`, `list_files`, `read_file`), strict timeout enforcement on persistent shell execution, and anti-hallucination guardrails.
- **Hardware-Accelerated Neural Voice:** In-VRAM neural speech pipeline (`core/voice.py`, Piper Dii / Kokoro ONNX + In-VRAM RVC v2 40kHz PyTorch GPU vocal tract) with sub-50ms acoustic feedback, sentence streaming, and modular zero-GPU text normalizer in `core/text_normalizer.py` (PT-BR number expansion, algorithmic uppercase acronym speller with stoplist, and external declarative lexicon in `config/pronunciation_ptbr.json` + optional gitignored `data/pronunciation_overrides.json`).
- **Hybrid & Autobiographical Long-Term Memory:** Relational atomic Knowledge Graph (triplets) combined with dense vector semantic retrieval (`pgvector` + FastEmbed), episodic interaction logs (`episodic_memories`), and sociological/psychological user profiling (`user_profiles`).
- **Living Persona & Cognitive Co-Pilot:**
  - **Dynamic Living Persona (`core/persona.py`):** Tracks mood, affinity score, shared idioms, and behavioral adaptations (`data/persona_state.json`, optionally hydrated from a gitignored `data/user_seed.json` via `config/user_seed.example.json`), booting neutrally with zero seed and discovering user identity/projects organically.
  - **Co-Pilot Brainstorming Mode:** Dynamic lexical + vector memory retrieval (`recuperar_contexto_memoria`) injected at prompt tail while preserving `llama-server` static Prefix KV Cache.
  - **Autonomous Initiative Engine:** Memory-driven proactive outreach (late-night sleep guard checking real morning Google Calendar events, plus custom tracked habits in `data/habits.json`) protected by Redis cooldown locks, paired with automatic Git repo discovery (`PROJECTS_PATH`) and Obsidian tag/hub graph scanning.
  - **Continuous Dataset Curation & Idle Cognitive Dreaming (`memory/worker.py`, `memory/idle_dreamer.py`):** Autonomous SFT/DPO mining (`data/training/`) paired with a **0%-GPU-guarded Curiosity & Idle Self-Evaluation Engine** that explores unseen Obsidian notes, correlates feedback with actions, and emits gentle proactive curiosity questions via Redis Streams (`data/reflections/dream_journal.jsonl`).

### Detailed Documentation
- 📐 [System Architecture](docs/ARCHITECTURE_EN.md)
- 📊 [Empirical Benchmark Ledger (TTFT, tok/s, VRAM, Hybrid MoE, Vision & System)](docs/benchmarks/BENCHMARK_LOG_EN.md)
- 🎓 [Capstone & Research Proposal (UTFPR)](docs/TCC_RESEARCH_PROPOSAL_EN.md)
- 🚀 [Local Operation & Setup Guide (`fast` 7B & Hybrid `moe` 26B–30B Profiles)](docs/OPERATION_GUIDE_EN.md)
- 📚 [Study Guide, Papers & Ablations (Quantization, MoE, Self-Rewriting)](docs/LEARNING_RESOURCES_EN.md)
- 🧠 [LoRA Fine-Tuning Plan](docs/LORA_FINETUNING_PLAN_EN.md)
- 🔌 [Coupling & Extensibility Analysis](docs/EXTENSIBILITY_AND_COUPLING_EN.md)

---

## 🛠️ Tech Stack & Key Technologies

- **Brain / Cognition:** [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`, Vulkan + Flash Attention) with Native Router Mode (`models_preset.ini` single source of truth via `; @role:` / `; @kv_cache:`, `--models-max 1`, `--sleep-idle-seconds 300`, automatic NVMe↔VRAM hot-swap + dynamic Prefix KV Cache `--slot-save-path` restore in `data/kv_cache/`): `qwen-coder` (**Qwen2.5-7B-Q4_K_M**, 100% GPU, `42.74 tok/s`), `aigis-deep` (**Gemma 4 26B-A4B QAT** non-thinking, `n-cpu-moe=24`, `~26.8 tok/s` with `2.27 GiB` VRAM headroom, verified tool calling), `aigis-think` (Gemma 4 thinking ON), and `aigis-qwen3-moe` (**Qwen3-30B-A3B**, `23.30 tok/s`).
- **Voice Pipeline:** Whisper (STT with VAD filtering), Piper Dii (PT-BR) & Kokoro ONNX (EN), In-VRAM RVC v2 40kHz Vocal Tract (PyTorch GPU / ROCm / Vulkan), Realtime Anglicism Normalizer.
- **Database, State & Event Bus:** PostgreSQL 16 + pgvector (port 5433) and Redis 7 (port 6379) via Docker.
- **Cognitive Engine & Training:** Autobiographical Memory (`user_profiles`, `episodic_memories`), Dynamic Living Persona (`data/persona_state.json`), Continuous SFT/DPO Dataset Curation (`data/training/`).
- **Workspace & Life Hub:** Google Calendar API v3, Gmail API v1, Google Drive API v3 (OAuth 2.0 with local token rotation), Obsidian Local Vault integration.
- **Tool Automation:** Python 3.10+, Verified File Operators, Persistent PowerShell Daemon (with threaded timeout deadline), Bash Subprocess Runner, Discord.py.
- **Code Quality:** Ruff (Linter & Formatter).
