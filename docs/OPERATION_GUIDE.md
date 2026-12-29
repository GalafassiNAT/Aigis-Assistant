# Project AIGIS — Guia de Operação & Setup Local

Este documento descreve como configurar, iniciar e operar o ecossistema completo da **Aigis** localmente no Linux ou Windows.

---

## 1. Pré-Requisitos

- **Sistema Operacional:** Linux (Arch Linux / Ubuntu / Debian) ou Windows 10/11 x64
- **Hardware Recomendado:**
  - GPU AMD Radeon (ex: RX 7600 com ROCm/DirectML/Vulkan) ou NVIDIA com CUDA
  - Microfone calibrado e saída de áudio estéreo
- **Ambiente de Software:**
  - Python 3.10+ gerenciado via Micromamba ou Conda (`aigis`)
  - OCR Visual em CPU: `rapidocr-onnxruntime` (mantém 0% de alocação na VRAM da GPU) e `grim` (captura Wayland/Hyprland)
  - Docker & Docker Compose (para PostgreSQL com pgvector e Redis)
  - `llama-server` (llama.cpp compilado com suporte a GPU)

---

## 2. Inicialização dos Serviços

### Passo 1: Subir o Banco de Dados e o Barramento (PostgreSQL + pgvector + Redis)
No diretório raiz do projeto:
```bash
docker compose up -d
```
Dois containers serão iniciados:
- `ai_assistant_postgres`: porta **5433** (banco relacional, vetores `pgvector` e timeline).
- `ai_assistant_redis`: porta **6379** (barramento Pub/Sub de baixa latência e estado efêmero).

### Passo 2: Configurar Integração Google Workspace (Opcional, mas Recomendado)
Para habilitar o Google Calendar, Gmail inteligente e Google Drive:
1. Coloque o arquivo `credentials.json` (obtido no Google Cloud Console) na raiz do projeto.
2. Execute o assistente de autenticação OAuth2 local:
   ```bash
   python tools/setup_google_auth.py
   ```
3. O arquivo `token.json` será gerado automaticamente com os escopos autorizados.

### Passo 3: Iniciar o Servidor LLM Local
Em um terminal dedicado, inicie o `llama-server` apontando para o modelo Qwen2.5 (padrão `LLAMA_PROFILE=fast`: KV Cache `f16` + Flash Attention `-fa on` + `--cache-reuse 256` para máxima vazão; opcionalmente use `LLAMA_KV_CACHE_TYPE=q8_0` para economizar ~230 MiB de VRAM):
```bash
./start_brain.sh
# Perfil Router (RECOMENDADO — Hot-Swap NVMe <-> VRAM automatico, 0 MB VRAM no idle):
# Antes da primeira execucao, copie e ajuste seu arquivo de presets local (ignorado pelo git):
# cp models_preset.ini.example models_preset.ini
# LLAMA_PROFILE=router ./start_brain.sh
# Presets definidos em models_preset.ini:
#   - qwen-coder      (Qwen2.5-7B 100% GPU: ~42.7 tok/s, Warm TTFT ~144 ms)
#   - aigis-deep      (Gemma 4 26B-A4B QAT sem thinking, n-cpu-moe=24: ~26.8 tok/s, ~5.91 GiB VRAM / 2.27 GiB livres)
#   - aigis-think     (Gemma 4 26B-A4B QAT com thinking ON, n-cpu-moe=24: ideal para consolidacao/arquitetura profunda)
#   - aigis-qwen3-moe (Qwen3-30B-A3B: ~23.3 tok/s, 12L GPU / 36L CPU)
# Perfil MoE dedicado (manual):
# LLAMA_PROFILE=moe LLAMA_CPU_MOE=20 LLAMA_REASONING=off LLAMA_REASONING_BUDGET=0 ./start_brain.sh
# Ou no Windows:
# .\start_brain.ps1
```
Para aferir TTFT e vazão real (`tok/s`) do servidor ativo (gravando no registro acadêmico em `docs/benchmarks/`):
```bash
python tests/benchmark_llm_speed.py
# Ou ablação Fase 2 (MoE Híbrido CPU+GPU, com opção --reasoning off --reasoning-budget 0):
# python tests/benchmark_moe_ablation.py --model models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf --sweep 20 --warm-runs 3 --include-short --reasoning off --reasoning-budget 0
```

### Passo 4: Iniciar as Interfaces da Aigis

- **Para iniciar o Core Daemon Always-On (Vigilância Hyprland IPC, Atlas de Projetos & Proatividade — 0% GPU / <100 MB RAM):**
  ```bash
  python interfaces/daemon.py
  ```
  *(Coordena-se via lease Redis `daemon:core_owner` com o bot do Discord para evitar duplicação e continua monitorando atividades mesmo quando o `llama-server` está desligado).*
- **Para iniciar o Bot do Discord (Hub de Canais, OCR de Prints & Fallback):**
  ```bash
  python interfaces/discord_bot.py
  ```
  *(Caso o Core Daemon não esteja ativo separadamente, o Bot assume os daemons de agenda, e-mail, desvio de foco e reflexão cognitiva a cada 60s).*
- **Para executar a reflexão cognitiva manualmente em lote (opcional):**
  ```bash
  python memory/worker.py
  ```
- **Para usar o Assistente de Voz no PC (Microfone + Alto-falante):**
  ```bash
  python interfaces/voice_assistant.py
  ```
- **Para o terminal CLI interativo de desenvolvimento:**
  ```bash
  python interfaces/cli.py
  ```

### Cache Persistente de Embeddings (FastEmbed)
O módulo `memory/embeddings.py` usa `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` com cache persistente em `~/.cache/fastembed` (configurável via `FASTEMBED_CACHE_PATH`), evitando que o modelo seja apagado de `/tmp/fastembed_cache` ao reiniciar o sistema.

Para pré-baixar o modelo uma única vez (ou contornar `429 Too Many Requests` do HuggingFace com um token gratuito em `HF_TOKEN`):
```bash
HF_TOKEN=seu_token_hf_opcional python -c "from memory.embeddings import get_embedding; get_embedding('warmup')"
```

---

## 3. Variáveis de Ambiente (`.env`)

O arquivo `.env` na raiz deve conter as configurações principais:

```ini
# PostgreSQL + pgvector
POSTGRES_USER=ai_user
POSTGRES_PASSWORD=ai_password
POSTGRES_DB=ai_assistant
POSTGRES_PORT=5433
DATABASE_URL=postgresql://ai_user:ai_password@localhost:5433/ai_assistant

# Barramento de Eventos Redis
REDIS_URL=redis://localhost:6379/0

# LLM Local (llama-server & Router Mode Presets — fonte única em models_preset.ini via `; @role:` / `; @kv_cache:`)
LLAMA_SERVER_URL=http://localhost:8080/v1
LLAMA_MODELS_PRESET=models_preset.ini
LLAMA_MODEL_ALIAS=qwen-coder
LLAMA_ROUTER_PRESETS_ENABLED=true
AIGIS_KV_CACHE_DIR=data/kv_cache

# Organização, Curiosidade e Sonho Cognitivo em Ociosidade (0% GPU guard)
IDLE_DREAMER_ENABLED=true
IDLE_MIN_INACTIVITY_MINUTES=15
IDLE_BOREDOM_COOLDOWN_SECONDS=10800
IDLE_DREAM_COOLDOWN_SECONDS=43200
IDLE_MAX_GTT_USED_MIB=1536
IDLE_DAILY_MOOD_HOUR=20

# Grafo do Obsidian & Diretório Próprio `Aigis Brain` (configuração persistida em data/obsidian_config.json)
OBSIDIAN_CONFIG_PATH=data/obsidian_config.json
OBSIDIAN_VAULT_PATH=/caminho/para/seu/Obsidian-Vault

# Córtex Visual / VLM Local em CPU Dedicado (Opcional)
LOCAL_VLM_URL=
LOCAL_VLM_MODEL=local-vlm

# Fallback Externo OpenAI-Compatible / Gemini (Opcional)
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

# Integração Discord
DISCORD_BOT_TOKEN=seu_token_aqui
DISCORD_OWNER_ID=seu_id_de_usuario

# Embeddings Locais (FastEmbed — cache persistente fora de /tmp)
FASTEMBED_CACHE_PATH=~/.cache/fastembed
# HF_TOKEN=  # Opcional: evita rate limit (429 Too Many Requests) no primeiro download

# Percepção de Atividade & Semente Opcional
AIGIS_WINDOW_PROVIDER=auto   # auto | hyprland | sway | x11 | windows | none
AIGIS_USER_SEED_PATH=data/user_seed.json
AIGIS_HABITS_PATH=data/habits.json
AIGIS_ACTIVITY_RULES_PATH=data/activity_rules.json
PROJECTS_PATH=/caminho/para/seus/projetos
# AIGIS_URGENT_EMAIL_KEYWORDS=importante,urgente,prioridade,alerta  # Opcional (sobrescreve user_seed.json)
# AIGIS_PROACTIVE_TOPICS=\baigis\b                                 # Opcional: regex/termos separados por vírgula
```

---

## 4. Padrões de Código, Linting & Testes

O projeto utiliza o **Ruff** com regras estritas configuradas no `pyproject.toml` e testes via `pytest`. Antes de fazer commits ou alterações (com o ambiente `aigis` ativado):

```bash
# Instalar dependência OCR CPU caso necessário
pip install rapidocr-onnxruntime

# Testes (Visão, Roteamento, SystemAtlas, ActivityWatcher, Comunicação, Obsidian Graph, Seed, Normalizador TTS, Budget, Code Mode, RAG/Ontologia e Fachada de Tools)
python -m pytest tests/test_vision_and_router.py tests/test_temporal_and_atlas.py tests/test_messaging_and_providers.py tests/test_router_presets_and_dreamer.py tests/test_modular_router_comm_and_obsidian.py tests/test_generic_persona_habits_and_seed.py tests/test_text_normalizer.py tests/test_client_budget_and_routing.py tests/test_code_mode.py tests/test_ontology_and_rag.py tests/test_tools_facade_and_config.py -v

# Benchmark Fase 1 (latências fd/rg/psutil/TemporalStateLedger e 0-VRAM)
python tests/benchmark_system_awareness.py

# Checagem de regras e imports
python -m ruff check core interfaces memory perception tools

# Formatação automática de código
python -m ruff format core interfaces memory perception tools
```

---

## 5. Curadoria Contínua de Datasets & Estado da Persona

A Aigis aprende e extrai dados de treinamento continuamente a partir do uso real sem exigir hardcodes de usuário no repositório:
- **Semente Opcional, Hábitos & Gatilhos Configuráveis (`config/user_seed.example.json` → `data/user_seed.json`, `data/habits.json`, `data/activity_rules.json`):** Arquivos privados e opcionais (listados no `.gitignore`). Além de identidade, vocabulário, hábitos e fatos iniciais, `user_seed.json` (ou as envs `AIGIS_URGENT_EMAIL_KEYWORDS` / `AIGIS_PROACTIVE_TOPICS`) parametriza palavras-chave de e-mail urgente (`core/proactive_hub.py`, `tools/google_workspace.py`) e tópicos regex de intervenção proativa (`interfaces/discord_bot.py`). Se ausentes, a Aigis opera com padrões neutros, descobre projetos Git em `PROJECTS_PATH` (`discover_local_projects`), extrai tags/hubs do Obsidian (`WorkspaceHub`) e aprende organicamente via diálogo e conectores. Caso deseje pré-popular persona, hábitos e fatos iniciais no PostgreSQL: `python -m memory.seed_loader`.
- **Ferramentas Modulares (`tools/system.py`):** Fachada retrocompatível expondo as 25 ferramentas (26 entradas em `AVAILABLE_TOOLS` com alias legado `remember_fact`) divididas por domínio em `tools/filesystem.py`, `tools/web_and_memory.py`, `tools/google_workspace.py` e `tools/perception_tools.py`.
- **Normalização Vocal PT-BR Desacoplada (`core/text_normalizer.py`, `config/pronunciation_ptbr.json`):** Regras numéricas e soletrador algorítmico de siglas em módulo Python puro (`0% GPU`), com léxico base versionado e customizações privadas opcionais em `data/pronunciation_overrides.json` (`AIGIS_PRONUNCIATION_OVERRIDES_PATH`).
- **Estado Dinâmico da Persona (`data/persona_state.json`):** Gerado localmente no primeiro boot; contém humor atual, afinidade, tratamento opcional (`honorific`) e vocabulário aprendido.
- **Template Opcional de Daily Note (`docs/templates/daily_note_example.md`):** Esqueleto inicial recomendado para o Obsidian (a Aigis também suporta qualquer template customizado via descoberta única em `ObsidianGraphIndex.discover_daily_schema_once`, destila notas em prosa livre em `data/reflections/daily_mood_cache.json` após `IDLE_DAILY_MOOD_HOUR` via cache por `mtime`, injeta o snapshot O(1) em TTL no turno e expõe consulta RAG sob demanda via `read_daily_notes_context` nas 25 ferramentas).
- **Dataset SFT (`data/training/aigis_sft.jsonl`):** Conversas multi-turn de alta qualidade gravadas para supervised fine-tuning.
- **Dataset DPO (`data/training/aigis_dpo.jsonl`):** Pares de preferência (`chosen`/`rejected`) capturados quando o usuário corrige a assistente.
- Para detalhes sobre o processo de fine-tuning LoRA, consulte o [Plano de Fine-Tuning LoRA](LORA_FINETUNING_PLAN.md).
