# Project AIGIS — Arquitetura e Engenharia do Sistema

A **Aigis** é um sistema de Inteligência Artificial Pessoal Autônomo com presença contínua e multimodal, projetado para operar localmente no hardware de Natanael (Windows 11, AMD Radeon RX 7600), com consciência de estado, memória de longo prazo e capacidade de ação direta no sistema operacional.

---

## 1. Visão Geral da Arquitetura

O sistema é dividido em **6 pilares fundamentais**:

```mermaid
flowchart TD
    subgraph Interfaces ["1. Interfaces de Entrada & Saída"]
        MIC[Microfone Local / STT] --> VA[Voice Assistant]
        DISC[Discord Gateway / Bot] --> DB[Discord Bot]
        CLI[Terminal CLI / Dev]
    end

    subgraph Bus ["2. Barramento Híbrido (Pub/Sub Efêmero + Redis Streams Duráveis)"]
        REDIS[(Redis 7: Pub/Sub + Streams XACK/DLQ)]
        VA <--> REDIS
        DB <--> REDIS
        PH[Proactive Life Hub] -->|stream:proactive_alerts| REDIS
    end

    subgraph Timeline ["3. Linha do Tempo Unificada"]
        VA <--> ST[Shared Timeline / Postgres]
        DB <--> ST
        ST --> Ctx[Context Manager / Dynamic Prompt]
    end

    subgraph Cognicao ["4. Cérebro, Roteamento Híbrido & Raciocínio"]
        Ctx --> RTR[ModelRouter: Local-First + Fallback]
        RTR --> LLM[llama-server: Qwen2.5-7B-Instruct KV f16 + FA]
        RTR -. Fallback/Redação Privacidade .-> Cloud[Fallback Externo Opcional]
        Persona[(Estado da Persona: data/persona_state.json)] <--> Ctx
        LLM --> Tools[Motor de Execução de Ferramentas]
        Tools --> PS[PowerShell / Bash Runners]
        Tools --> FS[Filesystem, Screen & Web Tools]
        Tools --> GSuite[Google Workspace: Calendar, Gmail, Drive]
    end

    subgraph Visao ["5. Córtex Visual & Percepção de Sistema (0% GPU)"]
        DISC -->|Anexo Imagem| VS[VisionService: RapidOCR CPU]
        Tools -->|inspect_screen / analyze_image| VS
        VS -->|Grim Efêmero + Hyprctl| Screen[Tela Linux / Hyprland]
        AW[ActivityWatcher: WindowFocusProvider Multi-OS] --> REDIS
        AW --> PG_ACT[(Postgres: activity_sessions & task_ledger)]
        SA[SystemAtlas: fd / rg / psutil / Docker] --> Tools
        LEDGER[TemporalStateLedger: Passado / Presente / Futuro] -. "~120 tokens" .-> Ctx
        VS -. Opcional VLM CPU/Cloud .-> Cloud
    end

    subgraph Memoria ["6. Memória Permanente & Reflexão"]
        LLM -. Background Daemon (60s) .-> MW[Worker de Reflexão Cognitiva]
        MW --> KG[(Grafo de Conhecimento: Tripletos)]
        MW --> VEC[(pgvector: Embeddings FastEmbed)]
        MW --> EP[(Memória Autobiográfica: user_profiles & episodic_memories)]
        MW --> DC[Curador de Datasets: SFT / DPO]
        DC --> DTR[(data/training: SFT & DPO jsonl)]
        MW -. Evolui .-> Persona
        KG -. < 5ms Retrieval .-> Ctx
        VEC -. Similaridade Semântica .-> Ctx
        EP -. Perfil & Episódios .-> Ctx
    end

    subgraph Voz ["7. Síntese Vocal Ultrarrápida"]
        LLM --> TTS[Piper Dii PT-BR / Kokoro EN]
        TTS --> RVC[RVC v2 In-VRAM GPU / AMD RX 7600]
        RVC --> AudioOut[Saída de Áudio / Alto-falante]
    end
```

---

## 2. Módulos do Sistema

### 2.1. Cérebro Local & Roteamento Híbrido (`core/client.py` & `core/model_router.py`)
- **Backend:** `llama-server` (porta `8080`) rodando **Qwen2.5-7B-Instruct** quantizado em `Q4_K_M` com janela de contexto de **8192 tokens**, Flash Attention ativado (`-fa on`), KV Cache `f16` (`-ctk f16 -ctv f16`, selecionado após ablação empírica sobre Vulkan RADV frente a `q8_0` — que reduz ~230 MiB de VRAM ao custo de ~1 tok/s — e frente a `-fa off`) e `--cache-reuse 256` (~42.7 tok/s no prompt completo e ~44.5 tok/s em contexto curto, com speedup de 29.2x no TTFT em cache). Veja [`docs/benchmarks/BENCHMARK_LOG.md`](benchmarks/BENCHMARK_LOG.md).
- **Roteador Híbrido Local-First (`ModelRouter`):** Verifica saúde do servidor local com cache de 5s TTL (custo zero em regime contínuo). Escala automaticamente para fallback OpenAI-compatible apenas quando o servidor local está desligado/indisponível, em estouro de janela (`FALLBACK_LOCAL_MAX_CHARS`), ou sob pedido explícito do usuário, aplicando redação automática de segredos (`sanitize_messages_for_cloud`) e sinalização transparente no chat.
- **Modo de Operação:** ReAct (Reasoning + Acting) via OpenAPI Tools nativo, execução assíncrona/não bloqueante de ferramentas e fallback de extração sintática.
- **Roteador Context-Aware (`should_enable_tools` & `strip_passive_blocks`):** Isola blocos visuais/passivos (`[Percepção Visual ...]`) e metadados automáticos de anexo antes de classificar intenção, impedindo que palavras como *"email"* dentro de prints disparem ferramentas indevidamente e permitindo streaming imediato em ~1s.
- **Interceptor Anti-Alucinação com Escopo Estrito:** Impede respostas em texto simulando ações ou fingindo conteúdo sem chamada de ferramenta correspondente, restrito rigorosamente ao escopo solicitado pelo usuário para evitar falsos positivos em conversas conceituais.
- **Diferenciação por Canal (Discord vs Voz no PC):** Adapta o formato de resposta de acordo com a interface — respostas completas, analíticas e com planos estruturados no Discord (texto) e falas ultra-concisas de 1 frase no canal de voz no PC.
- **Injeção Cognitiva Dinâmica Preservando KV Cache:** O system prompt (`prompts/system.md`) permanece 100% estático para reutilização integral de prefix KV cache no `llama-server`. Informações contextuais dinâmicas (humor da persona, perfil sociopsicológico do usuário, memórias episódicas recentes e memórias semânticas) são injetadas exclusivamente no encerramento da última mensagem de usuário (`obter_contexto_cognitivo_completo()`).
- **Modo Parceira Cognitiva & Co-piloto:** Configuração diretiva no prompt de sistema instruindo a Aigis a atuar como colaboradora intelectual ativa — desafiando ideias construtivamente, propondo alternativas de arquitetura e demonstrando raciocínio compartilhado.
- **Hook de Feedback Imediato (`on_tool_start`):** Notifica vocalmente o usuário antes do início de comandos lentos (ex: *"Criando o arquivo..."*, *"Lendo e-mail..."*), reduzindo a latência percebida para <50ms.

### 2.2. Interfaces (`interfaces/`)
- **Voz no PC (`interfaces/voice_assistant.py`):**
  - **STT (Speech-to-Text):** Faster-Whisper `small` rodando com pré-roll de áudio e parada automática via VAD/energia calibrada.
  - **Áudio de Saída:** Pipeline híbrido em dois estágios: Piper Dii local (PT-BR) / Kokoro ONNX (EN) + Trato Vocal In-VRAM RVC v2 40kHz da Aigis em PyTorch GPU (AMD Radeon RX 7600 via ROCm/Vulkan ou DirectML).
  - **Normalização Fonética de Anglicismos:** Dicionário com mais de 80 termos técnicos (TypeScript, Python, Docker, Desktop, etc.) adaptados em tempo real para pronúncia natural em prosódia brasileira sem distorções robóticas.
- **Discord Bot (`interfaces/discord_bot.py`):**
  - Presença contínua no servidor com múltiplos canais temáticos dedicados: `#aigis-agenda`, `#aigis-inbox`, `#aigis-feed`, `#aigis-status`.
  - Sincronização em tempo real via Redis, OCR automático em anexos de imagem e suporte a arquivos/código.
- **Core Daemon Standalone (`interfaces/daemon.py`):**
  - Processo always-on ultraleve (<100 MB RAM, 0% GPU) independente do `discord_bot.py` e do `llama-server`. Mantém `ActivityWatcher`, atualizações periódicas de `SystemAtlas`/`WorkspaceHub`, `ProactiveLifeHub` e `CognitiveWorker` sob coordenação via lease Redis `daemon:core_owner`.

### 2.3. Sessão Unificada, Timeline & Livro-Razão Temporal (`core/timeline.py` & `core/temporal_state.py`)
- **Tabelas:** `shared_timeline`, `activity_sessions` e `task_ledger` no PostgreSQL (porta `5433`).
- **Propósito:** Garante coerência contínua entre voz no PC e Discord (`shared_timeline`) e alimenta o `TemporalStateLedger` — contrato central que compila **Passado** (sessões agregadas e tarefas concluídas), **Presente** (janela/projeto em foco via Redis/Hyprland, contexto mobile, tarefas ativas e RAM/VRAM) e **Futuro** (`task_ledger` pendente e `daily_briefing`) com cache TTL de 15s (`~0.001ms` em hit).
- **Histórico Estruturado & Sanitização:** Grava chamadas e resultados de ferramentas em metadados JSON, permitindo continuidade de comandos entre múltiplos turnos, e filtra afirmações não verificadas para evitar contaminação de contexto.

### 2.4. Hub Proativo de Vida & Barramento Híbrido (`core/proactive_hub.py` & `core/bus.py`)
- **Mensageria Híbrida no Redis 7 (0 MB Extras):**
  - **Pub/Sub Efêmero (*at-most-once*):** presença em tempo real (`aigis:state`, `aigis:voice`, `aigis:discord`).
  - **Redis Streams Duráveis (*at-least-once* com Consumer Groups, `XACK`, `XAUTOCLAIM` e Dead-Letter `stream:dead_letter`):** garante entrega confiável e recuperação offline em `stream:proactive_alerts` (consumido pelo Discord Bot), `stream:jobs` (fila assíncrona) e `stream:mobile_events` (Tailscale/mobile).
- **Lembretes Antecipados de Agenda:** Monitoramento a cada 60s disparando alertas no Discord 15 a 30 minutos antes do início de compromissos com menção do usuário.
- **Triagem Inteligente de Gmail:**
  - Descarte rigoroso de newsletters e marketing via cabeçalhos RFC (`List-Unsubscribe`, `List-Id`) e detecção heurística de remetentes de disparos automatizados.
  - Alertas com priorização visual em `#aigis-inbox` e menção para itens urgentes/importantes.
  - **Deduplicação Persistente em Disco (`data/notified_emails.json`):** Garante tolerância a reinicializações e falhas, impedindo que um e-mail seja notificado mais de uma vez.

### 2.5. Motor de Ferramentas (`tools/system.py`)
- **Google Calendar (`create_calendar_event`, `delete_calendar_event`):** Resolução semântica de dias da semana, suporte a regras de recorrência (`RRULE:FREQ=WEEKLY;BYDAY=...`), coloração temática dinâmica (`colorId`) e exclusão em lote de instâncias duplicadas.
- **Leitura Verificada de E-mails (`read_email_body`):** Extração real do corpo MIME plaintext ou snippet no Gmail por ID ou busca flexível por assunto/urgência, blindada contra alucinações.
- **Google Drive (`search_google_drive`, `read_google_drive_file`):** Consulta de documentos e anotações armazenadas no Drive.
- **Manipulação Verificada de Arquivos (`create_file`, `delete_file`):** Criação e exclusão atômica com validação física no disco (`Path.exists()`) e retorno estruturado (`verified: true`).
- **Visão & Tela Sob Demanda (`analyze_image`, `inspect_screen`):** Análise de imagens locais via OCR em CPU e captura efêmera do desktop Hyprland via `grim` + `hyprctl activewindow -j` com exclusão automática imediata do arquivo temporário em `/tmp`.
- **Introspecção de Sistema & Plano Temporal (`inspect_machine_state`, `inspect_directory_tree`, `search_codebase`, `manage_task_ledger`, `get_activity_report`):** Telemetria de CPU/RAM/VRAM/Docker/portas, listagem ultrarrápida via `fd`, busca em código via `rg`, gestão do `task_ledger` e consolidação de tempo gasto por categoria/projeto.
- **Sessão Persistente PowerShell (Windows) & Bash (Linux):** Execução isolada com timeout configurável e truncamento inteligente de saída.

### 2.6. Memória Permanente & Autobiográfica (`memory/`)
- **Grafo de Conhecimento:** Tripletos relacionais (`sujeito -> predicado -> objeto`) no PostgreSQL para fatos atômicos invariantes sobre o mundo e o usuário.
- **Busca Vetorial:** `pgvector` com embeddings gerados via FastEmbed local em CPU/ONNX para recuperação semântica contextual.
- **Perfil do Usuário (`user_profiles`):** Tabela relacional com chave primária em `trait_key` que modela o perfil sociopsicológico contínuo de Natanael (preferências de comunicação, hábitos noturnos, rotina acadêmica, estilo técnico, projetos ativos e traços de personalidade), com nível de confiança (`confidence: 0.0 - 1.0`).
- **Memória Episódica (`episodic_memories`):** Registro de episódios vivenciados, decisões arquiteturais tomadas e marcos de conversas, indexados por data e relevância (`importance: 1 - 5`).

### 2.7. Estado Dinâmico da Persona (`core/persona.py`)
- **Arquivo de Estado:** `data/persona_state.json`.
- **Evolução Contínua:** Modela o estado anímico e relacional da Aigis em tempo real:
  - `mood` (ex: focado, animado, cúmplice, reflexivo, protetor).
  - `energy` (0.0 a 1.0).
  - `affinity_level` (0.0 a 1.0, escala de vínculo e intimidade intelectual).
  - `shared_vocabulary` (gírias internas, apelidos de código e termos familiares cunhados entre o usuário e a Aigis).
  - `behavioral_adaptations` (adaptações aprendidas na convivência, ex: ser mais concisa ao depurar à noite).

### 2.8. Worker de Reflexão Cognitiva & Curador de Datasets (`memory/worker.py` & `memory/dataset_curator.py`)
- **Ciclo de Reflexão:** Executa em background a cada 60s acoplado ao loop assíncrono do Discord Bot (`_cognitive_daemon`).
- **Extração Unificada via LLM:** Analisa novos lotes de interações na `shared_timeline` em um único prompt estruturado via Qwen2.5, extraindo simultaneamente:
  1. Fatos atômicos para o Grafo de Conhecimento.
  2. Atualizações no perfil do usuário (`user_profiles`).
  3. Resumos de episódios marcantes (`episodic_memories`).
  4. Adaptações de humor e termos para o estado da persona (`data/persona_state.json`).
  5. Detecção de correções do usuário sobre erros anteriores da assistente.
- **Curadoria Contínua de Datasets para Fine-Tuning LoRA:**
  - **SFT (`data/training/aigis_sft.jsonl`):** Sessões de diálogo ricas e construtivas com contexto preservado em formato ChatML multi-turn.
  - **DPO (`data/training/aigis_dpo.jsonl`):** Pares de preferência (`prompt`, `chosen`, `rejected`) extraídos automaticamente quando o usuário sinaliza uma correção ou repreensão a uma resposta da assistente.

### 2.9. Motor de Iniciativa Autônoma Proativa (`core/proactive_hub.py`)
- **Proatividade Ancorada em Realidade Real:** Integra `state:current_activity` e `activity_sessions` às decisões autônomas:
  - **Vigilância Noturna de Saúde e Descanso (23:30–04:00):** Cita o app/projeto ativo quando há atividade recente e evita disparos se o usuário estiver ocioso.
  - **Reconhecimento Pós-Hábitos (~09:00 Mandarim / ~22:00 LeetCode):** Verifica automaticamente se já foram registrados `>= 15 min` no dia para elogiar a consistência antes de cobrar.
  - **Detecção de Desvio de Foco (`check_focus_drift`):** Alerta suavemente se o usuário permanece `>= 15 min` em lazer durante um bloco ativo no Google Calendar, protegido por cooldown no Redis (`initiative:focus_drift_*`).
- **Proteção Anti-Spam com Redis:** Locks distribuídos com TTL (`initiative:sleep_check_*`, `initiative:mandarim_check_*`, etc.) garantem disparo único e não invasivo.

### 2.10. Córtex Visual & Atlas de Sistema (`perception/`)
- **Córtex Visual Modular (`perception/vision_service.py`):** OCR em CPU/RAM (`RapidOCR`, 0% VRAM), ordenação visual de blocos `[Percepção Visual do Anexo]` e escalonamento opcional para `LOCAL_VLM_URL` ou nuvem.
- **Atlas de Sistema (`perception/system_atlas.py`):** Introspecção sub-10ms em repositórios e código (`fd`, `rg`), status Git/stack de projetos, telemetria `/proc`/sysfs AMD VRAM, Docker, portas TCP e janela Hyprland.
- **Vigilância de Atividades Multiplataforma (`perception/activity_watcher.py` & `perception/window_providers.py`):** Desacoplado via padrão Adapter (`WindowFocusProvider`), suportando automaticamente **Hyprland** (`.socket2.sock`), **Sway** (`swaymsg`), **X11** (`xprop`), **Windows 10/11** (`ctypes` `GetForegroundWindow`) e modo **Fallback** (`none`/mobile-only), com limiar anti-ruído de 15s e regras em `config/activity_rules.json`. Métricas em [`docs/benchmarks/system_awareness_metrics.jsonl`](benchmarks/system_awareness_metrics.jsonl).

---

## 3. Infraestrutura & Portas

| Serviço | Tecnologia | Endereço / Porta | Finalidade |
| :--- | :--- | :--- | :--- |
| **LLM Server** | llama.cpp / llama-server | `http://localhost:8080/v1` | Inferência do modelo neural (Qwen2.5-7B, KV f16 + FA) |
| **Córtex Visual (OCR)** | RapidOCR / ONNX CPU | CPU / RAM (0% VRAM) | OCR de prints no Discord e captura efêmera (`grim`) |
| **Fallback Externo** | API compatível OpenAI (opcional) | Configurável via `.env` | Resposta quando LLM/VLM local está offline ou inviável |
| **Banco de Dados** | PostgreSQL 16 + pgvector | `localhost:5433` (Docker: `ai_assistant_postgres`) | Grafo de conhecimento, vetores e timeline |
| **Barramento & Cache** | Redis 7 | `localhost:6379` (Docker: `ai_assistant_redis`) | Pub/Sub em tempo real e estado efêmero |
| **Google Workspace** | Google APIs OAuth2 | `token.json` local | Calendar, Gmail e Drive |
| **Voz (Piper Dii / Kokoro)** | ONNX Runtime | Local / RAM | TTS inicial de alta velocidade |
| **Voz (RVC v2)** | PyTorch DirectML / ROCm | GPU AMD Radeon RX 7600 | Timbre oficial da Aigis (40kHz) |
