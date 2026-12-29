import asyncio
import inspect
import json
import os
import re
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from loguru import logger
from openai import APIConnectionError, AsyncOpenAI, BadRequestError

from core.code_mode import (
    CODE_MODE_TOOL_SCHEMAS,
    make_async_safe_executor,
    run_sandbox,
    search_tools,
)
from core.model_router import (
    LocalModelOfflineError,
    ModelRouter,
    RouteDecision,
    sanitize_messages_for_cloud,
)
from tools.system import ALL_TOOL_SCHEMAS, AVAILABLE_TOOLS

load_dotenv()

client = AsyncOpenAI(
    base_url=os.getenv("LLAMA_SERVER_URL", "http://localhost:8080/v1"),
    api_key="no_need",
)

MODEL_ALIAS = os.getenv("LLAMA_MODEL_ALIAS", "qwen-coder")

_PASSIVE_VISUAL_RE = re.compile(
    r"\[Percepção Visual (?:do Anexo|da Tela)[^\]]*\].*?\[Fim da Percepção Visual\]",
    re.DOTALL,
)
_PASSIVE_MEMORY_RE = re.compile(
    r"\[Contexto Passivo de Memória[^\]]*\].*?\[Fim do Contexto de Memória\]",
    re.DOTALL,
)
_TEMPORAL_STATE_RE = re.compile(
    r"\[Estado Temporal & Operacional[^\]]*\].*?\[Fim do Estado Temporal\]",
    re.DOTALL,
)
_PASSIVE_DAILY_MOOD_RE = re.compile(
    r"\[Contexto Diário Recente[^\]]*\].*?\[Fim do Contexto Diário\]",
    re.DOTALL,
)
_CLOCK_LINE_RE = re.compile(r"\[Relógio do Sistema: [^\]]*\]")
_USER_MSG_MARKER_RE = re.compile(r"\[Mensagem Atual do Usuário\]:\s*")
_AUTO_ATTACHMENT_RE = re.compile(
    r"^\s*-\s*Anexo:\s+[^\n]+\bsalvo em\b[^\n]*$",
    re.MULTILINE,
)
_CHANNEL_PREFIX_RE = re.compile(
    r"^\s*\[(?:Discord|Voz no PC|Comando por Voz no PC|Mensagem via Discord)\]\s*:\s*",
)


def strip_passive_blocks(text: str) -> str:
    """Remove blocos visuais/passivos e metadados de anexo para isolar a intenção real do usuário."""
    if not text:
        return ""
    cleaned = _PASSIVE_VISUAL_RE.sub("", text)
    cleaned = _PASSIVE_MEMORY_RE.sub("", cleaned)
    cleaned = _TEMPORAL_STATE_RE.sub("", cleaned)
    cleaned = _PASSIVE_DAILY_MOOD_RE.sub("", cleaned)
    cleaned = _CLOCK_LINE_RE.sub("", cleaned)
    cleaned = _USER_MSG_MARKER_RE.sub("", cleaned)
    cleaned = _CHANNEL_PREFIX_RE.sub("", cleaned.lstrip())
    cleaned = _AUTO_ATTACHMENT_RE.sub("", cleaned)
    return cleaned.strip()


_CACHED_SYSTEM_PROMPT: str | None = None

_TRIVIAL_GREETING_WORDS: frozenset[str] = frozenset(
    {
        "oi",
        "olá",
        "ola",
        "eai",
        "eaí",
        "eae",
        "bom",
        "dia",
        "boa",
        "tarde",
        "noite",
        "tudo",
        "bem",
        "ok",
        "okay",
        "blz",
        "beleza",
        "valeu",
        "obrigado",
        "obrigada",
        "vlw",
        "show",
        "top",
        "certo",
        "combinado",
        "sim",
        "não",
        "nao",
        "tchau",
        "até",
        "ate",
        "hello",
        "hi",
    }
)

_PTBR_STOPWORDS: frozenset[str] = frozenset(
    {
        "para",
        "com",
        "sem",
        "por",
        "que",
        "qual",
        "quais",
        "quem",
        "onde",
        "quando",
        "como",
        "sobre",
        "meu",
        "minha",
        "meus",
        "minhas",
        "seu",
        "sua",
        "seus",
        "suas",
        "isso",
        "isto",
        "aquilo",
        "aqui",
        "ali",
        "esta",
        "este",
        "esse",
        "essa",
        "você",
        "voce",
        "aigis",
        "fala",
        "dizer",
        "saber",
    }
)


def invalidate_system_prompt_cache() -> None:
    """Limpa o cache em RAM do System Prompt (usado após atualizar seed ou em testes)."""
    global _CACHED_SYSTEM_PROMPT
    _CACHED_SYSTEM_PROMPT = None


def _compose_system_prompt(seed_path: Path | None = None) -> str:
    """Compõe o System Prompt estático uma vez no boot preservando Prefix KV Cache."""
    from memory.seed_loader import get_owner_identity, load_user_seed

    base = Path("prompts/system.md").read_text(encoding="utf-8")
    identity = get_owner_identity(seed_path=seed_path)
    seed = load_user_seed(seed_path=seed_path)

    vault_env = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
    projects_env = (os.getenv("PROJECTS_PATH") or "").strip()

    lines: list[str] = [
        f"- Nome/identificador configurado do proprietário: {identity['owner_name']}",
    ]
    if identity["preferred_nick"]:
        lines.append(f"- Apelido preferido: {identity['preferred_nick']}")
    if identity["honorific"]:
        lines.append(f"- Tratamento preferido (opcional): {identity['honorific']}")
    if identity["hardware_summary"]:
        lines.append(f"- Ambiente de hardware declarado: {identity['hardware_summary']}")
    if vault_env:
        lines.append(f"- Vault do Obsidian configurado: `{vault_env}`")
    if projects_env:
        lines.append(f"- Diretório de projetos locais: `{projects_env}`")

    seed_projects = [str(p).strip() for p in (seed.get("active_projects") or []) if str(p).strip()]
    if seed_projects:
        lines.append(f"- Projetos iniciais informados: {', '.join(seed_projects)}")

    if not seed and not identity["preferred_nick"]:
        lines.append(
            "- Perfil inicial neutro: nenhuma semente privada (`user_seed.json`) foi fornecida; "
            "aprenda preferências, projetos e rotinas organicamente pela conversa e conectores."
        )

    return base.rstrip() + "\n\n# Contexto Local Inicial (Estático no Boot)\n" + "\n".join(lines) + "\n"


def is_code_mode_enabled() -> bool:
    """Define se o Code Mode (`search_tools` + `run_sandbox` via bubblewrap) está ativo por padrão."""
    raw = os.getenv("AIGIS_CODE_MODE", "true").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _extract_stream_result(
    content_parts: list[str],
    tc_map: dict[int, dict[str, Any]],
) -> tuple[str | None, dict[str, Any] | None, str | None, str]:
    """Reconstrói `(func_name, func_args, tool_id, content)` a partir de chunks streaming OpenAI."""
    content = "".join(content_parts)
    if tc_map:
        first_idx = min(tc_map.keys())
        tc = tc_map[first_idx]
        raw_args = tc.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:  # noqa: BLE001
            args = {}
        if tc.get("name"):
            return str(tc["name"]), args, str(tc.get("id") or "call_0"), content

    class _MsgStub:
        def __init__(self, text: str) -> None:
            self.tool_calls = None
            self.content = text

    name, args, tid = extrair_tool_call(_MsgStub(content))
    return name, args, tid, content


def load_system_prompt(force_reload: bool = False, seed_path: Path | None = None) -> str:
    """Carrega e cacheia o System Prompt estático no boot para preservar 100% do Prefix KV Cache."""
    global _CACHED_SYSTEM_PROMPT
    if seed_path is not None:
        return _compose_system_prompt(seed_path=seed_path)
    if force_reload or _CACHED_SYSTEM_PROMPT is None:
        _CACHED_SYSTEM_PROMPT = _compose_system_prompt()
    return _CACHED_SYSTEM_PROMPT


def should_enable_tools(user_text: str, conversation_messages: list[dict] | None = None) -> bool:
    """
    Roteador rápido de intenção:
    Se a fala for apenas conversação casual, cumprimento ou alívio (ex: 'oi', 'bom dia', 'boa deu certo'),
    desativa os esquemas de ferramentas para permitir que o modelo responda em ~1 segundo.
    Se contiver intenção de ação (arquivos, comandos, pesquisas, leituras, tela/visão ou retentativas), ativa as ferramentas.
    """
    clean_text = strip_passive_blocks(user_text)
    if not clean_text:
        return False

    texto = clean_text.lower()

    # Se o usuário explicitamente negar ferramentas ou expressar que é apenas opinião/conversa
    EXPLICIT_NO_TOOL_PATTERNS = [
        r"\bn[aã]o tem (nenhum )?(email|e-mail|arquivo|evento|compromisso)\b",
        r"\bn[aã]o [eé] (sobre )?(email|e-mail|arquivo|evento)\b",
        r"\bsem (email|e-mail|arquivo|evento)\b",
        r"\bquero (apenas|s[oó]) (sua )?(opini[aã]o|plano|ideia|ajuda|conversa)\b",
        r"\bs[oó] estou pontuando\b",
        r"\bapenas conversando\b",
        r"\bvoc[eê] acha que\b",
        r"\bo que voc[eê] acha\b",
        r"\bqual (a|sua) opini[aã]o\b",
    ]
    if any(re.search(p, texto) for p in EXPLICIT_NO_TOOL_PATTERNS):
        return False

    # Padrões que exigem ferramentas ativas
    ACTION_PATTERNS = [
        r"\b(cria|crie|crio|criar|criando|criação)\b",
        r"\b(apaga|apague|apago|apagar|deleta|delete|deleto|deletar)\b",
        r"\b(remove|remova|removo|remover|exclui|exclua|excluo|excluir)\b",
        r"\b(l[eê]|leia|ler|lendo|leitura|mostra|mostre|listar|lista)\b",
        r"\b(pesquisa|pesquise|pesquisar|busca|busque|buscar|procura|procure)\b",
        r"\b(executa|execute|executar|roda|rode|rodar|rodou|rodando)\b",
        r"\b(arquivo|pasta|diret[oó]rio|vault|nota|script|processo|desktop|área de trabalho)\b",
        r"\b(tool|caulinho|ferramenta|comando)\b",
        r"\b(apontamento|evento|compromisso|reuni[aã]o|agenda|calend[aá]rio)\b",
        r"\b(drive|google drive|email|emails|e-mail|e-mails|gmail|inbox|pdf|doc)\b",
        r"\b(conteúdo|conteudo|diz nele|tem nele|escrito nele|leia o|ler o|qual o assunto)\b",
        r"\b(conseguiu|leu|verificou|abriu|checou|encontrou)\b",
        r"\b(urgente|importante)\b",
        r"\b(tenta|tente|tentar|de novo|novamente)\b",
        r"\b(minha tela|na tela|olha(?:r)? a tela|v[eê](?:r)? a tela|print da tela|captura(?:r)? a tela|screenshot|reanalisa(?:r)? (?:a )?imagem|analisa(?:r)? (?:a )?imagem)\b",
        r"\b(ram|vram|cpu|docker|portas|processos|sistema|m[aá]quina|desempenho)\b",
        r"\b(instala|instale|instalar|instalado|instalada|path|caminho)\b",
        r"(?:^|\s)/(?:home|tmp|etc|opt|usr|var)/",
        r"\b(busc(?:a|e|ar) no c[oó]digo|procur(?:a|e|ar) no c[oó]digo|estrutura da pasta|[aá]rvore de arquivos|diret[oó]rios)\b",
        r"\b(relat[oó]rio de atividade|quanto tempo|o que (?:eu )?fiz hoje|minhas tarefas|(?:adicion(?:a|e|ar)|inici(?:a|e|ar)|conclu(?:i|a|ir)|finaliz(?:a|e|ar)|nova) tarefa|marcar como conclu[ií]da|backlog|plano ativo)\b",
        r"\b(obsidian|daily note|nota di[aá]ria|notas di[aá]rias|grafo|wikilink|aigis brain)\b",
        r"\.txt\b|\.md\b|\.py\b|\.json\b|\.sh\b",
    ]
    if any(re.search(p, texto) for p in ACTION_PATTERNS):
        return True

    # Se a conversa recente contiver ações ou referências a emails/arquivos/agenda,
    # mantém ferramentas ativas APENAS para follow-ups curtos (ex: 'conseguiu?', 'o que tem nele?', 'apague ele')
    if conversation_messages and len(clean_text.split()) <= 6:
        non_system_msgs = [m for m in conversation_messages if m.get("role") != "system"]
        recent_text = " ".join(
            strip_passive_blocks(str(m.get("content", ""))).lower()
            for m in non_system_msgs[-4:]
        )
        has_recent_action_topic = any(
            k in recent_text
            for k in ("email", "e-mail", "gmail", "inbox", "arquivo", "pasta", "agenda", "evento", "apontamento")
        )
        if has_recent_action_topic:
            return True

    return False


async def recuperar_contexto_memoria(pergunta: str, user_id: str | None = None) -> str:
    """
    Busca no PostgreSQL (Grafo de Conhecimento + pgvector) fatos e memórias relevantes
    sem listas hardcoded: ignora apenas saudações triviais e ranqueia tripletos por
    sobreposição lexical dinâmica com a consulta.
    """
    clean_q = strip_passive_blocks(pergunta).strip()
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9_-]+", clean_q.lower())
    if not words:
        return ""
    if len(words) <= 3 and all(w in _TRIVIAL_GREETING_WORDS for w in words):
        return ""

    query_tokens = [w for w in words if len(w) >= 3 and w not in _PTBR_STOPWORDS]

    try:
        from core.context import get_local_user
        from memory.embeddings import get_embedding
        from memory.storage import MemoryStorage

        storage = MemoryStorage()
        uid = user_id or get_local_user().user_id
        linhas: list[str] = []
        vistos: set[str] = set()

        # 1. Busca vetorial por similaridade semântica (fora do event loop para não bloquear heartbeats)
        memorias = []
        try:
            query_vec = await asyncio.to_thread(get_embedding, clean_q)
            memorias = await storage.search_memories(
                query_vec, limit=3, min_similarity=0.30, user_id=uid
            )
        except Exception as emb_err:
            logger.warning(f"[Memória] Busca vetorial indisponível, usando apenas fatos lexicais: {emb_err}")

        # 2. Match lexical dinâmico contra os fatos estruturados do Grafo
        tripletos = await storage.get_all_triplets(user_id=uid)
        scored_triplets: list[tuple[int, str]] = []
        for t in tripletos:
            fato = f"{t.subject} -> {t.predicate} -> {t.object}"
            fato_lower = fato.lower()
            score = sum(1 for tok in query_tokens if tok in fato_lower)
            if score > 0:
                scored_triplets.append((score, fato))

        scored_triplets.sort(key=lambda item: item[0], reverse=True)
        for _, fato in scored_triplets[:8]:
            if fato not in vistos:
                vistos.add(fato)
                linhas.append(f"- Fato: {fato}")

        is_reflective_query = any(
            marker in clean_q.lower()
            for marker in ("quem", "qual", "lembra", "você sabe", "voce sabe", "meu", "minha", "sobre mim")
        )
        if is_reflective_query and len(linhas) < 3:
            for t in tripletos[:5]:
                fato = f"{t.subject} -> {t.predicate} -> {t.object}"
                if fato not in vistos:
                    vistos.add(fato)
                    linhas.append(f"- Fato: {fato}")

        for m in memorias:
            if m.content not in vistos:
                vistos.add(m.content)
                linhas.append(f"- Memória: {m.content}")

        if linhas:
            return "\n\n# Contexto Relevante da Memória Permanente:\n" + "\n".join(linhas)
    except Exception:  # noqa: BLE001
        pass
    return ""


async def obter_contexto_cognitivo_completo(pergunta: str, user_id: str | None = None) -> str:
    """
    Injeta a consciência autobiográfica, perfil do usuário e estado de personalidade
    em todas as conversas substantivas para garantir presença humanizada e co-piloto ativo.
    """
    from core.context import get_local_user
    from core.persona import PersonaManager
    from memory.storage import MemoryStorage

    storage = MemoryStorage()
    persona_mgr = PersonaManager.get_instance()
    uid = user_id or get_local_user().user_id

    blocos = []

    # 1. Bloco vivo da Persona da Aigis (Humor, cumplicidade, diretrizes aprendidas)
    try:
        persona_block = persona_mgr.get_persona_prompt_block()
        if persona_block:
            blocos.append(persona_block)
    except Exception:
        pass

    # 2. Perfil Ativo do Usuário (Hábitos, preferências, ritmo)
    try:
        traits = await storage.get_user_profile(user_id=uid)
        if traits:
            linhas_perfil = [f"- [{t.category.capitalize()}] {t.attribute}: {t.description}" for t in traits[:6]]
            blocos.append("[Perfil e Hábitos do Usuário]:\n" + "\n".join(linhas_perfil))
    except Exception:
        pass

    # 3. Memórias Episódicas Recentes (História compartilhada recente)
    try:
        episodes = await storage.get_recent_episodes(limit=2, user_id=uid)
        if episodes:
            linhas_ep = [f"- {e.occurred_on or 'Recente'}: {e.title} — {e.summary}" for e in episodes]
            blocos.append("[História Compartilhada / Episódios Recentes]:\n" + "\n".join(linhas_ep))
    except Exception:
        pass

    # 4. Fatos específicos do Grafo ou busca semântica
    ctx_memoria = await recuperar_contexto_memoria(pergunta, user_id=uid)
    if ctx_memoria:
        blocos.append(ctx_memoria)

    return "\n\n".join(blocos)


def extrair_tool_call(message) -> tuple[str | None, dict | None, str | None]:
    """
    Extrai chamadas de ferramenta suportando:
    1. Formato nativo OpenAI (tool_calls)
    2. Tags XML do Qwen (<function name="..." arguments='...' />)
    3. Blocos de markdown ou tags <tools> / <tool_call>
    4. Qualquer JSON com 'name' e 'arguments' presente no texto
    5. Sintaxe de função Python: func(arg="...")
    """
    # 1. Padrão nativo OpenAI
    if getattr(message, "tool_calls", None):
        tc = message.tool_calls[0]
        try:
            args = tc.function.arguments
            if isinstance(args, str):
                args = json.loads(args)
            return tc.function.name, args, tc.id
        except Exception:  # noqa: BLE001
            pass

    content = getattr(message, "content", None) or ""
    if not content:
        return None, None, None

    # 2. Formato XML (<function name="..." arguments='...' />)
    m_xml = re.search(r'<function\s+name=["\']([^"\']+)["\']', content)
    if m_xml:
        func_name = m_xml.group(1)
        args_match = re.search(r'arguments=(["\'])(.*?)\1', content, re.DOTALL)
        if args_match:
            try:
                return func_name, json.loads(args_match.group(2)), "call_xml_0"
            except Exception:  # noqa: BLE001
                pass
        return func_name, {}, "call_xml_0"

    # 3. Formato JSON dentro de blocos markdown, <tools> ou <tool_call> (com ou sem tag de fechamento)
    json_block = re.search(
        r"(?:```(?:json|xml)?|<tool_call>|<tools>)\s*(\{.*?\})(?:\s*(?:```|</tool_call>|</tools>)|$)",
        content,
        re.DOTALL,
    )
    if json_block:
        try:
            dados = json.loads(json_block.group(1))
            if isinstance(dados, dict) and "name" in dados:
                args = dados.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                return dados["name"], args, "call_local_0"
        except Exception:  # noqa: BLE001
            pass

    # 4. Qualquer JSON solto contendo 'name'
    brace_start = content.find("{")
    brace_end = content.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            dados = json.loads(content[brace_start : brace_end + 1])
            if isinstance(dados, dict) and "name" in dados:
                args = dados.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                return dados["name"], args, "call_local_0"
        except Exception:  # noqa: BLE001
            pass

    # 5. Chamada em sintaxe Python: func(arg="...") ou func(facts=[...])
    for func in AVAILABLE_TOOLS:
        m_func = re.search(rf"\b{func}\s*\((.*?)\)", content, re.DOTALL)
        if m_func:
            raw_args = m_func.group(1).strip()
            args = {}

            # Suporte a listas JSON / Python literals (ex: facts=[{...}])
            m_list = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(\[.*?\])", raw_args, re.DOTALL)
            if m_list:
                param_name = m_list.group(1)
                list_str = m_list.group(2)
                try:
                    args[param_name] = json.loads(list_str)
                except Exception:
                    try:
                        import ast

                        args[param_name] = ast.literal_eval(list_str)
                    except Exception:
                        pass

            # Suporte a kwargs normais: chave="valor"
            for m_kw in re.finditer(
                r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*["\'](.*?)["\']', raw_args, re.DOTALL
            ):
                if m_kw.group(1) not in args:
                    args[m_kw.group(1)] = m_kw.group(2)

            if not args and raw_args:
                m_direct = re.search(r'^["\'](.*?)["\']$', raw_args)
                if m_direct and func in ("read_file", "list_files"):
                    args["path"] = m_direct.group(1)
                elif m_direct and func == "execute_command":
                    args["command"] = m_direct.group(1)
            return func, args, "call_py_0"

    # 6. Fallback de Bloco de Código de Terminal (```powershell ... ``` ou ```bash ... ```)
    m_cmd_block = re.search(
        r"```(?:powershell|pwsh|cmd|bash|sh)?\r?\n(.*?)\r?\n```", content, re.DOTALL
    )
    if m_cmd_block:
        cmd_text = m_cmd_block.group(1).strip()
        # Se contiver comandos típicos de PowerShell ou Shell, executa como execute_command
        if any(
            cmd_text.startswith(k) or f" {k}" in cmd_text
            for k in ("Set-Content", "New-Item", "Get-", "echo", "cat", "dir", "mkdir")
        ):
            return "execute_command", {"command": cmd_text}, "call_block_0"

    return None, None, None


def _prepare_outbound_messages(messages: list[dict], is_fallback: bool) -> list[dict]:
    """Aplica redação de privacidade apenas quando a rota sai para a nuvem."""
    return sanitize_messages_for_cloud(messages) if is_fallback else messages


def _estimate_chars(msgs: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in msgs)


def _pop_oldest_history_entry(msgs: list[dict]) -> bool:
    """Remove a entrada mais antiga do histórico (preservando system[0] e o turno atual).

    Também remove mensagens `tool` órfãs imediatamente após um `assistant` com `tool_calls`.
    """
    if len(msgs) <= 2:
        return False
    removed = msgs.pop(1)
    if removed.get("tool_calls"):
        while len(msgs) > 2 and msgs[1].get("role") == "tool":
            msgs.pop(1)
    return True


def _trim_messages_for_budget(msgs: list[dict], max_chars: int) -> int:
    """Encurta o histórico in-place para caber no orçamento de caracteres."""
    removed_count = 0
    while _estimate_chars(msgs) > max_chars and _pop_oldest_history_entry(msgs):
        removed_count += 1
    return removed_count


def _is_context_overflow_error(err: Exception) -> bool:
    text = str(err).lower()
    return "exceeds the available context size" in text or "context_length_exceeded" in text


LOCAL_CTX_CHARS_BUDGET = 24000


def _compute_local_message_budget(msgs: list[dict], tools: list[dict] | None) -> int:
    """Calcula orçamento de chars para `msgs` sem nunca amputar o turno atual por causa do system prompt.

    Mantém pelo menos `system[0]` + 2500 chars de margem para histórico/turno atual;
    se `tools` forem grandes dentro de 8K tokens, o recovery de `BadRequestError` atua como válvula final.
    """
    sys_chars = _estimate_chars(msgs[:1])
    tools_overhead = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    return max(sys_chars + 2500, LOCAL_CTX_CHARS_BUDGET - tools_overhead)


async def _create_completion_with_failover(
    router: ModelRouter,
    route: RouteDecision,
    payload_messages: list[dict],
    tools: list[dict] | None,
    stream: bool,
) -> tuple[Any, RouteDecision]:
    """Executa chamada Chat Completions com failover automático e recovery de estouro de contexto."""
    if not route.is_fallback:
        tools_overhead = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
        local_budget = _compute_local_message_budget(payload_messages, tools)
        trimmed = _trim_messages_for_budget(payload_messages, local_budget)
        if trimmed:
            logger.debug(
                f"[BrainTrim] Removidas {trimmed} msgs antigas para caber no orçamento local "
                f"(budget={local_budget} chars, tools={tools_overhead} chars)."
            )

    req_kwargs: dict[str, Any] = {
        "model": route.model,
        "messages": _prepare_outbound_messages(payload_messages, route.is_fallback),
        "temperature": 0.2,
        "max_tokens": 1000,
        "stream": stream,
    }
    if tools is not None:
        req_kwargs["tools"] = tools

    try:
        resp = await route.client.chat.completions.create(**req_kwargs)
        return resp, route
    except BadRequestError as br_err:
        if route.provider != "local" or not _is_context_overflow_error(br_err):
            raise
        # Recovery automático: remove turnos antigos (até sobrar system + turno atual) e tenta 1x
        removed = 0
        for _ in range(3):
            if not _pop_oldest_history_entry(payload_messages):
                break
            removed += 1
        if removed == 0:
            raise
        logger.warning(
            f"[BrainTrim] Estouro de contexto local detectado; removidas {removed} msgs antigas e tentando novamente."
        )
        req_kwargs["messages"] = _prepare_outbound_messages(payload_messages, False)
        resp = await route.client.chat.completions.create(**req_kwargs)
        return resp, route
    except (APIConnectionError, httpx.ConnectError) as conn_err:
        if route.provider != "local":
            raise conn_err
        router.invalidate_local_health()
        fb = router.get_fallback_route(reason="local_error")
        if fb is None:
            raise LocalModelOfflineError() from conn_err

        req_kwargs["model"] = fb.model
        req_kwargs["messages"] = _prepare_outbound_messages(payload_messages, True)
        resp = await fb.client.chat.completions.create(**req_kwargs)
        return resp, fb


async def _stream_with_metrics(stream: Any, route: RouteDecision) -> AsyncGenerator[str, None]:
    """Itera tokens em streaming registrando TTFT e vazão média sem adicionar latência."""
    t_start = time.perf_counter()
    t_first_token: float | None = None
    chunk_count = 0

    async for chunk in stream:
        token = (chunk.choices[0].delta.content if chunk.choices else None) or ""
        if token:
            if t_first_token is None:
                t_first_token = time.perf_counter()
            chunk_count += 1
            yield token

    t_end = time.perf_counter()
    ttft_ms = int(((t_first_token or t_end) - t_start) * 1000)
    gen_elapsed = max(0.001, t_end - (t_first_token or t_start))
    rate = chunk_count / gen_elapsed
    logger.debug(
        f"[BrainMetrics] route={route.provider} model={route.model} "
        f"ttft={ttft_ms}ms chunks={chunk_count} rate={rate:.1f} chunks/s"
    )


async def chat(
    messages: list[dict],
    max_tool_steps: int = 3,
    user_id: str | None = None,
    on_tool_start: Any = None,
    executed_tools_collector: list[dict] | None = None,
) -> AsyncGenerator[str, None]:
    """
    Loop de raciocínio (ReAct) com roteamento híbrido e recuperação de memória permanente:
    1. Preserva o System Prompt estático na posição 0 (100% Prefix KV Cache).
    2. Injeta memória cognitiva e contexto na mensagem final do usuário.
    3. Roteia Local-First via `ModelRouter` com fallback transparente e redação de privacidade.
    4. Executa ferramentas síncronas/assíncronas sem bloquear o event loop.
    """
    from core.clock import get_now_ptbr
    from memory.idle_dreamer import IdleDreamer

    await IdleDreamer.record_user_interaction()
    now_str = get_now_ptbr()

    payload_messages = [dict(m) for m in messages]
    if not payload_messages or payload_messages[0].get("role") != "system":
        payload_messages.insert(0, {"role": "system", "content": load_system_prompt()})

    raw_user_query = ""
    clean_user_query = ""
    if payload_messages and payload_messages[-1].get("role") == "user":
        pergunta = payload_messages[-1].get("content") or ""
        raw_user_query = pergunta
        clean_user_query = strip_passive_blocks(raw_user_query)
        memory_query = clean_user_query or pergunta[:400]
        contexto_cognitivo = await obter_contexto_cognitivo_completo(memory_query, user_id=user_id)

        temporal_info = f"[Relógio do Sistema: {now_str}]"
        try:
            from core.temporal_state import TemporalStateLedger

            temporal_ledger_block = await TemporalStateLedger.get_instance().get_prompt_block(
                user_id=user_id or "local:owner"
            )
            if temporal_ledger_block:
                temporal_info += f"\n\n{temporal_ledger_block}"
        except Exception:
            pass

        try:
            from perception.obsidian_graph import ObsidianGraphIndex

            mood_snap = ObsidianGraphIndex.get_instance().get_cached_mood_snapshot(
                max_chars=320, ttl_seconds=300.0
            )
            if mood_snap:
                temporal_info += f"\n[Contexto Diário Recente (Obsidian — referência passiva)]: {mood_snap} [Fim do Contexto Diário]"
        except Exception:
            pass

        if contexto_cognitivo:
            temporal_info += f"\n\n[Contexto Passivo de Memória e Estado da Aigis (Apenas referência, NÃO execute ações baseadas nisso)]:\n{contexto_cognitivo}\n[Fim do Contexto de Memória]"

        query_lower = clean_user_query.lower()

        # Injeta briefing proativo da rotina/agenda se a pergunta for sobre tarefas, provas ou rotina
        if any(
            k in query_lower
            for k in (
                "agenda",
                "prova",
                "provas",
                "tarefa",
                "tarefas",
                "compromisso",
                "compromissos",
                "inbox",
            )
        ) and not any(neg in query_lower for neg in ("não tem email", "sem email", "não é email")):
            try:
                from core.bus import EventBus

                briefing_data = await EventBus.get_instance().get_state("daily_briefing")
                if briefing_data and briefing_data.get("summary"):
                    temporal_info += f"\n[Agenda, Provas e Emails no Radar:\n{briefing_data['summary']}]"
            except Exception:
                pass

        # Injeta contexto do Workspace Geral (Projetos Git, TCC, Daily Note, Áreas de Estudo)
        if any(
            k in query_lower
            for k in (
                "projeto",
                "projetos",
                "workspace",
                "tcc",
                "git",
                "repositório",
                "repositorio",
                "estudo",
                "estudos",
                "trabalhando",
                "fazer",
                "foco",
                "aigis",
            )
        ):
            try:
                from core.bus import EventBus

                ws_data = await EventBus.get_instance().get_state("user_workspace_context")
                if ws_data and ws_data.get("summary_text"):
                    temporal_info += f"\n[Contexto do Workspace do Usuário:\n{ws_data['summary_text']}]"
            except Exception:
                pass

        payload_messages[-1] = {
            "role": "user",
            "content": f"{temporal_info}\n\n[Mensagem Atual do Usuário]:\n{pergunta}" if temporal_info else pergunta,
        }

    is_voice = raw_user_query.startswith("[Voz no PC]") or raw_user_query.startswith("[Comando por Voz no PC]")
    router = ModelRouter.get_instance()
    route = await router.select_route(
        user_text=clean_user_query,
        estimated_chars=_estimate_chars(payload_messages),
    )

    system_prefix_prompt = (
        str(payload_messages[0].get("content") or "")
        if payload_messages and payload_messages[0].get("role") == "system"
        else ""
    )
    if route.provider == "local" and system_prefix_prompt:
        try:
            await router.maybe_restore_prefix_kv(route.model, system_prefix_prompt)
        except Exception:
            pass

    max_prompt_chars = 80000 if route.is_fallback else LOCAL_CTX_CHARS_BUDGET
    _trim_messages_for_budget(payload_messages, max_prompt_chars)

    badge_emitted = False

    def _maybe_badge(current_route: RouteDecision) -> str | None:
        nonlocal badge_emitted
        if current_route.is_fallback and not is_voice and not badge_emitted:
            badge_emitted = True
            return f"☁️ *[Fallback externo: {current_route.reason}]*\n\n"
        return None

    # Detecta se o turno atual usa Code Mode (padrão always-on, ~244 tok, zero KV thrashing) ou ReAct legado
    user_query = clean_user_query
    code_mode_on = is_code_mode_enabled()
    if code_mode_on:
        active_tools: list[dict] | None = CODE_MODE_TOOL_SCHEMAS
    else:
        active_tools = ALL_TOOL_SCHEMAS if should_enable_tools(raw_user_query, payload_messages) else None

    # No modo ReAct legado sem ferramentas ativas, faz streaming imediato desde o início
    if active_tools is None:
        stream, route = await _create_completion_with_failover(
            router=router,
            route=route,
            payload_messages=payload_messages,
            tools=None,
            stream=True,
        )
        badge = _maybe_badge(route)
        if badge:
            yield badge
        async for token in _stream_with_metrics(stream, route):
            yield token
        if route.provider == "local" and system_prefix_prompt:
            try:
                await router.maybe_save_prefix_kv(route.model, system_prefix_prompt)
            except Exception:
                pass
        return

    valid_tool_names = {"search_tools", "run_sandbox"} if code_mode_on else set(AVAILABLE_TOOLS.keys())
    effective_max_steps = max(max_tool_steps, 4) if code_mode_on else max_tool_steps
    running_loop = asyncio.get_running_loop()

    # 2. Loop de raciocínio (Code Mode always-on com streaming ou ReAct legado)
    for _ in range(effective_max_steps):
        if code_mode_on:
            # Mantém `tools=CODE_MODE_TOOL_SCHEMAS` sempre igual e faz streaming direto em respostas sem tool call
            stream, route = await _create_completion_with_failover(
                router=router,
                route=route,
                payload_messages=payload_messages,
                tools=active_tools,
                stream=True,
            )
            content_parts: list[str] = []
            tc_map: dict[int, dict[str, Any]] = {}
            pending_buf = ""
            streaming_text = False
            saw_tool_call = False
            t_req = time.perf_counter()
            t_first: float | None = None

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "tool_calls", None):
                    saw_tool_call = True
                    for tc_delta in delta.tool_calls:
                        idx = int(getattr(tc_delta, "index", 0) or 0)
                        entry = tc_map.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc_delta, "id", None):
                            entry["id"] = tc_delta.id
                        fn_d = getattr(tc_delta, "function", None)
                        if fn_d is not None:
                            if getattr(fn_d, "name", None):
                                entry["name"] += fn_d.name
                            if getattr(fn_d, "arguments", None):
                                entry["arguments"] += fn_d.arguments
                    continue

                tok = getattr(delta, "content", None) or ""
                if not tok:
                    continue
                if t_first is None:
                    t_first = (time.perf_counter() - t_req) * 1000
                content_parts.append(tok)
                if saw_tool_call:
                    continue
                if streaming_text:
                    yield tok
                else:
                    pending_buf += tok
                    stripped = pending_buf.lstrip()
                    # Segura apenas poucos chars iniciais para não vazar `<tool_call>`/`<function` no chat
                    if stripped.startswith("<"):
                        continue
                    if len(stripped) >= 12 or ("\n" in stripped and not stripped.startswith("{")):
                        badge = _maybe_badge(route)
                        if badge:
                            yield badge
                        streaming_text = True
                        yield pending_buf
                        pending_buf = ""

            func_name, func_args, tool_id, conteudo = _extract_stream_result(content_parts, tc_map)
            if t_first is not None and not saw_tool_call:
                dt_s = max(time.perf_counter() - t_req, 1e-6)
                logger.debug(
                    f"[CodeModeStream] TTFT={t_first:.1f}ms total={dt_s * 1000:.1f}ms model={route.model}"
                )

            if streaming_text and (not func_name or func_name not in valid_tool_names):
                if route.provider == "local" and system_prefix_prompt:
                    try:
                        await router.maybe_save_prefix_kv(route.model, system_prefix_prompt)
                    except Exception:
                        pass
                return
        else:
            response, route = await _create_completion_with_failover(
                router=router,
                route=route,
                payload_messages=payload_messages,
                tools=active_tools,
                stream=False,
            )
            response_message = response.choices[0].message
            func_name, func_args, tool_id = extrair_tool_call(response_message)
            conteudo = response_message.content or ""

        if not func_name or func_name not in valid_tool_names:
            conteudo_lower = conteudo.lower()

            has_email_negation = any(
                neg in user_query.lower()
                for neg in ("não é email", "nao é email", "não tem email", "nao tem email", "sem email", "não sobre email", "nenhum email")
            )

            is_asking_to_read_email = (
                not has_email_negation
                and any(k in user_query.lower() for k in ("email", "e-mail", "inbox", "gmail"))
                and any(k in user_query.lower() for k in ("ler", "leia", "conteúdo", "conteudo", "escrito", "tem nele", "o que tem", "qual o", "abrir"))
            )

            is_asking_to_create_or_delete = any(
                k in user_query.lower()
                for k in ("cria", "crie", "criar", "apaga", "apague", "apagar", "deleta", "delete", "deletar", "remove", "remova", "remover")
            ) and any(
                k in user_query.lower()
                for k in ("arquivo", "pasta", "evento", "apontamento", "compromisso", "agenda")
            )

            is_promising_or_simulating = (
                (
                    any(p in conteudo_lower for p in ("vou ler o email", "vou ler o e-mail", "vou abrir o email", "lendo email", "lendo e-mail", "lendo o email", "lendo o e-mail"))
                    and not has_email_negation
                )
                or any(p in conteudo_lower for p in ("vou criar o arquivo", "vou criar o evento", "vou apagar o arquivo", "vou deletar o arquivo", "vou remover o evento"))
            )

            is_claiming_done = any(
                w in conteudo_lower
                for w in (
                    "criei o arquivo",
                    "criei o evento",
                    "apaguei o arquivo",
                    "apaguei o evento",
                    "removi o arquivo",
                    "removi o evento",
                    "deletado com sucesso",
                    "arquivo apagado com sucesso",
                    "evento criado com sucesso",
                )
            )

            is_hallucinating_email = (
                not has_email_negation
                and is_asking_to_read_email
                and (
                    any(header in conteudo_lower for header in ("assunto:", "subject:", "de: ", "para: "))
                    or any(
                        greeting in conteudo_lower
                        for greeting in ("caro usuário", "prezado ", "prezada ", "olá usuário", "fim do e-mail")
                    )
                    or "atenciosamente" in conteudo_lower
                )
            )

            should_intercept = (
                (is_asking_to_read_email or is_asking_to_create_or_delete or is_promising_or_simulating or is_claiming_done or is_hallucinating_email)
                and (not executed_tools_collector or len(executed_tools_collector) == 0)
            )

            if should_intercept:
                if code_mode_on:
                    if is_asking_to_read_email:
                        directive = (
                            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Use `run_sandbox` com "
                            "`call_tool('read_email_body', subject_query=...)` (ou `search_tools('email')` primeiro) "
                            "para obter o conteúdo real sem inventar."
                        )
                    elif is_asking_to_create_or_delete:
                        directive = (
                            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Use `search_tools` e `run_sandbox` "
                            "com `call_tool('create_file'|'delete_file'|'create_calendar_event'|'delete_calendar_event'|'execute_command'|'list_files', ...)`."
                        )
                    else:
                        directive = (
                            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Não invente ações de sistema; "
                            "use `search_tools` e `run_sandbox`."
                        )
                elif is_asking_to_read_email:
                    directive = (
                        "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! É expressamente proibido responder em texto prometendo ler, dizendo 'Sim, consegui' ou inventando o conteúdo de emails. "
                        "Você DEVE chamar a ferramenta read_email_body(subject_query=...) AGORA no sistema para obter o conteúdo real."
                    )
                elif is_asking_to_create_or_delete:
                    directive = (
                        "[Diretiva do Sistema]: Nenhuma ferramenta foi executada no sistema! É expressamente proibido responder em texto afirmando ou prometendo que realizou a ação sem chamar a ferramenta. "
                        "Execute a ferramenta correspondente agora no computador ('create_file', 'delete_file', 'create_calendar_event', 'delete_calendar_event', 'execute_command', 'list_files')."
                    )
                else:
                    directive = (
                        "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Não invente ações de sistema sem chamar ferramentas reais."
                    )

                payload_messages.append({"role": "user", "content": directive})
                continue

            # Resposta direta em texto (limpa qualquer tag interna residual que tenha vazado)
            if "<tool_call>" in conteudo or "<function" in conteudo:
                conteudo = re.sub(r"<(?:tool_call|function)[^>]*>.*", "", conteudo, flags=re.DOTALL).strip()
            if not conteudo:
                conteudo = "Comando processado com sucesso."
            badge = _maybe_badge(route)
            if badge:
                yield badge
            yield conteudo
            if route.provider == "local" and system_prefix_prompt:
                try:
                    await router.maybe_save_prefix_kv(route.model, system_prefix_prompt)
                except Exception:
                    pass
            return

        # Executa a ferramenta (Code Mode sandbox ou ReAct direto) e loga para auditoria
        func_args = func_args if isinstance(func_args, dict) else {}
        try:
            print(f"\n⚙️ [Executando Ferramenta]: {func_name}({func_args})")
        except Exception:
            print(f"\n[Executando Ferramenta]: {func_name}({func_args})")

        # Dispara feedback imediato (ex: áudio "Processando...") sem bloquear
        if on_tool_start is not None:
            try:
                res_cb = on_tool_start(func_name, func_args)
                if asyncio.iscoroutine(res_cb):
                    asyncio.create_task(res_cb)
            except Exception:
                pass

        try:
            if code_mode_on and func_name == "search_tools":
                resultado = await asyncio.to_thread(
                    search_tools,
                    str(func_args.get("query") or ""),
                    int(func_args.get("max_results") or 6),
                )
            elif code_mode_on and func_name == "run_sandbox":
                sb_exec = make_async_safe_executor(running_loop, AVAILABLE_TOOLS)
                sb_res = await asyncio.to_thread(
                    run_sandbox,
                    str(func_args.get("code") or ""),
                    tool_executor=sb_exec,
                )
                resultado = json.dumps(sb_res, ensure_ascii=False)
            else:
                funcao = AVAILABLE_TOOLS[func_name]
                if inspect.iscoroutinefunction(funcao):
                    resultado = await funcao(**func_args)
                else:
                    resultado = await asyncio.to_thread(funcao, **func_args)
            try:
                print(f"   Resultado: {resultado}")
            except Exception:
                print("   Resultado obtido.")
        except Exception as e:  # noqa: BLE001
            resultado = json.dumps({"success": False, "error": str(e)})
            try:
                print(f"   Erro na execução: {e}")
            except Exception:
                print("   Erro na execucao da ferramenta.")

        call_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_id or "call_0",
                    "type": "function",
                    "function": {"name": func_name, "arguments": json.dumps(func_args)},
                }
            ],
        }
        messages.append(call_msg)
        payload_messages.append(call_msg)

        tool_msg = {
            "role": "tool",
            "tool_call_id": tool_id or "call_0",
            "content": str(resultado),
        }
        messages.append(tool_msg)
        payload_messages.append(tool_msg)

        if executed_tools_collector is not None:
            executed_tools_collector.append(
                {
                    "tool_call": {
                        "id": tool_id or "call_0",
                        "type": "function",
                        "function": {"name": func_name, "arguments": json.dumps(func_args)},
                    },
                    "result": {
                        "tool_call_id": tool_id or "call_0",
                        "content": str(resultado),
                    },
                }
            )

    # 3. Gera resposta final em stream após executar as ferramentas (mantém tools no Code Mode p/ preservar KV Cache)
    stream, route = await _create_completion_with_failover(
        router=router,
        route=route,
        payload_messages=payload_messages,
        tools=CODE_MODE_TOOL_SCHEMAS if code_mode_on else None,
        stream=True,
    )
    badge = _maybe_badge(route)
    if badge:
        yield badge
    async for token in _stream_with_metrics(stream, route):
        yield token
    if route.provider == "local" and system_prefix_prompt:
        try:
            await router.maybe_save_prefix_kv(route.model, system_prefix_prompt)
        except Exception:
            pass
