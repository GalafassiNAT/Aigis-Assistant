"""Ferramentas de busca web, memória permanente, ledger temporal, atividade e workspace."""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse

import httpx


def web_search(query: str, max_results: int = 4) -> str:
    """Realiza busca na web em tempo real e retorna títulos, URLs e snippets resumidos."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://html.duckduckgo.com/html/", params={"q": query}, headers=headers
            )
            if resp.status_code != 200:
                return json.dumps(
                    {"success": False, "error": f"HTTP {resp.status_code} na busca web."},
                    ensure_ascii=False,
                )

            links = re.findall(
                r'<a class="result__snippet[^"]*"[^>]*>(.*?)</a>', resp.text, re.DOTALL
            )
            urls = re.findall(r'<a class="result__url"[^>]*href="([^"]+)"', resp.text)

            resultados = []
            for u, s in list(zip(urls, links, strict=False))[:max_results]:
                real_url = u.strip()
                if "uddg=" in real_url:
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(real_url).query)
                    if "uddg" in parsed:
                        real_url = parsed["uddg"][0]
                elif real_url.startswith("//"):
                    real_url = "https:" + real_url

                clean_snippet = re.sub(r"<[^>]+>", "", s).strip()
                resultados.append({"url": real_url, "snippet": clean_snippet})

            if not resultados:
                return json.dumps(
                    {
                        "success": True,
                        "results": [],
                        "message": "Nenhum resultado encontrado para a busca.",
                    },
                    ensure_ascii=False,
                )
            return json.dumps({"success": True, "results": resultados}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def fetch_url(url: str, max_chars: int = 5000) -> str:
    """Baixa o conteúdo textual de uma URL para leitura e síntese pelo assistente."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code != 200:
                return json.dumps(
                    {"success": False, "error": f"Erro HTTP {resp.status_code} ao acessar a URL."},
                    ensure_ascii=False,
                )
            # Prioriza extração limpa de artigo via trafilatura (corta menus/ads HTML)
            text = ""
            try:
                import trafilatura

                text = (trafilatura.extract(resp.text, include_comments=False) or "").strip()
            except Exception:  # noqa: BLE001
                text = ""
            if not text:
                html = re.sub(r"<script.*?</script>", "", resp.text, flags=re.DOTALL | re.IGNORECASE)
                html = re.sub(r"<style.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
                text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()
            return json.dumps(
                {
                    "success": True,
                    "url": url,
                    "content": text[:max_chars],
                    "truncated": len(text) > max_chars,
                },
                ensure_ascii=False,
            )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def remember_facts(facts: list[dict] | dict | None = None, **kwargs) -> str:
    """Grava fatos permanentes no Grafo bi-temporal e na memória vetorial do PostgreSQL."""
    try:
        from core.context import get_local_user
        from memory.embeddings import get_embedding
        from memory.storage import MemoryStorage

        storage = MemoryStorage()
        user = get_local_user()

        lista_fatos = []
        if isinstance(facts, list):
            lista_fatos = facts
        elif isinstance(facts, dict):
            lista_fatos = [facts]
        elif kwargs.get("subject") and kwargs.get("predicate"):
            lista_fatos = [
                {
                    "subject": kwargs["subject"],
                    "predicate": kwargs["predicate"],
                    "object": kwargs.get("object", ""),
                }
            ]

        if not lista_fatos:
            return json.dumps(
                {"success": False, "error": "Nenhum fato válido fornecido."}, ensure_ascii=False
            )

        from core.secret_guard import redact_secrets

        gravados = []
        bloqueados = 0
        for f in lista_fatos:
            subj = str(f.get("subject", "")).strip()
            pred = str(f.get("predicate", "")).strip()
            obj = redact_secrets(str(f.get("object", "")).strip())
            if not subj or not pred:
                continue
            if "[REDACTED_SECRET]" in obj or pred.lower().replace(" ", "_") in {
                "senha", "token", "credencial", "api_key", "secret", "password"
            }:
                bloqueados += 1
                continue

            storage._sync_add_triplet(subj, pred, obj, user_id=user.user_id)
            frase = f"{subj} {pred} {obj}"
            vec = get_embedding(frase)
            storage._sync_add_memory(
                frase,
                embedding=vec,
                metadata={"source": "remember_facts", "subject": subj},
                user_id=user.user_id,
            )
            gravados.append(f"[{subj}] -> [{pred}] -> [{obj}]")

        return json.dumps(
            {
                "success": True,
                "message": f"{len(gravados)} fatos gravados com sucesso para {user.name}: "
                + ", ".join(gravados),
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


async def manage_task_ledger(
    action: str,
    title: str = "",
    status: str = "",
    category: str = "geral",
    project: str = "",
    notes: str = "",
    task_id: int = 0,
) -> str:
    """Gerencia o plano/backlog contínuo (Passado/Presente/Futuro) da Aigis no `task_ledger`."""
    from core.temporal_state import TemporalStateLedger
    from memory.storage import MemoryStorage

    storage = MemoryStorage()
    act = (action or "").strip().lower()

    if act == "list":
        items = await storage.list_tasks(status=status.strip().lower() or None, limit=15)
        return json.dumps(
            {
                "success": True,
                "count": len(items),
                "tasks": [
                    {
                        "id": t.id,
                        "title": t.title,
                        "status": t.status,
                        "category": t.category,
                        "project": t.project,
                        "notes": t.notes,
                    }
                    for t in items
                ],
            },
            ensure_ascii=False,
        )

    if act == "add":
        if not title.strip():
            return json.dumps({"success": False, "error": "Título obrigatório para 'add'."}, ensure_ascii=False)
        new_id = await storage.add_or_update_task(
            title=title,
            status=status or "todo",
            category=category or "geral",
            project=project or "",
            notes=notes or "",
        )
        TemporalStateLedger.get_instance().invalidate_cache()
        return json.dumps({"success": True, "id": new_id, "title": title, "status": status or "todo"}, ensure_ascii=False)

    status_map = {"start": "in_progress", "complete": "done", "defer": "deferred"}
    if act in status_map:
        res = await storage.update_task_status(
            task_id=task_id or None,
            title_query=title or None,
            status=status_map[act],
            notes=notes or None,
        )
        if not res.get("success") and act == "start" and title.strip():
            new_id = await storage.add_or_update_task(
                title=title,
                status="in_progress",
                category=category or "geral",
                project=project or "",
                notes=notes or "",
            )
            res = {"success": True, "id": new_id, "title": title, "status": "in_progress"}
        if res.get("success"):
            TemporalStateLedger.get_instance().invalidate_cache()
        return json.dumps(res, ensure_ascii=False)

    return json.dumps(
        {"success": False, "error": f"Ação inválida '{action}'. Use: add, start, complete, defer ou list."},
        ensure_ascii=False,
    )


async def get_activity_report(days: int = 1) -> str:
    """Retorna tempo consolidado por categoria/projeto (desktop e mobile) nos últimos N dias."""
    from memory.storage import MemoryStorage

    summary = await MemoryStorage().get_activity_summary(days=days)
    return json.dumps({"success": True, **summary}, ensure_ascii=False)


async def get_workspace_snapshot() -> str:
    """Retorna o snapshot atual de projetos Git, Daily Note mais recente e tópicos/hubs do Obsidian."""
    try:
        from core.bus import EventBus
        from core.workspace_hub import WorkspaceHub

        cached = await EventBus.get_instance().get_state("user_workspace_context")
        if isinstance(cached, dict) and cached.get("summary_text"):
            return json.dumps({"success": True, **cached}, ensure_ascii=False)
        snap = await asyncio.to_thread(WorkspaceHub().build_workspace_snapshot)
        return json.dumps({"success": True, **snap}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


async def search_memory(query: str) -> str:
    """Consulta memória híbrida (`pgvector` + `tsvector` OR + grafo com aliases + recência)."""
    try:
        from core.context import get_local_user
        from memory.embeddings import get_embedding
        from memory.ontology import IDENTITY_ALIAS_PREDICATES
        from memory.rag_retriever import retrieve_hybrid_context
        from memory.storage import MemoryStorage

        storage = MemoryStorage()
        uid = get_local_user().user_id
        ctx = await retrieve_hybrid_context(
            query=query,
            storage=storage,
            user_id=uid,
            embedding_fn=get_embedding,
            limit_memories=5,
            limit_triplets=10,
        )
        # Se a busca não trouxe arestas do grafo, inclui arestas ativas de identidade da ontologia
        if "[Memória: grafo" not in ctx:
            all_t = await storage.get_all_triplets(user_id=uid)
            id_lines = [
                f"- [Memória: grafo | identidade] {t.subject} -> {t.predicate} -> {t.object}"
                for t in all_t
                if getattr(t, "valid_to", None) is None
                and str(getattr(t, "predicate", "")) in IDENTITY_ALIAS_PREDICATES
            ]
            if id_lines:
                header = "\n\n# Contexto Relevante da Memória Permanente:\n" if not ctx.strip() else "\n"
                ctx = ctx.rstrip() + header + "\n".join(id_lines)
        return json.dumps(
            {
                "success": True,
                "found": bool(ctx.strip()),
                "query": query,
                "results": ctx.strip(),
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def read_dream_journal(limit: int = 5) -> str:
    """Lê as últimas reflexões/curiosidades salvas pelo IdleDreamer em `dream_journal.jsonl`."""
    from pathlib import Path

    journal = Path("data/reflections/dream_journal.jsonl")
    if not journal.exists():
        return json.dumps({"success": True, "entries": [], "message": "Nenhuma reflexão registrada ainda."}, ensure_ascii=False)
    try:
        lines = [ln for ln in journal.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cap = max(1, min(int(limit or 5), 20))
        entries = [json.loads(ln) for ln in lines[-cap:]]
        return json.dumps({"success": True, "count": len(entries), "entries": entries}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Realiza uma pesquisa em tempo real na web para buscar informações recentes, documentações, novidades ou resolver dúvidas técnicas.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Termo de busca a ser pesquisado na internet."}
            },
            "required": ["query"],
        },
    },
}

FETCH_URL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": "Acessa uma página web a partir de sua URL e extrai o texto para leitura e análise de documentações ou artigos.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Endereço URL completo da página web (ex: 'https://exemplo.com/doc')."}
            },
            "required": ["url"],
        },
    },
}

REMEMBER_FACTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "remember_facts",
        "description": "Grava um ou múltiplos fatos permanentes sobre o usuário, preferências ou projetos no banco de memória.",
        "parameters": {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "description": "Lista de fatos a serem gravados.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string", "description": "Sujeito (ex: 'Usuário', 'Aigis', 'ProjetoX')"},
                            "predicate": {"type": "string", "description": "Relação (ex: 'desenvolve', 'usa', 'eh_um')"},
                            "object": {"type": "string", "description": "Objeto ou detalhe (ex: 'Rust', 'World Model', 'C++')"},
                        },
                        "required": ["subject", "predicate", "object"],
                    },
                }
            },
            "required": ["facts"],
        },
    },
}

MANAGE_TASK_LEDGER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "manage_task_ledger",
        "description": "Gerencia tarefas e planos acordados (Passado/Presente/Futuro) no livro-razão temporal (`add`, `start`, `complete`, `defer`, `list`).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "start", "complete", "defer", "list"],
                    "description": "Operação desejada no ledger de tarefas.",
                },
                "title": {"type": "string", "description": "Título ou trecho do título da tarefa."},
                "status": {"type": "string", "description": "Filtro opcional em `list` ou status inicial em `add` (`todo`, `in_progress`, `done`, `deferred`)."},
                "category": {"type": "string", "description": "Categoria (ex: desenvolvimento, estudo, habito, geral)."},
                "project": {"type": "string", "description": "Nome do projeto relacionado (opcional)."},
                "notes": {"type": "string", "description": "Notas contextuais adicionais (opcional)."},
                "task_id": {"type": "integer", "description": "ID numérico exato da tarefa (opcional)."},
            },
            "required": ["action"],
        },
    },
}

GET_ACTIVITY_REPORT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_activity_report",
        "description": "Consulta o relatório consolidado de tempo gasto por categoria e projeto (desenvolvimento, estudo, hábito, lazer) nos últimos N dias.",
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Quantidade de dias retroativos (padrão: 1 = hoje)."},
            },
        },
    },
}

GET_WORKSPACE_SNAPSHOT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_workspace_snapshot",
        "description": (
            "Consulta o snapshot atual do workspace do usuário: repositórios Git ativos, "
            "última Daily Note e tópicos/hubs descobertos no grafo do Obsidian."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

SEARCH_MEMORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": "Busca fatos, aliases de identidade e memórias antigas no banco permanente antes de dizer que não sabe.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Termo ou pergunta para pesquisar na memória permanente."}
            },
            "required": ["query"],
        },
    },
}

READ_DREAM_JOURNAL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_dream_journal",
        "description": "Lê as últimas reflexões, curiosidades e notas exploradas pelo IdleDreamer durante a madrugada/ociosidade.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Quantidade de entradas recentes (padrão: 5)."}
            },
            "required": [],
        },
    },
}
