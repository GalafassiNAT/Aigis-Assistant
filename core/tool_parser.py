"""Parsing de chamadas de ferramenta, roteamento legado ReAct e guardrail anti-alucinação."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from core.prompt_builder import strip_passive_blocks
from tools.system import AVAILABLE_TOOLS


def should_enable_tools(user_text: str, conversation_messages: list[dict] | None = None) -> bool:
    """Roteador rápido usado apenas no modo legado ReAct (`AIGIS_CODE_MODE=false`)."""
    clean_text = strip_passive_blocks(user_text)
    if not clean_text:
        return False

    texto = clean_text.lower()

    explicit_no_tool = (
        r"\bn[aã]o tem (nenhum )?(email|e-mail|arquivo|evento|compromisso)\b",
        r"\bn[aã]o [eé] (sobre )?(email|e-mail|arquivo|evento)\b",
        r"\bsem (email|e-mail|arquivo|evento)\b",
        r"\bquero (apenas|s[oó]) (sua )?(opini[aã]o|plano|ideia|ajuda|conversa)\b",
        r"\bs[oó] estou pontuando\b",
        r"\bapenas conversando\b",
        r"\bvoc[eê] acha que\b",
        r"\bo que voc[eê] acha\b",
        r"\bqual (a|sua) opini[aã]o\b",
    )
    if any(re.search(p, texto) for p in explicit_no_tool):
        return False

    action_patterns = (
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
    )
    if any(re.search(p, texto) for p in action_patterns):
        return True

    if conversation_messages and len(clean_text.split()) <= 6:
        non_system_msgs = [m for m in conversation_messages if m.get("role") != "system"]
        recent_text = " ".join(
            strip_passive_blocks(str(m.get("content", ""))).lower()
            for m in non_system_msgs[-4:]
        )
        if any(
            k in recent_text
            for k in ("email", "e-mail", "gmail", "inbox", "arquivo", "pasta", "agenda", "evento", "apontamento")
        ):
            return True

    return False


def extrair_tool_call(message: Any) -> tuple[str | None, dict | None, str | None]:
    """Extrai chamadas de ferramenta em formato OpenAI, XML, JSON, Python ou bloco shell."""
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

    for func in AVAILABLE_TOOLS:
        m_func = re.search(rf"\b{func}\s*\((.*?)\)", content, re.DOTALL)
        if m_func:
            raw_args = m_func.group(1).strip()
            args: dict[str, Any] = {}
            m_list = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(\[.*?\])", raw_args, re.DOTALL)
            if m_list:
                try:
                    args[m_list.group(1)] = json.loads(m_list.group(2))
                except Exception:  # noqa: BLE001
                    try:
                        args[m_list.group(1)] = ast.literal_eval(m_list.group(2))
                    except Exception:  # noqa: BLE001
                        pass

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

    m_cmd_block = re.search(
        r"```(?:powershell|pwsh|cmd|bash|sh)?\r?\n(.*?)\r?\n```", content, re.DOTALL
    )
    if m_cmd_block:
        cmd_text = m_cmd_block.group(1).strip()
        if any(
            cmd_text.startswith(k) or f" {k}" in cmd_text
            for k in ("Set-Content", "New-Item", "Get-", "echo", "cat", "dir", "mkdir")
        ):
            return "execute_command", {"command": cmd_text}, "call_block_0"

    return None, None, None


def extract_stream_result(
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


def evaluate_hallucination_guard(
    user_query: str,
    assistant_content: str,
    executed_tools_count: int,
    code_mode_on: bool,
) -> str | None:
    """Detecta promessas vazias ou alucinação de email/ação sem execução real de ferramenta."""
    if executed_tools_count > 0:
        return None

    q_lower = (user_query or "").lower()
    c_lower = (assistant_content or "").lower()

    has_email_negation = any(
        neg in q_lower
        for neg in ("não é email", "nao é email", "não tem email", "nao tem email", "sem email", "não sobre email", "nenhum email")
    )
    is_asking_to_read_email = (
        not has_email_negation
        and any(k in q_lower for k in ("email", "e-mail", "inbox", "gmail"))
        and any(k in q_lower for k in ("ler", "leia", "conteúdo", "conteudo", "escrito", "tem nele", "o que tem", "qual o", "abrir"))
    )
    is_asking_to_create_or_delete = any(
        k in q_lower
        for k in ("cria", "crie", "criar", "apaga", "apague", "apagar", "deleta", "delete", "deletar", "remove", "remova", "remover")
    ) and any(
        k in q_lower
        for k in ("arquivo", "pasta", "evento", "apontamento", "compromisso", "agenda")
    )
    is_promising_or_simulating = (
        any(p in c_lower for p in ("vou ler o email", "vou ler o e-mail", "vou abrir o email", "lendo email", "lendo e-mail", "lendo o email", "lendo o e-mail"))
        and not has_email_negation
    ) or any(p in c_lower for p in ("vou criar o arquivo", "vou criar o evento", "vou apagar o arquivo", "vou deletar o arquivo", "vou remover o evento"))
    is_claiming_done = any(
        w in c_lower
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
            any(header in c_lower for header in ("assunto:", "subject:", "de: ", "para: "))
            or any(g in c_lower for g in ("caro usuário", "prezado ", "prezada ", "olá usuário", "fim do e-mail"))
            or "atenciosamente" in c_lower
        )
    )

    has_url = bool(re.search(r"https?://\S+", q_lower))
    has_raw_call_tool = "call_tool(" in c_lower
    has_fake_template = bool(
        re.search(r"\[(?:informaç|informac|lista de|links para|detalhes sobre|inserir)", c_lower)
    )
    is_claiming_scrape_or_tool = any(
        p in c_lower
        for p in (
            "estou usando minhas ferramentas",
            "estou agendando a extração",
            "realizando o scraping",
            "realizo o scraping",
            "vou realizar o scraping",
            "vou extrair",
        )
    )
    if (
        not (
            is_asking_to_read_email
            or is_asking_to_create_or_delete
            or is_promising_or_simulating
            or is_claiming_done
            or is_hallucinating_email
            or has_raw_call_tool
            or has_fake_template
            or (has_url and is_claiming_scrape_or_tool)
        )
    ):
        return None

    if code_mode_on:
        if has_raw_call_tool:
            return (
                "[Diretiva do Sistema]: Você imprimiu `call_tool(...)` como texto em vez de executar! "
                "Não mostre o bloco de código para o usuário — chame a ferramenta `run_sandbox` agora com esse código."
            )
        if has_url or has_fake_template or is_claiming_scrape_or_tool:
            return (
                "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Não invente dados nem templates. "
                "Use `run_sandbox` com `call_tool('fetch_url', url=...)` (ou `search_tools('url')`) agora; "
                "se a página retornar erro/bloqueio (HTTP 403/999/login), informe com franqueza."
            )
        if is_asking_to_read_email:
            return (
                "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Use `run_sandbox` com "
                "`call_tool('read_email_body', subject_query=...)` (ou `search_tools('email')` primeiro) "
                "para obter o conteúdo real sem inventar."
            )
        if is_asking_to_create_or_delete:
            return (
                "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Use `search_tools` e `run_sandbox` "
                "com `call_tool('create_file'|'delete_file'|'create_calendar_event'|'delete_calendar_event'|'execute_command'|'list_files', ...)`."
            )
        return (
            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Não invente ações de sistema; "
            "use `search_tools` e `run_sandbox`."
        )

    if is_asking_to_read_email:
        return (
            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! É expressamente proibido responder em texto prometendo ler, dizendo 'Sim, consegui' ou inventando o conteúdo de emails. "
            "Você DEVE chamar a ferramenta read_email_body(subject_query=...) AGORA no sistema para obter o conteúdo real."
        )
    if is_asking_to_create_or_delete:
        return (
            "[Diretiva do Sistema]: Nenhuma ferramenta foi executada no sistema! É expressamente proibido responder em texto afirmando ou prometendo que realizou a ação sem chamar a ferramenta. "
            "Execute a ferramenta correspondente agora no computador ('create_file', 'delete_file', 'create_calendar_event', 'delete_calendar_event', 'execute_command', 'list_files')."
        )
    return (
        "[Diretiva do Sistema]: Nenhuma ferramenta foi executada! Não invente ações de sistema sem chamar ferramentas reais."
    )
