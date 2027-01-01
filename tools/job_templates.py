"""Gerador modular de rascunhos/templates de candidatura (human-in-the-loop).

Cruza dados de uma vaga (vindos do Gmail ou colados pelo usuário) apenas com fatos
confirmados no grafo de memória do dono, deixando lacunas explícitas `[PREENCHER]`
para evitar invenção de empresas, datas ou experiências.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from memory.storage import MemoryStorage
from perception.obsidian_graph import ObsidianGraphIndex


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return cleaned[:60] or "vaga"


def _collect_verified_owner_facts(user_id: str = "local:owner") -> tuple[str, list[str]]:
    """Retorna `(nome_preferido, lista_de_fatos_ativos)` sem inventar dados."""
    storage = MemoryStorage()
    triplets = storage._sync_get_all_triplets(user_id=user_id, include_expired=False)
    display_name = ""
    facts: list[str] = []
    for t in triplets:
        subj = str(t.subject).strip()
        pred = str(t.predicate).strip()
        obj = str(t.object).strip()
        if pred == "eh_apelido_de" and obj and not display_name:
            display_name = obj
        if subj in {"local:owner", "Usuário"} and pred in {"estuda", "usa", "trabalha_em", "domina", "foca_em"}:
            facts.append(f"{pred.replace('_', ' ')}: {obj}")
    return display_name or "[PREENCHER: Seu Nome Completo]", facts[:12]


def _render_template_md(
    job_title: str,
    company: str,
    job_summary: str,
    display_name: str,
    verified_facts: list[str],
) -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")  # noqa: UP017
    comp_label = company.strip() or "[PREENCHER: Empresa]"
    facts_block = (
        "\n".join(f"- {f}" for f in verified_facts)
        if verified_facts
        else "- [PREENCHER: Principais projetos, linguagens e tecnologias confirmadas]"
    )
    summary_block = job_summary.strip() or "[PREENCHER: Cole aqui requisitos e descrição da vaga]"

    return (
        f"---\n"
        f"tipo: template_candidatura\n"
        f"status: rascunho_revisao_humana\n"
        f"data: {today}\n"
        f"empresa: \"{comp_label}\"\n"
        f"vaga: \"{job_title.strip()}\"\n"
        f"---\n\n"
        f"# Rascunho de Candidatura — {job_title.strip()}\n\n"
        f"**Empresa:** {comp_label}  \n"
        f"**Candidato(a):** {display_name}\n\n"
        f"## Resumo da Vaga\n"
        f"{summary_block}\n\n"
        f"## Pontos Verificados na Memória Local\n"
        f"{facts_block}\n\n"
        f"## Mensagem Base (Revisar antes de enviar)\n\n"
        f"Olá, equipe da {comp_label},\n\n"
        f"Tenho interesse na oportunidade **{job_title.strip()}**. "
        f"[PREENCHER: 1 frase ligando um requisito real da vaga a um projeto seu.]\n\n"
        f"Atenciosamente,  \n"
        f"{display_name}\n\n"
        f"## Checklist Pré-Envio\n"
        f"- [ ] Confirmar datas, experiências e links (GitHub/LinkedIn/Portfólio)\n"
        f"- [ ] Adaptar a frase de abertura aos requisitos exatos da vaga\n"
        f"- [ ] Revisar idioma (PT/EN) e enviar manualmente\n"
    )


def draft_job_application_template(
    job_title: str,
    company: str = "",
    job_summary: str = "",
    save_to_obsidian: bool = True,
) -> str:
    """Cria template Markdown de candidatura usando apenas fatos confirmados (sem auto-apply)."""
    title = (job_title or "").strip()
    if not title:
        return json.dumps({"success": False, "error": "Informe 'job_title'."}, ensure_ascii=False)

    try:
        display_name, verified_facts = _collect_verified_owner_facts()
    except Exception:  # noqa: BLE001
        display_name, verified_facts = "[PREENCHER: Seu Nome Completo]", []

    markdown = _render_template_md(title, company, job_summary, display_name, verified_facts)
    result: dict[str, Any] = {
        "success": True,
        "job_title": title,
        "company": company.strip() or None,
        "verified_facts_count": len(verified_facts),
        "saved_path": None,
        "preview": markdown[:1200],
    }

    if save_to_obsidian:
        try:
            graph = ObsidianGraphIndex()
            date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")  # noqa: UP017
            rel_name = f"Vagas/{date_tag}-{_slugify(f'{company}-{title}')}.md"
            saved = graph.write_aigis_brain_note(
                title=f"Rascunho — {title}",
                content=markdown,
                rel_path=rel_name,
            )
            result["saved_path"] = saved.get("path") if isinstance(saved, dict) else str(saved)
        except Exception as obs_err:  # noqa: BLE001
            result["obsidian_warning"] = str(obs_err)

    return json.dumps(result, ensure_ascii=False)


DRAFT_JOB_APPLICATION_TEMPLATE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "draft_job_application_template",
        "description": (
            "Gera um rascunho/template Markdown de candidatura de vaga (human-in-the-loop, sem auto-apply), "
            "cruzando os dados da vaga apenas com fatos confirmados na memória local e deixando lacunas "
            "[PREENCHER]. Opcionalmente salva em Aigis-Space/Vagas/ no Obsidian."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "job_title": {"type": "string", "description": "Título da vaga."},
                "company": {"type": "string", "description": "Nome da empresa (opcional)."},
                "job_summary": {"type": "string", "description": "Descrição ou requisitos extraídos do email/vaga."},
                "save_to_obsidian": {"type": "boolean", "description": "Se true (padrão), salva no espaço da Aigis no Obsidian."},
            },
            "required": ["job_title"],
        },
    },
}
