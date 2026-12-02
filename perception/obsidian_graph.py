"""Índice em Grafo do Obsidian & Diretório Próprio `Aigis Brain` (0% GPU).

Permite que a Aigis use o Obsidian Vault como segunda fonte estruturada sem
estourar o contexto do LLM:
1. Lê configuração persistida em `data/obsidian_config.json` (sem hardcodes);
2. Indexa notas, `[[wikilinks]]`, `#tags`, backlinks e Daily Notes (`YYYY-MM-DD (ddd)`);
3. Respeita lista configurável `exclude_paths` (ex.: `.obsidian`, `.env`, `secrets`);
4. Expõe busca sob demanda, vizinhança multi-salto no grafo (`get_neighborhood`),
   janelamento diário/semanal + snapshot compacto de humor (`<= 80 tokens`) e
   escrita confinada exclusivamente ao diretório `Aigis Brain` dentro do vault.
"""

from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "data" / "obsidian_config.json"
DEFAULT_VAULT_PATH = ""

DEFAULT_OBSIDIAN_CONFIG: dict[str, Any] = {
    "vault_path": DEFAULT_VAULT_PATH,
    "daily_notes_rel_path": "Daily Notes",
    "daily_notes_regex": r"^(\d{4}-\d{2}-\d{2})\s*\([^)]+\)$",
    "aigis_brain_rel_path": "Aigis Brain",
    "exclude_paths": [
        ".obsidian",
        ".trash",
        ".git",
        "node_modules",
        ".env",
        "secrets",
        "credenciais",
    ],
}

_WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_TAG_RE = re.compile(r"(?:^|\s)#([A-Za-zÀ-ÿ0-9_-]{2,})")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def load_obsidian_config(config_path: Path | None = None) -> dict[str, Any]:
    """Carrega configuração persistida do Obsidian (criando padrão caso ausente)."""
    cfg_path = config_path or Path(os.getenv("OBSIDIAN_CONFIG_PATH") or str(DEFAULT_CONFIG_PATH))
    cfg = dict(DEFAULT_OBSIDIAN_CONFIG)
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    else:
        env_vault = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
        if env_vault:
            cfg["vault_path"] = env_vault
        try:
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    if not str(cfg.get("vault_path") or "").strip():
        env_vault = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
        if env_vault:
            cfg["vault_path"] = env_vault
    return cfg


@dataclass
class ObsidianNoteNode:
    """Nó estruturado de uma nota Markdown no grafo do vault."""

    stem: str
    relative_path: str
    full_path: Path
    mtime: float
    frontmatter: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    daily_date: str | None = None
    snippet: str = ""


class ObsidianGraphIndex:
    """Índice em memória (0% GPU / <15 MB RAM) do grafo `[[wikilinks]]` do Obsidian."""

    _instance: "ObsidianGraphIndex | None" = None

    def __init__(
        self,
        vault_path: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.config = load_obsidian_config(config_path)
        raw_vault = vault_path if vault_path is not None else (self.config.get("vault_path") or "")
        raw_vault_str = str(raw_vault).strip()
        self.vault_path: Path | None = Path(raw_vault_str).expanduser() if raw_vault_str else None
        self.daily_notes_rel_path = str(self.config.get("daily_notes_rel_path") or "Daily Notes")
        self.daily_notes_regex = re.compile(
            str(self.config.get("daily_notes_regex") or DEFAULT_OBSIDIAN_CONFIG["daily_notes_regex"])
        )
        self.aigis_brain_rel_path = str(self.config.get("aigis_brain_rel_path") or "Aigis Brain")
        self.exclude_paths: list[str] = [
            str(p).strip().lower() for p in self.config.get("exclude_paths", []) if str(p).strip()
        ]

        self.nodes_by_rel: dict[str, ObsidianNoteNode] = {}
        self.stem_to_rels: dict[str, list[str]] = {}
        self.forward_links: dict[str, set[str]] = {}
        self.backlinks: dict[str, set[str]] = {}

    @classmethod
    def get_instance(cls) -> "ObsidianGraphIndex":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _is_excluded(self, md_path: Path) -> bool:
        if self.vault_path is not None:
            try:
                rel_parts = md_path.relative_to(self.vault_path).parts
            except ValueError:
                rel_parts = md_path.parts
        else:
            rel_parts = md_path.parts
        lowered_parts = [p.lower() for p in rel_parts]
        lowered_rel = "/".join(lowered_parts)
        for ex in self.exclude_paths:
            if ex in lowered_parts or ex in lowered_rel or md_path.name.lower().startswith(ex):
                return True
        return False

    @staticmethod
    def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
        match = _FRONTMATTER_RE.match(raw_text)
        if not match:
            return {}, raw_text
        fm_block = match.group(1)
        body = raw_text[match.end() :]
        parsed: dict[str, str] = {}
        for line in fm_block.splitlines():
            if ":" not in line or line.strip().startswith("#"):
                continue
            k, v = line.split(":", 1)
            parsed[k.strip().lower()] = v.strip().strip('"').strip("'")
        return parsed, body

    @staticmethod
    def _normalize_wikilink(raw_target: str) -> str:
        target = raw_target.split("|", 1)[0].split("#", 1)[0].strip()
        if "/" in target:
            target = target.rsplit("/", 1)[-1]
        if target.lower().endswith(".md"):
            target = target[:-3]
        return target.strip()

    def build_index(self) -> dict[str, Any]:
        """Varre o vault e constrói grafo direcionado (`forward_links` + `backlinks`) em memória."""
        self.nodes_by_rel.clear()
        self.stem_to_rels.clear()
        self.forward_links.clear()
        self.backlinks.clear()

        if self.vault_path is None or not self.vault_path.exists():
            return {"notes": 0, "edges": 0, "daily_notes": 0}

        daily_count = 0
        for md_path in sorted(self.vault_path.rglob("*.md")):
            if self._is_excluded(md_path):
                continue
            try:
                raw_text = md_path.read_text(encoding="utf-8", errors="replace")
                mtime = md_path.stat().st_mtime
            except OSError:
                continue

            rel_path = str(md_path.relative_to(self.vault_path))
            stem = md_path.stem
            frontmatter, body = self._parse_frontmatter(raw_text)

            links: list[str] = []
            seen_links: set[str] = set()
            for raw_link in _WIKILINK_RE.findall(raw_text):
                norm = self._normalize_wikilink(raw_link)
                if norm and norm.lower() not in seen_links:
                    seen_links.add(norm.lower())
                    links.append(norm)

            tags = sorted({t.lower() for t in _TAG_RE.findall(body)})

            daily_date: str | None = None
            rel_lower = rel_path.lower().replace("\\", "/")
            daily_prefix = self.daily_notes_rel_path.strip("/").lower()
            m_daily = self.daily_notes_regex.match(stem)
            if m_daily or (daily_prefix and rel_lower.startswith(f"{daily_prefix}/")):
                if m_daily:
                    daily_date = m_daily.group(1)
                else:
                    m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})", stem)
                    if m_iso:
                        daily_date = m_iso.group(1)
                if daily_date:
                    daily_count += 1

            node = ObsidianNoteNode(
                stem=stem,
                relative_path=rel_path,
                full_path=md_path,
                mtime=mtime,
                frontmatter=frontmatter,
                tags=tags,
                links=links,
                daily_date=daily_date,
                snippet=body.strip()[:400],
            )
            self.nodes_by_rel[rel_path] = node
            self.stem_to_rels.setdefault(stem.lower(), []).append(rel_path)

        edge_count = 0
        for rel_path, node in self.nodes_by_rel.items():
            targets: set[str] = set()
            for link_stem in node.links:
                for target_rel in self.stem_to_rels.get(link_stem.lower(), []):
                    if target_rel != rel_path:
                        targets.add(target_rel)
                        self.backlinks.setdefault(target_rel, set()).add(rel_path)
            self.forward_links[rel_path] = targets
            edge_count += len(targets)

        return {"notes": len(self.nodes_by_rel), "edges": edge_count, "daily_notes": daily_count}

    def _ensure_indexed(self) -> None:
        if not self.nodes_by_rel and self.vault_path is not None and self.vault_path.exists():
            self.build_index()

    def _resolve_note_rel(self, note_query: str) -> str | None:
        self._ensure_indexed()
        cleaned = (note_query or "").strip()
        if not cleaned:
            return None
        if cleaned in self.nodes_by_rel:
            return cleaned
        stem_key = self._normalize_wikilink(cleaned).lower()
        matches = self.stem_to_rels.get(stem_key)
        if matches:
            return matches[0]
        for rel, node in self.nodes_by_rel.items():
            if stem_key in node.stem.lower() or stem_key in rel.lower():
                return rel
        return None

    def search_notes(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Busca leve ranqueada por título, tags e corpo das notas."""
        self.build_index()
        q = (query or "").strip().lower()
        if not q:
            return []
        terms = [t for t in re.split(r"\s+", q) if t]
        scored: list[tuple[int, float, ObsidianNoteNode]] = []

        for node in self.nodes_by_rel.values():
            try:
                full_text = node.full_path.read_text(encoding="utf-8", errors="replace").lower()
            except OSError:
                continue
            score = 0
            if q in node.stem.lower():
                score += 10
            for t in terms:
                if t in node.stem.lower():
                    score += 5
                if any(t in tag for tag in node.tags):
                    score += 4
                if t in full_text:
                    score += 2
            if score > 0:
                scored.append((score, node.mtime, node))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        results: list[dict[str, Any]] = []
        for score, _mtime, node in scored[:max(1, limit)]:
            results.append(
                {
                    "stem": node.stem,
                    "relative_path": node.relative_path,
                    "score": score,
                    "tags": node.tags[:8],
                    "links": node.links[:10],
                    "backlinks": sorted(
                        self.nodes_by_rel[r].stem for r in self.backlinks.get(node.relative_path, set())
                    )[:10],
                    "snippet": node.snippet[:260],
                }
            )
        return results

    def get_neighborhood(self, note_stem: str, depth: int = 2, max_nodes: int = 12) -> dict[str, Any]:
        """Executa BFS sobre `[[wikilinks]]` + `backlinks` até `depth` saltos."""
        self.build_index()
        root_rel = self._resolve_note_rel(note_stem)
        if not root_rel:
            return {"found": False, "query": note_stem, "nodes": []}

        visited: set[str] = {root_rel}
        queue: deque[tuple[str, int]] = deque([(root_rel, 0)])
        neighborhood: list[dict[str, Any]] = []

        while queue and len(neighborhood) < max_nodes:
            curr_rel, hop = queue.popleft()
            node = self.nodes_by_rel[curr_rel]
            neighbors = sorted(
                self.forward_links.get(curr_rel, set()) | self.backlinks.get(curr_rel, set())
            )
            neighborhood.append(
                {
                    "hop": hop,
                    "stem": node.stem,
                    "relative_path": node.relative_path,
                    "tags": node.tags[:8],
                    "links": node.links[:12],
                    "snippet": node.snippet[:240],
                }
            )
            if hop < max(0, depth):
                for nxt in neighbors:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, hop + 1))

        root_node = self.nodes_by_rel[root_rel]
        try:
            full_content = root_node.full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            full_content = root_node.snippet

        return {
            "found": True,
            "root": {
                "stem": root_node.stem,
                "relative_path": root_node.relative_path,
                "frontmatter": root_node.frontmatter,
                "tags": root_node.tags,
                "links": root_node.links,
                "backlinks": sorted(
                    self.nodes_by_rel[r].stem for r in self.backlinks.get(root_rel, set())
                ),
                "content": full_content[:6000],
            },
            "neighborhood": neighborhood,
        }

    def get_daily_notes_window(self, days: int = 7) -> dict[str, list[dict[str, Any]]]:
        """Retorna janela diária (últimas 2) e semanal (`days`) ordenadas por `YYYY-MM-DD`."""
        self.build_index()
        daily_nodes = [n for n in self.nodes_by_rel.values() if n.daily_date]
        daily_nodes.sort(key=lambda n: n.daily_date or "")

        def _parse_daily(node: ObsidianNoteNode) -> dict[str, Any]:
            try:
                raw = node.full_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw = ""
            foco_m = re.search(r"## 🎯 Foco de Hoje[^\n]*\n(.*?)(?=\n##|\Z)", raw, re.DOTALL)
            tcc_m = re.search(r"## 🦅 Log TCC[^\n]*\n(.*?)(?=\n##|\Z)", raw, re.DOTALL)
            return {
                "file": node.full_path.name,
                "relative_path": node.relative_path,
                "date": node.daily_date or node.stem.split()[0],
                "humor": node.frontmatter.get("humor", ""),
                "energia": node.frontmatter.get("energia", ""),
                "foco": foco_m.group(1).strip() if foco_m else "",
                "log_tcc": tcc_m.group(1).strip() if tcc_m else "",
                "snippet": node.snippet[:300],
            }

        parsed = [_parse_daily(n) for n in daily_nodes[-max(1, days) :]]
        return {
            "daily": parsed[-2:],
            "weekly": parsed,
        }

    def compile_mood_snapshot(self, max_chars: int = 320) -> str:
        """Compila resumo compacto (<= 80 tokens) do mood/energia recente sem inflar o prompt."""
        win = self.get_daily_notes_window(days=7)
        weekly = win["weekly"]
        if not weekly:
            return ""

        latest = weekly[-1]
        parts: list[str] = [f"Daily({latest['date']}):"]
        if latest["humor"]:
            parts.append(f"humor={latest['humor']}")
        if latest["energia"]:
            parts.append(f"energia={latest['energia']}")
        if latest["foco"]:
            focus_line = " ".join(latest["foco"].splitlines())[:110]
            parts.append(f"foco={focus_line}")

        weekly_moods = [
            f"{d['date'][-5:]}:{d['humor']}" for d in weekly[:-1] if d.get("humor")
        ][-3:]
        if weekly_moods:
            parts.append("semana=[" + ", ".join(weekly_moods) + "]")

        text = " | ".join(parts)
        return text[: max(40, max_chars - 3)].rstrip() + "..." if len(text) > max_chars else text

    def write_aigis_brain_note(
        self,
        rel_name: str,
        title: str,
        body: str,
        links: list[str] | None = None,
        source_notes: list[str] | None = None,
    ) -> Path:
        """Grava nota organizada pela Aigis estritamente confinada em `{vault}/{aigis_brain_rel_path}`."""
        if self.vault_path is None:
            raise ValueError("OBSIDIAN_VAULT_PATH não configurado em .env ou data/obsidian_config.json.")
        brain_dir = (self.vault_path / self.aigis_brain_rel_path).resolve()
        brain_dir.mkdir(parents=True, exist_ok=True)

        clean_name = (rel_name or title or "nota_aigis").strip().lstrip("/\\")
        if not clean_name.lower().endswith(".md"):
            clean_name += ".md"
        target_path = (brain_dir / clean_name).resolve()

        if not target_path.is_relative_to(brain_dir):
            raise ValueError(f"Caminho fora do diretório Aigis Brain bloqueado: {rel_name}")

        target_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        src_list = json.dumps(source_notes or [], ensure_ascii=False)
        links_section = ""
        if links:
            formatted = "\n".join(
                f"- [[{self._normalize_wikilink(lk)}]]" for lk in links if self._normalize_wikilink(lk)
            )
            if formatted:
                links_section = f"\n\n## Conexões\n{formatted}\n"

        doc = (
            "---\n"
            "source: aigis_brain\n"
            "validated: false\n"
            f"updated_at: {now_iso}\n"
            f"source_notes: {src_list}\n"
            "---\n\n"
            f"# {title.strip()}\n\n"
            f"{body.strip()}"
            f"{links_section}\n"
        )
        target_path.write_text(doc, encoding="utf-8")
        return target_path
