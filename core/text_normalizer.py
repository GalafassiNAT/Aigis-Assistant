"""Normalização fonética e semiótica para síntese de voz (0% GPU / Python puro).

Separa regras determinísticas (números e soletramento algorítmico de siglas em PT-BR)
de léxicos declarativos externos (`config/pronunciation_ptbr.json` + overrides opcionais
em `data/pronunciation_overrides.json`), preservando ortografia PT-BR compatível com F5-TTS/Piper/Edge-TTS.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEXICON_PATH = ROOT / "config" / "pronunciation_ptbr.json"
DEFAULT_OVERRIDES_PATH = Path(
    os.getenv("AIGIS_PRONUNCIATION_OVERRIDES_PATH", "data/pronunciation_overrides.json")
)

_UNIDADES = (
    "zero",
    "um",
    "dois",
    "três",
    "quatro",
    "cinco",
    "seis",
    "sete",
    "oito",
    "nove",
    "dez",
    "onze",
    "doze",
    "treze",
    "quatorze",
    "quinze",
    "dezesseis",
    "dezessete",
    "dezoito",
    "dezenove",
)

_DEZENAS = (
    "",
    "",
    "vinte",
    "trinta",
    "quarenta",
    "cinquenta",
    "sessenta",
    "setenta",
    "oitenta",
    "noventa",
)

_CENTENAS = (
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
)

_LETTER_PTBR: dict[str, str] = {
    "A": "á",
    "B": "bê",
    "C": "cê",
    "D": "dê",
    "E": "é",
    "F": "éfe",
    "G": "gê",
    "H": "agá",
    "I": "í",
    "J": "jota",
    "K": "cá",
    "L": "éle",
    "M": "ême",
    "N": "êne",
    "O": "ó",
    "P": "pê",
    "Q": "quê",
    "R": "érre",
    "S": "esse",
    "T": "tê",
    "U": "u",
    "V": "vê",
    "W": "dáblio",
    "X": "xis",
    "Y": "ípsilon",
    "Z": "zê",
}

_PTBR_UPPERCASE_STOPLIST: frozenset[str] = frozenset(
    {
        "DE",
        "DA",
        "DO",
        "EM",
        "NO",
        "NA",
        "UM",
        "OS",
        "AS",
        "OU",
        "SE",
        "EU",
        "TU",
        "OI",
        "SIM",
        "NAO",
        "POR",
        "COM",
        "SEM",
        "QUE",
        "MAS",
        "PARA",
        "ELE",
        "ELA",
        "SER",
        "TER",
        "VER",
        "FIM",
        "DIA",
        "ANO",
        "BEM",
        "MAL",
        "FOI",
        "VAI",
        "TEM",
        "SAO",
        "UMA",
        "UNS",
        "DOS",
        "DAS",
        "NOS",
        "NAS",
        "PELO",
        "PELA",
        "TUDO",
        "NADA",
        "AQUI",
        "MAIS",
        "MUITO",
        "POUCO",
        "AGORA",
        "HOJE",
        "ONTEM",
        "CASA",
        "VIDA",
        "HORA",
        "LADO",
        "MODO",
        "TIPO",
        "ERRO",
        "NOTA",
        "BASE",
        "DADO",
        "NOME",
        "TESTE",
        "FINAL",
        "AVISO",
        "ALERT",
        "TOTAL",
        "NOVO",
        "NOVA",
    }
)

_ACRONYM_RE = re.compile(r"\b([A-Z]{2,5})(s)?\b")

_CompiledLexicon = tuple[re.Pattern[str] | None, dict[str, str], re.Pattern[str] | None, dict[str, str]]
_LEXICON_CACHE: dict[tuple[str, str, float, float], _CompiledLexicon] = {}


def int_to_pt_br(n: int) -> str:
    """Converte inteiros para extenso em português brasileiro sem dependências externas."""
    if n < 0:
        return "menos " + int_to_pt_br(-n)
    if n < 20:
        return _UNIDADES[n]
    if n < 100:
        d, u = divmod(n, 10)
        return _DEZENAS[d] if u == 0 else f"{_DEZENAS[d]} e {_UNIDADES[u]}"
    if n == 100:
        return "cem"
    if n < 1000:
        c, r = divmod(n, 100)
        return _CENTENAS[c] if r == 0 else f"{_CENTENAS[c]} e {int_to_pt_br(r)}"
    if n < 1_000_000:
        m, r = divmod(n, 1000)
        prefix = "mil" if m == 1 else f"{int_to_pt_br(m)} mil"
        if r == 0:
            return prefix
        if r < 100 or r % 100 == 0:
            return f"{prefix} e {int_to_pt_br(r)}"
        return f"{prefix} {int_to_pt_br(r)}"
    return " ".join(_UNIDADES[int(d)] for d in str(n))


def expand_numbers_pt_br(text: str) -> str:
    """Expande horários, porcentagens, decimais e numerais cardinais para extenso em PT-BR."""

    def _repl_time(m: re.Match[str]) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        if mins == 0:
            return f"{int_to_pt_br(h)} horas"
        return f"{int_to_pt_br(h)} e {int_to_pt_br(mins)}"

    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _repl_time, text)
    text = re.sub(
        r"\b(\d+)\s*%",
        lambda m: f"{int_to_pt_br(int(m.group(1)))} por cento",
        text,
    )
    text = re.sub(
        r"\b(\d+)[,.](\d+)\b",
        lambda m: f"{int_to_pt_br(int(m.group(1)))} vírgula {int_to_pt_br(int(m.group(2)))}",
        text,
    )
    text = re.sub(
        r"\b(\d{1,6})\b",
        lambda m: int_to_pt_br(int(m.group(1))),
        text,
    )
    return text


def spell_acronym_ptbr(acronym: str, plural: bool = False) -> str:
    """Soletra uma sigla em português usando o alfabeto fonético ortográfico."""
    spelled = "-".join(_LETTER_PTBR[ch] for ch in acronym.upper() if ch in _LETTER_PTBR)
    if not spelled:
        return acronym
    if plural and not spelled.endswith("s"):
        return f"{spelled}s"
    return spelled


def expand_acronyms_pt_br(text: str) -> str:
    """Soletra siglas em CAIXA ALTA (2-5 letras), ignorando palavras comuns em stoplist."""

    def _repl(m: re.Match[str]) -> str:
        base = m.group(1)
        is_plural = bool(m.group(2))
        if base in _PTBR_UPPERCASE_STOPLIST:
            return m.group(0)
        return spell_acronym_ptbr(base, plural=is_plural)

    return _ACRONYM_RE.sub(_repl, text)


def invalidate_lexicon_cache() -> None:
    """Limpa o cache compilado de léxicos de pronúncia."""
    _LEXICON_CACHE.clear()


def _resolve_overrides_path(overrides_path: Path | None = None) -> Path:
    if overrides_path is not None:
        return Path(overrides_path)
    env_ovr = (os.getenv("AIGIS_PRONUNCIATION_OVERRIDES_PATH") or "").strip()
    return Path(env_ovr) if env_ovr else DEFAULT_OVERRIDES_PATH


def _read_lexicon_json(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    if not path.exists():
        return {}, {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}, {}
    if not isinstance(raw, dict):
        return {}, {}

    if "pt_br_lexicon" in raw or "en_lexicon" in raw:
        pt_raw = raw.get("pt_br_lexicon") or {}
        en_raw = raw.get("en_lexicon") or {}
        pt_map = {str(k).strip(): str(v).strip() for k, v in pt_raw.items() if str(k).strip()} if isinstance(pt_raw, dict) else {}
        en_map = {str(k).strip(): str(v).strip() for k, v in en_raw.items() if str(k).strip()} if isinstance(en_raw, dict) else {}
        return pt_map, en_map

    # Suporta JSON plano em overrides privados (`{"termo": "pronuncia"}`)
    flat_pt = {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if str(k).strip() and isinstance(v, str)
    }
    return flat_pt, {}


def _compile_pattern(mapping: dict[str, str]) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    if not mapping:
        return None, {}
    keys = sorted(mapping.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(k) for k in keys) + r")(?!\w)",
        re.IGNORECASE,
    )
    lookup = {k.lower(): v for k, v in mapping.items()}
    return pattern, lookup


def load_pronunciation_lexicon(
    lexicon_path: Path | None = None,
    overrides_path: Path | None = None,
) -> _CompiledLexicon:
    """Carrega e cacheia os léxicos compilados (`config/pronunciation_ptbr.json` + overrides)."""
    lex_file = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
    ovr_file = _resolve_overrides_path(overrides_path).expanduser()

    lex_mtime = lex_file.stat().st_mtime if lex_file.exists() else 0.0
    ovr_mtime = ovr_file.stat().st_mtime if ovr_file.exists() else 0.0
    cache_key = (str(lex_file), str(ovr_file), lex_mtime, ovr_mtime)

    cached = _LEXICON_CACHE.get(cache_key)
    if cached is not None:
        return cached

    pt_map, en_map = _read_lexicon_json(lex_file)
    ovr_pt, ovr_en = _read_lexicon_json(ovr_file)
    pt_map.update(ovr_pt)
    en_map.update(ovr_en)

    pt_pat, pt_lookup = _compile_pattern(pt_map)
    en_pat, en_lookup = _compile_pattern(en_map)
    compiled = (pt_pat, pt_lookup, en_pat, en_lookup)
    _LEXICON_CACHE[cache_key] = compiled
    return compiled


def normalize_text_for_tts(
    text: str,
    lang: str = "pt",
    lexicon_path: Path | None = None,
    overrides_path: Path | None = None,
) -> str:
    """Normaliza Markdown, léxico técnico, siglas, travessões, numerais e pontuação para TTS."""
    clean = re.sub(r"[*_#`~()]+", " ", text or "")
    pt_pat, pt_lookup, en_pat, en_lookup = load_pronunciation_lexicon(
        lexicon_path=lexicon_path,
        overrides_path=overrides_path,
    )

    if lang == "en":
        if en_pat is not None:
            clean = en_pat.sub(lambda m: en_lookup[m.group(0).lower()], clean)
        return re.sub(r"\s+", " ", clean).strip()

    # 1. Léxico declarativo (anglicismos + siglas pronunciáveis como JSON/VRAM/RAM/CUDA/ONNX)
    if pt_pat is not None:
        clean = pt_pat.sub(lambda m: pt_lookup[m.group(0).lower()], clean)

    # 2. Soletrador algorítmico para siglas em CAIXA ALTA restantes (CPU, APIs, LLM, MCP, etc.)
    clean = expand_acronyms_pt_br(clean)

    # 3. Travessões isolados (" - " / " — ") viram pausa natural de vírgula (preserva hífens compostos)
    clean = re.sub(r"\s+[-–—]+\s+", ", ", clean)

    # 4. Expansão numérica completa (horários, porcentagens, decimais e cardinais)
    clean = expand_numbers_pt_br(clean)

    # 5. Exclamações no meio de frase viram ponto final para evitar aceleração abrupta no F5-TTS
    clean = re.sub(r"!\s+(?=[A-Za-zÀ-ÿ])", ". ", clean)

    # 6. Higiene de pontuação duplicada e espaçamento
    clean = re.sub(r"[!]{2,}", "!", clean)
    clean = re.sub(r"[?]{2,}", "?", clean)
    clean = re.sub(r"[.]{2,}", ".", clean)
    clean = re.sub(r"\s+", " ", clean).strip()

    if clean.endswith((",", ";", ":", "-")):
        clean = clean[:-1].strip() + "."
    elif clean and not clean.endswith((".", "!", "?")):
        clean += "."

    return clean
