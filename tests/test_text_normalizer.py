"""Testes unitários da Etapa 2: normalização fonética/semiótica PT-BR zero-GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.text_normalizer import (  # noqa: E402
    expand_acronyms_pt_br,
    expand_numbers_pt_br,
    int_to_pt_br,
    invalidate_lexicon_cache,
    normalize_text_for_tts,
    spell_acronym_ptbr,
)


def test_numbers_times_percentages_and_decimals() -> None:
    assert int_to_pt_br(0) == "zero"
    assert int_to_pt_br(-12) == "menos doze"
    assert int_to_pt_br(100) == "cem"
    assert int_to_pt_br(1000) == "mil"
    assert int_to_pt_br(2026) == "dois mil e vinte e seis"

    assert expand_numbers_pt_br("Agora são 14:30 e 08:00.") == (
        "Agora são quatorze e trinta e oito horas."
    )
    assert expand_numbers_pt_br("Uso de 50% com nota 3,5.") == (
        "Uso de cinquenta por cento com nota três vírgula cinco."
    )


def test_algorithmic_acronym_speller_and_plural() -> None:
    assert spell_acronym_ptbr("CPU") == "cê-pê-u"
    assert spell_acronym_ptbr("API", plural=True) == "á-pê-ís"
    assert spell_acronym_ptbr("SSH") == "esse-esse-agá"

    out = expand_acronyms_pt_br("As APIs de LLM usam CPU, GPUs, MCP, OCR, TTS, STT, RVC, PDF e HTML.")
    assert "á-pê-ís" in out
    assert "éle-éle-ême" in out
    assert "cê-pê-u" in out
    assert "gê-pê-us" in out
    assert "ême-cê-pê" in out
    assert "ó-cê-érre" in out
    assert "tê-tê-esse" in out
    assert "esse-tê-tê" in out
    assert "érre-vê-cê" in out
    assert "pê-dê-éfe" in out
    assert "agá-tê-ême-éle" in out


def test_stoplist_and_pronounceable_acronyms_preserved(tmp_path: Path) -> None:
    invalidate_lexicon_cache()
    missing_ovr = tmp_path / "missing_overrides.json"

    stoplist_out = normalize_text_for_tts(
        "SIM, NÃO, HOJE, PARA, TUDO agora!",
        overrides_path=missing_ovr,
    )
    assert "SIM" in stoplist_out
    assert "NÃO" in stoplist_out
    assert "HOJE" in stoplist_out
    assert "PARA" in stoplist_out
    assert "TUDO" in stoplist_out

    fluent = normalize_text_for_tts(
        "O JSON em RAM e VRAM usa CUDA, ONNX, GUI e RAG.",
        overrides_path=missing_ovr,
    )
    assert "Jêison" in fluent
    assert "Râm" in fluent
    assert "Vê-râm" in fluent
    assert "Cúda" in fluent
    assert "Ônix" in fluent
    assert "Gúi" in fluent
    assert "Rágue" in fluent
    assert "jota-esse" not in fluent.lower()


def test_anglicisms_english_mode_and_punctuation_hygiene(tmp_path: Path) -> None:
    invalidate_lexicon_cache()
    missing_ovr = tmp_path / "missing_overrides.json"

    pt_out = normalize_text_for_tts(
        "**Aigis** — teste em Python, Docker e Node.js com 5 Pull Request! Outro ponto",
        lang="pt",
        overrides_path=missing_ovr,
    )
    assert pt_out.startswith("Áiguis, teste em Páiton, Dóquer e Nôude Jota-Esse")
    assert "cinco Pul Riquést. Outro ponto." in pt_out
    assert "*" not in pt_out
    assert "—" not in pt_out

    en_out = normalize_text_for_tts("**Aigis** is ready", lang="en", overrides_path=missing_ovr)
    assert en_out == "Eyegis is ready"


def test_user_overrides_file_precedence(tmp_path: Path) -> None:
    invalidate_lexicon_cache()
    ovr_file = tmp_path / "pronunciation_overrides.json"
    ovr_file.write_text(
        json.dumps(
            {
                "Python": "Páiton-Custom",
                "MeuProjeto": "Mêu Projéto",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out = normalize_text_for_tts(
        "MeuProjeto usa Python e CPU.",
        overrides_path=ovr_file,
    )
    assert "Mêu Projéto" in out
    assert "Páiton-Custom" in out
    assert "cê-pê-u" in out
