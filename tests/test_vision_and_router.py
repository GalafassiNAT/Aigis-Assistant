"""Testes unitários e de integração leve para Córtex Visual (CPU OCR), ModelRouter e guardrails."""

from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import onnxruntime
import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import client as core_client  # noqa: E402
from core.model_router import (  # noqa: E402
    LocalModelOfflineError,
    ModelRouter,
    sanitize_messages_for_cloud,
)
from perception.vision_service import VisionService, is_image_file  # noqa: E402


def _make_text_png(path: Path, lines: list[str]) -> Path:
    img = Image.new("RGB", (1100, 260), color=(248, 249, 250))
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 28)
            break
    if font is None:
        try:
            font = ImageFont.load_default(size=28)
        except TypeError:
            font = ImageFont.load_default()
    y = 28
    for line in lines:
        draw.text((28, y), line, fill=(18, 22, 28), font=font)
        y += 48
    img.save(path, format="PNG")
    return path


def _clear_fallback_env(monkeypatch: pytest.MonkeyPatch) -> ModelRouter:
    for var in (
        "FALLBACK_LLM_API_KEY",
        "FALLBACK_LLM_URL",
        "GEMINI_API_KEY",
        "FALLBACK_ENABLED",
        "LOCAL_VLM_URL",
        "FALLBACK_PRIVACY_REDACT",
        "FALLBACK_LOCAL_MAX_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)
    router = ModelRouter.get_instance()
    router.reload_config()
    return router


def test_local_cpu_ocr_extracts_portuguese_text_with_zero_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_fallback_env(monkeypatch)
    assert "CPUExecutionProvider" in onnxruntime.get_available_providers()
    assert not any(
        p in onnxruntime.get_available_providers()
        for p in ("CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider")
    )

    img_path = _make_text_png(
        tmp_path / "miniteste.png",
        [
            "Sistemas Distribuidos - Miniteste segunda-feira",
            "Material do professor no Gemini Notebook",
        ],
    )

    res = asyncio.run(VisionService.get_instance().analyze_image(img_path))

    assert res.success is True
    assert res.engine_used == "rapidocr_cpu"
    assert res.used_fallback is False
    assert res.width == 1100 and res.height == 260
    ocr_lower = res.ocr_text.lower()
    assert "sistemas distribuidos" in ocr_lower
    assert "miniteste" in ocr_lower
    assert "gemini notebook" in ocr_lower

    block = res.to_prompt_block()
    assert block.startswith("[Percepção Visual do Anexo")
    assert block.endswith("[Fim da Percepção Visual]")
    assert is_image_file(img_path) is True
    assert is_image_file("notas.md") is False


def test_visual_escalation_heuristic_and_vlm_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    vs = VisionService.get_instance()
    dense_text = "Relatório completo da disciplina de Sistemas Distribuídos com mais de cinquenta caracteres."
    assert vs._needs_semantic_vlm(None, dense_text, 0.94, False) is False
    assert vs._needs_semantic_vlm("Leia o texto", dense_text, 0.94, False) is False
    assert vs._needs_semantic_vlm("Descreva o gráfico de linhas", dense_text, 0.94, False) is True
    assert vs._needs_semantic_vlm(None, "oi", 0.95, False) is True
    assert vs._needs_semantic_vlm(None, dense_text, 0.40, False) is True
    assert vs._needs_semantic_vlm(None, dense_text, 0.95, True) is True

    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "test-cloud-key-1234567890")
    monkeypatch.setenv("FALLBACK_LLM_URL", "https://example.invalid/v1")
    monkeypatch.setenv("FALLBACK_ENABLED", "true")
    router = ModelRouter.get_instance()
    router.reload_config()

    async def _mock_vlm_create(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Gráfico de barras comparando latência local.")
                )
            ]
        )

    monkeypatch.setattr(router, "_local_vlm_client", None)
    monkeypatch.setattr(
        router._fallback_client.chat.completions,
        "create",
        _mock_vlm_create,
    )

    img_path = _make_text_png(
        tmp_path / "grafico.png",
        [
            "Benchmark RX 7600 - Latencia Local vs Cloud",
            "Media obtida: 52 tokens por segundo em Vulkan",
        ],
    )
    res = asyncio.run(vs.analyze_image(img_path, question="Descreva o gráfico na imagem"))
    assert res.success is True
    assert res.used_fallback is True
    assert res.engine_used == "rapidocr_cpu+cloud_vlm"
    assert "Gráfico de barras" in res.visual_description


def test_inspect_screen_privacy_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_fallback_env(monkeypatch)
    captured_paths: list[Path] = []

    monkeypatch.setattr(
        "perception.vision_service.shutil.which",
        lambda cmd: f"/usr/bin/{cmd}" if cmd in ("hyprctl", "grim") else None,
    )

    def _fake_run(cmd, capture_output=True, text=True, timeout=5.0, check=False):
        if cmd[0] == "hyprctl":
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"class": "code", "title": "Aigis-Assistant"}),
                stderr="",
            )
        if cmd[0] == "grim":
            target = Path(cmd[-1])
            captured_paths.append(target)
            _make_text_png(target, ["Aigis Desktop Snapshot", "VS Code workspace ativo"])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

    monkeypatch.setattr("perception.vision_service.subprocess.run", _fake_run)

    res = asyncio.run(
        VisionService.get_instance().capture_and_inspect_screen(question="O que está na tela?")
    )

    assert res.success is True
    assert res.active_window == "code — Aigis-Assistant"
    assert "workspace ativo" in res.ocr_text.lower()
    assert len(captured_paths) == 1
    assert not captured_paths[0].exists(), "Captura temporária deve ser apagada imediatamente!"


def test_model_router_routing_policies(monkeypatch: pytest.MonkeyPatch):
    router = _clear_fallback_env(monkeypatch)

    async def _local_online(force_check: bool = False) -> bool:
        return True

    async def _local_offline(force_check: bool = False) -> bool:
        return False

    monkeypatch.setattr(router, "is_local_llm_available", _local_online)
    decision = asyncio.run(router.select_route(user_text="oi", estimated_chars=500))
    assert decision.provider == "local"
    assert decision.reason == "primary_local"
    assert decision.is_fallback is False

    # Local offline sem fallback -> LocalModelOfflineError
    monkeypatch.setattr(router, "is_local_llm_available", _local_offline)
    with pytest.raises(LocalModelOfflineError):
        asyncio.run(router.select_route(user_text="oi", estimated_chars=500))

    # Habilita fallback -> local_offline
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "test-key-abcdef1234567890")
    monkeypatch.setenv("FALLBACK_LLM_URL", "https://example.invalid/v1")
    monkeypatch.setenv("FALLBACK_ENABLED", "true")
    router.reload_config()
    monkeypatch.setattr(router, "is_local_llm_available", _local_offline)

    decision_offline = asyncio.run(router.select_route(user_text="oi", estimated_chars=500))
    assert decision_offline.provider == "fallback"
    assert decision_offline.reason == "local_offline"
    assert decision_offline.is_fallback is True

    # Mesmo com local online, pedido explícito ou context_overflow vai para fallback
    monkeypatch.setattr(router, "is_local_llm_available", _local_online)
    decision_explicit = asyncio.run(
        router.select_route(user_text="Aigis, usar fallback nessa análise", estimated_chars=500)
    )
    assert decision_explicit.provider == "fallback"
    assert decision_explicit.reason == "explicit_user_request"

    decision_overflow = asyncio.run(
        router.select_route(user_text="Resuma esse log gigante", estimated_chars=30000)
    )
    assert decision_overflow.provider == "fallback"
    assert decision_overflow.reason == "context_overflow"


def test_sanitize_messages_for_cloud_redacts_secrets_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FALLBACK_PRIVACY_REDACT", "true")
    original = [
        {
            "role": "user",
            "content": (
                "Chave sk-proj1234567890abcdef token ghp_1234567890abcdefghij "
                "google AIzaSyDummySecretKey1234567890 Bearer abcdefghijklmnopqrstuvwxyz123 "
                "POSTGRES_PASSWORD=super_secret_pw"
            ),
        }
    ]
    snapshot = copy.deepcopy(original)
    sanitized = sanitize_messages_for_cloud(original)

    # Não muta a entrada original local
    assert original == snapshot

    out = sanitized[0]["content"]
    assert "sk-proj" not in out
    assert "ghp_123" not in out
    assert "AIzaSyDummy" not in out
    assert "abcdefghijklmnopqrstuvwxyz123" not in out
    assert "super_secret_pw" not in out
    assert "[REDACTED]" in out


def test_chat_failover_on_local_connection_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AIGIS_CODE_MODE", "false")
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "test-cloud-key-1234567890")
    monkeypatch.setenv("FALLBACK_LLM_URL", "https://example.invalid/v1")
    monkeypatch.setenv("FALLBACK_ENABLED", "true")
    router = ModelRouter.get_instance()
    router.reload_config()

    async def _local_thought_online(force_check: bool = False) -> bool:
        return True

    monkeypatch.setattr(router, "is_local_llm_available", _local_thought_online)
    monkeypatch.setattr(core_client, "obter_contexto_cognitivo_completo", _async_return(""))

    async def _failing_local_create(**kwargs):
        raise httpx.ConnectError("connection refused")

    async def _mock_fallback_stream():
        for word in ("Resposta ", "via nuvem"):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=word))]
            )

    async def _ok_fallback_create(**kwargs):
        assert kwargs.get("stream") is True
        assert "tools" not in kwargs
        return _mock_fallback_stream()

    monkeypatch.setattr(router._local_client.chat.completions, "create", _failing_local_create)
    monkeypatch.setattr(router._fallback_client.chat.completions, "create", _ok_fallback_create)

    async def _collect():
        chunks = []
        async for tok in core_client.chat([{"role": "user", "content": "oi"}]):
            chunks.append(tok)
        return "".join(chunks)

    full = asyncio.run(_collect())
    assert "Fallback externo: local_error" in full
    assert "Resposta via nuvem" in full


def _async_return(value):
    async def _inner(*args, **kwargs):
        return value

    return _inner


def test_should_enable_tools_regression_with_ocr_email_text():
    # Screenshot enviado sem legenda contendo "email" e "Lendo e-mail..." no OCR não deve ativar tools
    ocr_only_msg = (
        "[Discord]: - Anexo: print_discord.png (120.4 KB) salvo em `data/inbox/1794008976_print.png`\n"
        "[Percepção Visual do Anexo — arquivo: 1794008976_print.png]:\n"
        "- Texto Extraído (OCR, confiança média 0.97):\n"
        "```text\n"
        "AigisBOT APP: Lendo e-mail... (edited)\n"
        "nao tem nenhum email sobre isso\n"
        "```\n"
        "[Fim da Percepção Visual]"
    )
    assert core_client.should_enable_tools(ocr_only_msg) is False

    # Screenshot com pergunta conversacional sobre o conteúdo também não deve cair em read_email_body
    ocr_with_question = (
        "[Discord]: O que você acha desse print sobre o miniteste?\n"
        "- Anexo: print.png (120.4 KB) salvo em `data/inbox/123_print.png`\n"
        "[Percepção Visual do Anexo — arquivo: 123_print.png]:\n"
        "Lendo e-mail... arquivo inbox email\n"
        "[Fim da Percepção Visual]"
    )
    assert core_client.should_enable_tools(ocr_with_question) is False

    # Follow-up curto após print contendo OCR de email não deve vazar intenção de tool
    history = [{"role": "user", "content": ocr_only_msg}, {"role": "assistant", "content": "Analisando o print."}]
    assert core_client.should_enable_tools("concordo", history) is False

    # Pedido explícito de inspeção de tela ativa as ferramentas
    assert core_client.should_enable_tools("Aigis, olha minha tela e vê esse erro") is True
    assert core_client.should_enable_tools("[Voz no PC]: captura a tela por favor") is True

    # Negações explícitas continuam protegidas
    assert core_client.should_enable_tools("não tem nenhum email sobre isso, só estou pontuando") is False
