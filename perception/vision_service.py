"""Serviço de Visão Modular sob demanda (0% VRAM em CPU + VLM/Fallback opcional).

Executa OCR local leve via RapidOCR (ONNX Runtime CPU) para leitura rápida de prints,
erros e documentos sem competir com o servidor LLM na VRAM da GPU. Quando necessário,
escala semanticamente para um VLM local em CPU dedicado ou para o fallback em nuvem
via `ModelRouter`. Inclui captura efêmera de tela no Hyprland (`grim`) com limpeza
automática imediata por privacidade.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image

from core.model_router import ModelRouter

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
)

_VISUAL_QUESTION_KEYWORDS: tuple[str, ...] = (
    "gráfico",
    "grafico",
    "diagrama",
    "cor",
    "cores",
    "ícone",
    "icone",
    "foto",
    "desenho",
    "layout",
    "interface",
    "descreva",
    "o que tem",
    "o que está acontecendo",
    "o que esta acontecendo",
    "na imagem",
    "no print",
)


def is_image_file(path_or_name: str | Path, content_type: str | None = None) -> bool:
    """Identifica se um arquivo ou anexo é uma imagem suportada pelo serviço visual."""
    if content_type and content_type.lower().startswith("image/"):
        return True
    suffix = Path(str(path_or_name)).suffix.lower()
    return suffix in IMAGE_EXTENSIONS


@dataclass
class VisionResult:
    """Resultado estruturado da análise visual de imagem ou tela."""

    success: bool
    image_path: str
    width: int = 0
    height: int = 0
    format: str = ""
    engine_used: str = ""
    used_fallback: bool = False
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    visual_description: str = ""
    active_window: str = ""
    elapsed_ms: int = 0
    error: str | None = None

    def to_prompt_block(self, max_ocr_chars: int = 3200) -> str:
        """Formata um bloco delimitado limpo para injeção segura no contexto do LLM."""
        header = (
            "[Percepção Visual da Tela (Snapshot Efêmero)"
            if self.active_window
            else "[Percepção Visual do Anexo"
        )
        lines = [
            f"{header} — arquivo: {Path(self.image_path).name}]:",
            f"- Resolução: {self.width}x{self.height} ({self.format or 'N/A'}) | Motor: {self.engine_used or 'N/A'} | Tempo: {self.elapsed_ms}ms",
        ]
        if self.active_window:
            lines.append(f"- Janela Ativa (Hyprland): {self.active_window}")
        if self.error:
            lines.append(f"- Erro na análise visual: {self.error}")
        if self.visual_description:
            lines.append(f"- Descrição Semântica:\n{self.visual_description.strip()}")

        ocr_clean = self.ocr_text.strip()
        if ocr_clean:
            truncated = len(ocr_clean) > max_ocr_chars
            snippet = ocr_clean[:max_ocr_chars]
            suffix = "\n... [OCR truncado]" if truncated else ""
            lines.append(
                f"- Texto Extraído (OCR, confiança média {self.ocr_confidence:.2f}):\n```text\n{snippet}{suffix}\n```"
            )
        elif not self.visual_description and not self.error:
            lines.append("- Texto Extraído (OCR): nenhum texto legível detectado na imagem.")

        lines.append("[Fim da Percepção Visual]")
        return "\n".join(lines)

    def to_tool_json(self) -> str:
        """Retorna representação JSON compacta para consumo direto por ferramentas ReAct."""
        return json.dumps(
            {
                "success": self.success,
                "engine_used": self.engine_used,
                "used_fallback": self.used_fallback,
                "resolution": f"{self.width}x{self.height}" if self.width and self.height else "",
                "active_window": self.active_window,
                "ocr_text": self.ocr_text,
                "ocr_confidence": round(self.ocr_confidence, 3),
                "visual_description": self.visual_description,
                "elapsed_ms": self.elapsed_ms,
                "error": self.error,
            },
            ensure_ascii=False,
        )


def _sort_ocr_detections_to_lines(detections: list[Any]) -> tuple[str, float]:
    """Ordena caixas de OCR de cima para baixo e da esquerda para a direita por linha."""
    parsed: list[tuple[float, float, float, str, float]] = []
    for item in detections:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        box, text, conf_raw = item[0], str(item[1] or "").strip(), item[2]
        if not text or not box:
            continue
        try:
            ys = [float(pt[1]) for pt in box]
            xs = [float(pt[0]) for pt in box]
            y_center = sum(ys) / len(ys)
            x_left = min(xs)
            box_h = max(ys) - min(ys)
            conf = float(conf_raw)
        except Exception:
            continue
        parsed.append((y_center, x_left, box_h, text, conf))

    if not parsed:
        return "", 0.0

    # Ordena inicialmente por eixo Y para agrupar tokens na mesma linha visual
    parsed.sort(key=lambda r: (r[0], r[1]))
    heights = [r[2] for r in parsed if r[2] > 0]
    median_h = sorted(heights)[len(heights) // 2] if heights else 16.0
    line_tol = max(10.0, median_h * 0.65)

    lines: list[list[tuple[float, float, float, str, float]]] = []
    current_line: list[tuple[float, float, float, str, float]] = [parsed[0]]
    line_y_anchor = parsed[0][0]

    for row in parsed[1:]:
        if abs(row[0] - line_y_anchor) <= line_tol:
            current_line.append(row)
        else:
            current_line.sort(key=lambda r: r[1])
            lines.append(current_line)
            current_line = [row]
            line_y_anchor = row[0]

    current_line.sort(key=lambda r: r[1])
    lines.append(current_line)

    text_lines = [" ".join(tok[3] for tok in ln) for ln in lines]
    mean_conf = sum(tok[4] for tok in parsed) / len(parsed)
    return "\n".join(text_lines), mean_conf


class VisionService:
    """Singleton de percepção visual modular rodando em CPU sem alocar VRAM."""

    _instance: "VisionService | None" = None

    def __init__(self) -> None:
        self._ocr_engine: Any = None

    @classmethod
    def get_instance(cls) -> "VisionService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_ocr_engine(self) -> Any:
        if self._ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_engine = RapidOCR()
        return self._ocr_engine

    def _run_local_ocr_sync(self, image_path: Path) -> tuple[str, float]:
        engine = self._get_ocr_engine()
        result, _elapsed = engine(str(image_path))
        if not result:
            return "", 0.0
        return _sort_ocr_detections_to_lines(result)

    @staticmethod
    def _encode_image_data_url(image_path: Path, max_side: int = 1600) -> str:
        with Image.open(image_path) as img:
            if img.mode not in ("RGB", "L"):
                work = img.convert("RGB")
            elif img.mode == "L":
                work = img.convert("RGB")
            else:
                work = img.copy()

            w, h = work.size
            longest = max(w, h)
            if longest > max_side:
                scale = max_side / float(longest)
                work = work.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=88, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def _needs_semantic_vlm(
        question: str | None,
        ocr_text: str,
        ocr_conf: float,
        prefer_fallback: bool,
    ) -> bool:
        if prefer_fallback:
            return True
        if len(ocr_text.strip()) < 40 or ocr_conf < 0.65:
            return True
        if question:
            q_lower = question.lower()
            if any(kw in q_lower for kw in _VISUAL_QUESTION_KEYWORDS):
                return True
        return False

    async def analyze_image(
        self,
        image_path: str | Path,
        question: str | None = None,
        prefer_fallback: bool = False,
    ) -> VisionResult:
        """Analisa uma imagem com OCR local em CPU e escalonamento VLM opcional."""
        t0 = time.perf_counter()
        path = Path(image_path).expanduser()

        if not path.exists() or not path.is_file():
            return VisionResult(
                success=False,
                image_path=str(path),
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                error=f"Arquivo de imagem não encontrado: {path}",
            )

        try:
            with Image.open(path) as img:
                width, height = img.size
                fmt = img.format or path.suffix.lstrip(".").upper()
        except Exception as e:
            return VisionResult(
                success=False,
                image_path=str(path),
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                error=f"Imagem inválida ou corrompida: {e}",
            )

        ocr_text = ""
        ocr_conf = 0.0
        ocr_failed = False
        try:
            ocr_text, ocr_conf = await asyncio.to_thread(self._run_local_ocr_sync, path)
        except Exception as e:
            ocr_failed = True
            logger.warning(f"[VisionService] Falha no OCR local CPU: {e}")

        has_ocr = bool(ocr_text.strip())
        engine_used = "rapidocr_cpu" if has_ocr else "metadata_only"
        used_fallback = False
        visual_description = ""

        router = ModelRouter.get_instance()
        vlm_client, vlm_model, vlm_is_fallback, vlm_engine_name = await router.get_vision_vlm_client()

        should_run_vlm = vlm_client is not None and (
            (not vlm_is_fallback)
            or self._needs_semantic_vlm(question, ocr_text, ocr_conf, prefer_fallback)
        )

        if should_run_vlm and vlm_client is not None:
            try:
                data_url = await asyncio.to_thread(self._encode_image_data_url, path)
                prompt_parts = [
                    "Descreva objetivamente em Português do Brasil o conteúdo visual desta imagem (elementos de interface, diagramas, código ou cena)."
                ]
                if question:
                    prompt_parts.append(f"Pergunta/foco do usuário: {question.strip()}")
                if has_ocr:
                    prompt_parts.append(f"Texto já extraído por OCR para referência:\n{ocr_text[:1500]}")

                resp = await vlm_client.chat.completions.create(
                    model=vlm_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "\n\n".join(prompt_parts)},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        }
                    ],
                    temperature=0.2,
                    max_tokens=600,
                )
                desc = (resp.choices[0].message.content or "").strip()
                if desc:
                    visual_description = desc
                    used_fallback = vlm_is_fallback
                    engine_used = (
                        f"rapidocr_cpu+{vlm_engine_name}" if has_ocr else vlm_engine_name
                    )
            except Exception as e:
                logger.warning(f"[VisionService] Falha na camada VLM ({vlm_engine_name}): {e}")

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        success = (not ocr_failed) or bool(visual_description)
        err_msg = "Falha no OCR local e nenhum VLM disponível." if not success else None

        return VisionResult(
            success=success,
            image_path=str(path),
            width=width,
            height=height,
            format=fmt,
            engine_used=engine_used,
            used_fallback=used_fallback,
            ocr_text=ocr_text,
            ocr_confidence=ocr_conf,
            visual_description=visual_description,
            elapsed_ms=elapsed_ms,
            error=err_msg,
        )

    @staticmethod
    def _get_active_window_sync() -> str:
        if not shutil.which("hyprctl"):
            return ""
        try:
            proc = subprocess.run(
                ["hyprctl", "activewindow", "-j"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return ""
            data = json.loads(proc.stdout)
            app_cls = (data.get("class") or data.get("initialClass") or "").strip()
            title = (data.get("title") or data.get("initialTitle") or "").strip()
            if app_cls and title:
                return f"{app_cls} — {title}"
            return app_cls or title
        except Exception:
            return ""

    @staticmethod
    def _capture_screen_sync(target_path: Path) -> str | None:
        if shutil.which("grim"):
            cmd = ["grim", str(target_path)]
        elif shutil.which("scrot"):
            cmd = ["scrot", str(target_path)]
        else:
            return "Nenhuma ferramenta de captura encontrada (`grim` ou `scrot`)."

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
            if proc.returncode != 0 or not target_path.exists():
                detail = (proc.stderr or proc.stdout or f"código {proc.returncode}").strip()
                return f"Falha ao capturar tela com `{cmd[0]}`: {detail}"
            return None
        except Exception as e:
            return f"Erro ao executar captura de tela (`{cmd[0]}`): {e}"

    async def capture_and_inspect_screen(
        self,
        question: str | None = None,
        prefer_fallback: bool = False,
    ) -> VisionResult:
        """Captura a tela momentaneamente via `grim`/`scrot`, analisa e apaga o arquivo ao final."""
        t0 = time.perf_counter()
        active_window = await asyncio.to_thread(self._get_active_window_sync)
        tmp_path = Path(f"/tmp/aigis_screen_{int(time.time() * 1000)}.png")

        try:
            capture_err = await asyncio.to_thread(self._capture_screen_sync, tmp_path)
            if capture_err:
                return VisionResult(
                    success=False,
                    image_path=str(tmp_path),
                    active_window=active_window,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    error=capture_err,
                )

            result = await self.analyze_image(
                tmp_path,
                question=question,
                prefer_fallback=prefer_fallback,
            )
            result.active_window = active_window
            return result
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception as e:
                logger.warning(f"[VisionService] Não foi possível remover captura temporária {tmp_path}: {e}")
