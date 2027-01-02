"""Leitores modulares de áudio e vídeo (CPU-only / 0% GPU VRAM).

Reutiliza `ffmpeg`, `ffprobe`, `faster-whisper` (`int8` em CPU) e `RapidOCR` já
instalados no ambiente, devolvendo saídas enxutas (`max_chars`) para caber no
contexto local sem disputar VRAM com o LLM.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_WHISPER_CACHE: dict[str, Any] = {}


def _get_whisper_model(model_size: str = "small"):
    if model_size not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel

        _WHISPER_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_CACHE[model_size]


def transcribe_audio(
    path: str,
    language: str = "pt",
    model_size: str = "small",
    max_chars: int = 5000,
) -> str:
    """Transcreve arquivo de áudio local (`.mp3`, `.wav`, `.ogg`, `.m4a`, etc.) em CPU."""
    try:
        audio_path = Path(path).expanduser().resolve()
        if not audio_path.exists() or not audio_path.is_file():
            return json.dumps({"success": False, "error": f"Áudio não encontrado: '{audio_path}'."}, ensure_ascii=False)

        model = _get_whisper_model(model_size)
        lang_arg = (language or "").strip() or None
        segments, info = model.transcribe(str(audio_path), language=lang_arg, vad_filter=True)
        lines = [f"[{seg.start:.1f}s] {seg.text.strip()}" for seg in segments if seg.text.strip()]
        joined = "\n".join(lines)
        return json.dumps(
            {
                "success": True,
                "path": str(audio_path),
                "language": getattr(info, "language", lang_arg or "auto"),
                "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def _probe_video(video_path: Path) -> dict[str, Any]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {
        "duration_s": round(float(fmt.get("duration") or 0.0), 2),
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "has_audio": has_audio,
    }


def read_video(
    path: str,
    language: str = "pt",
    model_size: str = "small",
    extract_frames_ocr: bool = False,
    max_frames: int = 3,
    max_chars: int = 5000,
) -> str:
    """Inspeciona vídeo local: metadados (`ffprobe`), transcrição de áudio (`faster-whisper` CPU) e OCR opcional."""
    try:
        video_path = Path(path).expanduser().resolve()
        if not video_path.exists() or not video_path.is_file():
            return json.dumps({"success": False, "error": f"Vídeo não encontrado: '{video_path}'."}, ensure_ascii=False)

        meta = _probe_video(video_path)
        transcript = ""
        frame_texts: list[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            if meta.get("has_audio", True):
                wav_path = Path(tmpdir) / "audio.wav"
                ff = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(video_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(wav_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if ff.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 100:
                    stt = json.loads(transcribe_audio(str(wav_path), language=language, model_size=model_size, max_chars=max_chars))
                    if stt.get("success"):
                        transcript = stt.get("content", "")

            if extract_frames_ocr and int(max_frames) > 0:
                from rapidocr_onnxruntime import RapidOCR

                duration = float(meta.get("duration_s") or 0.0)
                n_frames = min(max(1, int(max_frames)), 6)
                ocr = RapidOCR()
                for idx in range(n_frames):
                    ts = (duration * (idx + 0.5) / n_frames) if duration > 0 else float(idx)
                    img_path = Path(tmpdir) / f"frame_{idx}.png"
                    subprocess.run(
                        ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(video_path), "-frames:v", "1", str(img_path)],
                        capture_output=True,
                        timeout=20,
                        check=False,
                    )
                    if img_path.exists():
                        res, _ = ocr(str(img_path))
                        txt = " ".join(item[1] for item in (res or []) if len(item) >= 2 and item[1])
                        if txt:
                            frame_texts.append(f"[{ts:.1f}s] {txt}")

        return json.dumps(
            {
                "success": True,
                "path": str(video_path),
                "metadata": meta,
                "transcript": transcript[:max_chars],
                "frames_ocr": frame_texts,
                "truncated": len(transcript) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


TRANSCRIBE_AUDIO_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "transcribe_audio",
        "description": "Transcreve um arquivo de áudio local (.mp3, .wav, .ogg, .m4a) via faster-whisper em CPU (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do áudio."},
                "language": {"type": "string", "description": "Código do idioma (ex.: 'pt', 'en', 'zh', '' para auto)."},
                "model_size": {"type": "string", "description": "Tamanho Whisper (padrão 'small')."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 5000)."},
            },
            "required": ["path"],
        },
    },
}

READ_VIDEO_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_video",
        "description": "Extrai metadados (ffprobe), transcrição de áudio (faster-whisper CPU) e OCR opcional de frames de um vídeo local (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do vídeo."},
                "language": {"type": "string", "description": "Código do idioma (padrão 'pt')."},
                "model_size": {"type": "string", "description": "Tamanho Whisper (padrão 'small')."},
                "extract_frames_ocr": {"type": "boolean", "description": "Se true, executa RapidOCR em keyframes."},
                "max_frames": {"type": "integer", "description": "Máximo de keyframes para OCR (padrão 3, máx 6)."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres da transcrição (padrão 5000)."},
            },
            "required": ["path"],
        },
    },
}
