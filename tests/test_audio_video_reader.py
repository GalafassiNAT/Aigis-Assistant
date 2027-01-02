"""Testes unitários leves de `tools/audio_video_reader.py` (sem carregar modelo Whisper)."""

import json
from pathlib import Path

from tools.audio_video_reader import read_video, transcribe_audio


def test_audio_and_video_missing_file_errors(tmp_path: Path) -> None:
    missing_audio = tmp_path / "nope.mp3"
    res_a = json.loads(transcribe_audio(str(missing_audio)))
    assert res_a["success"] is False
    assert "não encontrado" in res_a["error"]

    missing_video = tmp_path / "nope.mp4"
    res_v = json.loads(read_video(str(missing_video)))
    assert res_v["success"] is False
    assert "não encontrado" in res_v["error"]
