"""Pacote de percepção sensorial modular da Aigis (Visão, Sistema e Atividade)."""

from perception.activity_watcher import ActivityWatcher, classify_window
from perception.system_atlas import SystemAtlas
from perception.vision_service import VisionResult, VisionService, is_image_file

__all__ = [
    "ActivityWatcher",
    "SystemAtlas",
    "VisionResult",
    "VisionService",
    "classify_window",
    "is_image_file",
]
