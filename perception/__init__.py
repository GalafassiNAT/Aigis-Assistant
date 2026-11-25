"""Pacote de percepção sensorial modular da Aigis (Visão, Sistema, Janelas e Atividade)."""

from perception.activity_watcher import ActivityWatcher, classify_window
from perception.system_atlas import SystemAtlas
from perception.vision_service import VisionResult, VisionService, is_image_file
from perception.window_providers import (
    FallbackNullProvider,
    HyprlandWindowProvider,
    SwayWindowProvider,
    WindowFocusProvider,
    WindowInfo,
    WindowsWindowProvider,
    X11WindowProvider,
    detect_window_provider,
)

__all__ = [
    "ActivityWatcher",
    "FallbackNullProvider",
    "HyprlandWindowProvider",
    "SwayWindowProvider",
    "SystemAtlas",
    "VisionResult",
    "VisionService",
    "WindowFocusProvider",
    "WindowInfo",
    "WindowsWindowProvider",
    "X11WindowProvider",
    "classify_window",
    "detect_window_provider",
    "is_image_file",
]
