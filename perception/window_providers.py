"""Adaptadores multiplataforma para leitura de janela ativa (Strategy/Adapter Pattern).

Desacopla o `ActivityWatcher` e o `TemporalStateLedger` de qualquer compositor específico,
suportando automaticamente:
- Hyprland (Wayland IPC `.socket2.sock` — 0% polling)
- Sway (Wayland `swaymsg -m -t subscribe`)
- X11 (`xprop -root -spy _NET_ACTIVE_WINDOW` — i3, bspwm, XFCE, Xorg)
- Windows 10/11 (`ctypes` `user32.GetForegroundWindow` + `psutil` — sem deps extras)
- Fallback seguro (`FallbackNullProvider`) para ambientes headless ou mobile-only.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from loguru import logger

from perception.system_atlas import read_hyprland_snapshot


@dataclass
class WindowInfo:
    """Representação normalizada de uma janela em foco em qualquer SO/compositor."""

    app_class: str
    window_title: str
    workspace: str = ""
    pid: int | None = None


def discover_hyprland_socket2() -> Path | None:
    """Localiza o socket IPC `.socket2.sock` da sessão ativa do Hyprland."""
    runtime_base = Path(os.getenv("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "hypr"
    sig = os.getenv("HYPRLAND_INSTANCE_SIGNATURE", "").strip()

    if sig:
        candidate = runtime_base / sig / ".socket2.sock"
        if candidate.exists():
            return candidate

    if not runtime_base.exists():
        return None

    candidates = sorted(
        runtime_base.glob("*/.socket2.sock"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


class WindowFocusProvider(ABC):
    """Interface abstrata para sensores de foco de janela."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Indica se este backend está disponível no ambiente atual."""

    @abstractmethod
    async def get_active_window(self) -> WindowInfo | None:
        """Obtém um snapshot pontual da janela atualmente em foco."""

    @abstractmethod
    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        """Escuta mudanças de foco continuamente até `stop_event` ser sinalizado."""


class HyprlandWindowProvider(WindowFocusProvider):
    """Backend nativo orientado a eventos via `.socket2.sock` do Hyprland."""

    name = "hyprland"

    def is_available(self) -> bool:
        if sys.platform == "win32":
            return False
        return discover_hyprland_socket2() is not None or bool(
            os.getenv("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl")
        )

    async def get_active_window(self) -> WindowInfo | None:
        snap = await asyncio.to_thread(read_hyprland_snapshot)
        aw = snap.get("active_window")
        if not aw:
            return None
        return WindowInfo(
            app_class=str(aw.get("class") or ""),
            window_title=str(aw.get("title") or ""),
            workspace=str(aw.get("workspace") or ""),
            pid=aw.get("pid"),
        )

    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        current_ws = ""
        while not stop_event.is_set():
            sock_path = discover_hyprland_socket2()
            if sock_path is None:
                info = await self.get_active_window()
                if info is not None:
                    await on_change(info)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=10.0)
                except asyncio.TimeoutError:
                    continue
                break

            writer = None
            try:
                reader, writer = await asyncio.open_unix_connection(str(sock_path))
                logger.info(f"[WindowProvider:hyprland] Conectado ao IPC: {sock_path}")
                while not stop_event.is_set():
                    try:
                        raw_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("activewindow>>"):
                        payload = line[len("activewindow>>") :]
                        app_cls, title = payload.split(",", 1) if "," in payload else (payload, "")
                        await on_change(
                            WindowInfo(app_class=app_cls, window_title=title, workspace=current_ws)
                        )
                    elif line.startswith("workspace>>"):
                        current_ws = line[len("workspace>>") :].strip()
                    elif line.startswith("workspacev2>>"):
                        parts = line[len("workspacev2>>") :].split(",", 1)
                        current_ws = (parts[1] if len(parts) > 1 else parts[0]).strip()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.debug(f"[WindowProvider:hyprland] Reconectando após falha: {e}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass


class SwayWindowProvider(WindowFocusProvider):
    """Backend orientado a eventos para Sway (`swaymsg -m -t subscribe`)."""

    name = "sway"

    def is_available(self) -> bool:
        return sys.platform != "win32" and bool(os.getenv("SWAYSOCK")) and bool(shutil.which("swaymsg"))

    @staticmethod
    def _find_focused(node: dict[str, Any], workspace: str = "") -> WindowInfo | None:
        ws = str(node.get("name") or workspace) if node.get("type") == "workspace" else workspace
        if node.get("focused") and node.get("type") in ("con", "floating_con"):
            props = node.get("window_properties") or {}
            cls = str(node.get("app_id") or props.get("class") or "sway")
            title = str(node.get("name") or "")
            return WindowInfo(app_class=cls, window_title=title, workspace=ws, pid=node.get("pid"))
        for child in (node.get("nodes") or []) + (node.get("floating_nodes") or []):
            found = SwayWindowProvider._find_focused(child, ws)
            if found is not None:
                return found
        return None

    async def get_active_window(self) -> WindowInfo | None:
        if not shutil.which("swaymsg"):
            return None
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                ["swaymsg", "-t", "get_tree"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return self._find_focused(json.loads(proc.stdout))
        except Exception:
            pass
        return None

    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        while not stop_event.is_set():
            proc = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    "swaymsg",
                    "-m",
                    "-t",
                    "subscribe",
                    '["window"]',
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert proc.stdout is not None
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    if not raw:
                        break
                    ev = json.loads(raw.decode("utf-8", errors="replace"))
                    if ev.get("change") in ("focus", "title"):
                        cont = ev.get("container") or {}
                        props = cont.get("window_properties") or {}
                        cls = str(cont.get("app_id") or props.get("class") or "sway")
                        title = str(cont.get("name") or "")
                        await on_change(WindowInfo(app_class=cls, window_title=title, pid=cont.get("pid")))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.debug(f"[WindowProvider:sway] Reconectando após falha: {e}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            finally:
                if proc is not None and proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        proc.kill()


class X11WindowProvider(WindowFocusProvider):
    """Backend orientado a eventos para sessões X11 (i3, bspwm, XFCE, Xorg) via `xprop`."""

    name = "x11"

    def is_available(self) -> bool:
        return sys.platform != "win32" and bool(os.getenv("DISPLAY")) and bool(shutil.which("xprop"))

    @staticmethod
    def _read_x11_window_sync(wid_hex: str | None = None) -> WindowInfo | None:
        if not shutil.which("xprop"):
            return None
        try:
            wid = wid_hex
            if not wid:
                root_p = subprocess.run(
                    ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                m = re.search(r"0x[0-9a-fA-F]+", root_p.stdout or "")
                if not m or m.group(0) == "0x0":
                    return None
                wid = m.group(0)

            win_p = subprocess.run(
                ["xprop", "-id", wid, "WM_CLASS", "_NET_WM_NAME", "WM_NAME"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            out = win_p.stdout or ""
            cls_m = re.search(r'WM_CLASS\([^)]+\)\s*=\s*"[^"]*",\s*"([^"]+)"', out)
            name_m = re.search(r'(?:_NET_WM_NAME|WM_NAME)\([^)]+\)\s*=\s*"(.*)"', out)
            cls = cls_m.group(1) if cls_m else "x11"
            title = name_m.group(1) if name_m else ""
            return WindowInfo(app_class=cls, window_title=title)
        except Exception:
            return None

    async def get_active_window(self) -> WindowInfo | None:
        return await asyncio.to_thread(self._read_x11_window_sync)

    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        while not stop_event.is_set():
            proc = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    "xprop",
                    "-root",
                    "-spy",
                    "_NET_ACTIVE_WINDOW",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert proc.stdout is not None
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    if not raw:
                        break
                    m = re.search(r"0x[0-9a-fA-F]+", raw.decode("utf-8", errors="replace"))
                    if m and m.group(0) != "0x0":
                        info = await asyncio.to_thread(self._read_x11_window_sync, m.group(0))
                        if info is not None:
                            await on_change(info)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.debug(f"[WindowProvider:x11] Reconectando após falha: {e}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            finally:
                if proc is not None and proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        proc.kill()


class WindowsWindowProvider(WindowFocusProvider):
    """Backend nativo para Windows 10/11 usando `ctypes` (`user32`) + `psutil` sem deps extras."""

    name = "windows"

    def is_available(self) -> bool:
        return sys.platform == "win32"

    @staticmethod
    def _read_win32_sync() -> WindowInfo | None:
        if sys.platform != "win32":
            return None
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return None

            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()

            pid_val = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
            pid = int(pid_val.value)
            app_cls = "windows"
            if pid > 0:
                try:
                    app_cls = psutil.Process(pid).name().removesuffix(".exe")
                except Exception:
                    pass
            return WindowInfo(app_class=app_cls, window_title=title, pid=pid or None)
        except Exception:
            return None

    async def get_active_window(self) -> WindowInfo | None:
        return await asyncio.to_thread(self._read_win32_sync)

    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        last_key: tuple[str, str] | None = None
        while not stop_event.is_set():
            info = await self.get_active_window()
            if info is not None:
                key = (info.app_class, info.window_title)
                if key != last_key:
                    last_key = key
                    await on_change(info)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                continue


class FallbackNullProvider(WindowFocusProvider):
    """Backend seguro para ambientes headless ou sem compositor suportado (mantém modo mobile/externo)."""

    name = "none"

    def is_available(self) -> bool:
        return True

    async def get_active_window(self) -> WindowInfo | None:
        return None

    async def stream_events(
        self,
        on_change: Callable[[WindowInfo], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        await stop_event.wait()


def detect_window_provider(preferred: str | None = None) -> WindowFocusProvider:
    """Seleciona o adaptador de janela ideal via `AIGIS_WINDOW_PROVIDER` ou autodetecção."""
    choice = (preferred or os.getenv("AIGIS_WINDOW_PROVIDER") or "auto").strip().lower()
    explicit_map: dict[str, type[WindowFocusProvider]] = {
        "hyprland": HyprlandWindowProvider,
        "sway": SwayWindowProvider,
        "x11": X11WindowProvider,
        "windows": WindowsWindowProvider,
        "none": FallbackNullProvider,
    }
    if choice in explicit_map:
        return explicit_map[choice]()

    if sys.platform == "win32":
        return WindowsWindowProvider()

    for cls in (HyprlandWindowProvider, SwayWindowProvider, X11WindowProvider):
        inst = cls()
        if inst.is_available():
            return inst

    return FallbackNullProvider()
