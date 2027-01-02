"""Lockfile de PID + handshake de commit/versão para impedir daemons zumbis duplicados."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOCK_PATH = Path("data/daemon.pid")


def get_repo_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_daemon_status(lock_path: Path = DEFAULT_LOCK_PATH) -> dict[str, Any] | None:
    if not lock_path.exists():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def acquire_daemon_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    *,
    register_atexit: bool = True,
) -> dict[str, Any]:
    """Garante instância única do daemon; falha rápido se já houver PID vivo."""
    existing = read_daemon_status(lock_path)
    if existing:
        old_pid = int(existing.get("pid") or 0)
        if old_pid != os.getpid() and _is_pid_alive(old_pid):
            old_commit = existing.get("commit", "unknown")
            raise RuntimeError(
                f"Daemon já está ativo (PID={old_pid}, commit={old_commit}, "
                f"started_at={existing.get('started_at', '?')}). "
                f"Finalize o processo antigo antes de iniciar outro."
            )

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "pid": os.getpid(),
        "commit": get_repo_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    lock_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if register_atexit:
        atexit.register(release_daemon_lock, lock_path)
    return record


def release_daemon_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> None:
    existing = read_daemon_status(lock_path)
    if existing and int(existing.get("pid") or 0) == os.getpid():
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
