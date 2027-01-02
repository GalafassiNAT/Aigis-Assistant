"""Testes unitários de `core/daemon_lock.py` (lockfile PID + handshake de commit)."""

import json
import os
from pathlib import Path

import pytest

from core.daemon_lock import acquire_daemon_lock, read_daemon_status, release_daemon_lock


def test_daemon_lock_rejects_duplicate_live_pid(tmp_path: Path) -> None:
    lock = tmp_path / "daemon.pid"
    # Simula outro processo vivo (PID do processo pai é sempre válido no teste)
    fake_pid = os.getppid()
    lock.write_text(
        json.dumps({"pid": fake_pid, "commit": "abc1234", "started_at": "2027-01-02T12:00:00Z"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=f"PID={fake_pid}.*abc1234"):
        acquire_daemon_lock(lock, register_atexit=False)


def test_daemon_lock_acquire_status_and_release(tmp_path: Path) -> None:
    lock = tmp_path / "daemon.pid"
    info = acquire_daemon_lock(lock, register_atexit=False)
    assert info["pid"] == os.getpid()
    assert info["commit"]
    assert read_daemon_status(lock)["pid"] == os.getpid()
    release_daemon_lock(lock)
    assert lock.exists() is False
