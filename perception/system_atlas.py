"""Atlas de Sistema e Introspecção Profunda (0% GPU).

Fornece leitura ultrarrápida do ambiente Linux/Hyprland (CPU, RAM, VRAM AMD via sysfs,
processos, containers Docker, portas em escuta, árvore de diretórios via `fd`, busca em
código via `rg` e inventário de projetos Git), evitando comandos de shell ad-hoc lentos.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from loguru import logger

DEFAULT_PROJECTS_DIR = Path(
    os.getenv("PROJECTS_PATH") or str(Path.home() / "Projects")
).expanduser()

_STACK_MARKERS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.txt",
    "environment.yml",
    "package.json",
    "Cargo.toml",
    "CMakeLists.txt",
    "docker-compose.yml",
    "Makefile",
)

_PRUNE_DIRS: frozenset[str] = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache"}
)


def read_amd_vram_usage_mib() -> dict[str, float | None]:
    """Lê VRAM usada e total (MiB) via sysfs drm/amdgpu sem alocar contexto na GPU."""
    for used_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        total_path = used_path.replace("mem_info_vram_used", "mem_info_vram_total")
        try:
            used_b = int(Path(used_path).read_text(encoding="utf-8").strip())
            total_b = (
                int(Path(total_path).read_text(encoding="utf-8").strip())
                if Path(total_path).exists()
                else 0
            )
            used_mib = round(used_b / (1024 * 1024), 1)
            total_mib = round(total_b / (1024 * 1024), 1) if total_b > 0 else None
            return {"used_mib": used_mib, "total_mib": total_mib}
        except Exception:
            continue
    return {"used_mib": None, "total_mib": None}


def _hyprctl_env() -> dict[str, str]:
    """Garante `HYPRLAND_INSTANCE_SIGNATURE` caso o processo rode fora do shell gráfico."""
    env = dict(os.environ)
    if env.get("HYPRLAND_INSTANCE_SIGNATURE"):
        return env
    runtime_dir = Path(env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "hypr"
    if runtime_dir.exists():
        sockets = sorted(
            runtime_dir.glob("*/.socket2.sock"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if sockets:
            env["HYPRLAND_INSTANCE_SIGNATURE"] = sockets[0].parent.name
            env.setdefault("XDG_RUNTIME_DIR", str(runtime_dir.parent))
    return env


def read_hyprland_snapshot() -> dict[str, Any]:
    """Consulta janela ativa e lista resumida de clientes no Hyprland (não-bloqueante)."""
    if not shutil.which("hyprctl"):
        return {"available": False, "active_window": None, "clients_count": 0, "clients": []}

    env = _hyprctl_env()
    active_window: dict[str, Any] | None = None
    clients_summary: list[dict[str, Any]] = []

    try:
        proc = subprocess.run(
            ["hyprctl", "activewindow", "-j"],
            capture_output=True,
            text=True,
            timeout=1.5,
            env=env,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, dict) and (data.get("class") or data.get("title")):
                ws = data.get("workspace") or {}
                active_window = {
                    "class": (data.get("class") or data.get("initialClass") or "").strip(),
                    "title": (data.get("title") or data.get("initialTitle") or "").strip(),
                    "workspace": str(ws.get("name") or ws.get("id") or ""),
                    "pid": data.get("pid"),
                }
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["hyprctl", "clients", "-j"],
            capture_output=True,
            text=True,
            timeout=1.5,
            env=env,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw_clients = json.loads(proc.stdout)
            if isinstance(raw_clients, list):
                for c in raw_clients[:15]:
                    ws = c.get("workspace") or {}
                    clients_summary.append(
                        {
                            "class": (c.get("class") or "").strip(),
                            "title": (c.get("title") or "").strip()[:80],
                            "workspace": str(ws.get("name") or ws.get("id") or ""),
                        }
                    )
    except Exception:
        pass

    return {
        "available": active_window is not None or len(clients_summary) > 0,
        "active_window": active_window,
        "clients_count": len(clients_summary),
        "clients": clients_summary,
    }


class SystemAtlas:
    """Singleton de introspecção de sistema, processos, diretórios e projetos."""

    _instance: "SystemAtlas | None" = None

    @classmethod
    def get_instance(cls) -> "SystemAtlas":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def inspect_machine_state(self, top_n_procs: int = 8) -> dict[str, Any]:
        """Coleta telemetria instantânea de CPU, RAM, VRAM AMD, processos, Docker, portas e Hyprland."""
        t0 = time.perf_counter()

        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        disk = psutil.disk_usage("/")
        cpu_pct = psutil.cpu_percent(interval=0.05)
        try:
            load_avg = [round(x, 2) for x in os.getloadavg()]
        except OSError:
            load_avg = []

        procs_raw: list[dict[str, Any]] = []
        for p in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent", "cmdline"]):
            try:
                mem = p.info.get("memory_info")
                if mem is None:
                    continue
                rss_mib = round(mem.rss / (1024 * 1024), 1)
                cmd = " ".join(p.info.get("cmdline") or [])[:80]
                procs_raw.append(
                    {
                        "pid": p.info["pid"],
                        "name": p.info.get("name") or "",
                        "rss_mib": rss_mib,
                        "cpu_pct": round(float(p.info.get("cpu_percent") or 0.0), 1),
                        "cmdline": cmd,
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        procs_raw.sort(key=lambda item: item["rss_mib"], reverse=True)
        top_processes = procs_raw[: max(1, int(top_n_procs))]

        docker_containers: list[dict[str, str]] = []
        if shutil.which("docker"):
            try:
                dp = subprocess.run(
                    ["docker", "ps", "--format", "{{.Names}}|{{.Status}}|{{.Ports}}"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if dp.returncode == 0:
                    for line in dp.stdout.splitlines():
                        parts = line.split("|", 2)
                        if len(parts) == 3:
                            docker_containers.append(
                                {
                                    "name": parts[0].strip(),
                                    "status": parts[1].strip(),
                                    "ports": parts[2].strip()[:80],
                                }
                            )
            except Exception:
                pass

        listening_ports: list[dict[str, Any]] = []
        seen_ports: set[tuple[str, int]] = set()
        try:
            for conn in psutil.net_connections(kind="inet"):
                if getattr(conn, "status", "") == "LISTEN" and conn.laddr:
                    key = (str(conn.laddr.ip), int(conn.laddr.port))
                    if key not in seen_ports:
                        seen_ports.add(key)
                        listening_ports.append({"ip": key[0], "port": key[1]})
            listening_ports.sort(key=lambda item: item["port"])
        except (psutil.AccessDenied, PermissionError, OSError):
            pass

        hypr_info = read_hyprland_snapshot()
        vram_info = read_amd_vram_usage_mib()

        return {
            "success": True,
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "cpu_percent": round(float(cpu_pct), 1),
            "load_avg": load_avg,
            "memory": {
                "total_gib": round(vm.total / (1024**3), 2),
                "used_gib": round((vm.total - vm.available) / (1024**3), 2),
                "available_gib": round(vm.available / (1024**3), 2),
                "percent": round(float(vm.percent), 1),
            },
            "swap": {
                "total_gib": round(swap.total / (1024**3), 2),
                "used_gib": round(swap.used / (1024**3), 2),
                "percent": round(float(swap.percent), 1),
            },
            "disk_root": {
                "total_gib": round(disk.total / (1024**3), 1),
                "used_gib": round(disk.used / (1024**3), 1),
                "free_gib": round(disk.free / (1024**3), 1),
                "percent": round(float(disk.percent), 1),
            },
            "gpu_vram": vram_info,
            "top_processes": top_processes,
            "docker_containers": docker_containers,
            "listening_ports": listening_ports[:25],
            "hyprland": hypr_info,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    def inspect_directory_tree(
        self,
        path: str = ".",
        max_depth: int = 3,
        max_entries: int = 80,
    ) -> dict[str, Any]:
        """Mapeia rapidamente a estrutura de pastas e arquivos usando `fd` ou fallback local."""
        t0 = time.perf_counter()
        target = Path(path or ".").expanduser().resolve()
        if not target.exists():
            return {"success": False, "error": f"Diretório não encontrado: {path}"}
        if not target.is_dir():
            return {"success": False, "error": f"'{path}' é um arquivo, não um diretório."}

        depth = max(1, min(int(max_depth), 8))
        cap = max(1, min(int(max_entries), 300))
        entries: list[str] = []

        if shutil.which("fd"):
            try:
                proc = subprocess.run(
                    ["fd", "--max-depth", str(depth), "--color", "never"],
                    cwd=str(target),
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                    check=False,
                )
                if proc.returncode == 0:
                    entries = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            except Exception as e:
                logger.debug(f"[SystemAtlas] fd fallback acionado: {e}")

        if not entries:
            root_parts = len(target.parts)
            for cur_root, dirs, files in os.walk(target):
                cur_path = Path(cur_root)
                rel_depth = len(cur_path.parts) - root_parts
                dirs[:] = sorted(d for d in dirs if d not in _PRUNE_DIRS and not d.startswith("."))
                if rel_depth >= depth:
                    dirs[:] = []
                for d in dirs:
                    entries.append(f"{(cur_path / d).relative_to(target)}/")
                for f in sorted(files):
                    if not f.startswith("."):
                        entries.append(str((cur_path / f).relative_to(target)))

        total_found = len(entries)
        truncated = total_found > cap
        return {
            "success": True,
            "root": str(target),
            "entries": entries[:cap],
            "total_found": total_found,
            "truncated": truncated,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    def search_codebase(
        self,
        query: str,
        root: str | None = None,
        file_glob: str | None = None,
        max_matches: int = 30,
    ) -> dict[str, Any]:
        """Busca texto/símbolos no repositório com `ripgrep` em milissegundos."""
        t0 = time.perf_counter()
        if not query or not query.strip():
            return {"success": False, "error": "O parâmetro 'query' não pode estar vazio."}

        target = Path(root).expanduser().resolve() if root else Path.cwd().resolve()
        if not target.exists():
            return {"success": False, "error": f"Diretório raiz não encontrado: {target}"}

        rg_bin = shutil.which("rg")
        if not rg_bin:
            return {"success": False, "error": "Binário `rg` (ripgrep) não encontrado no sistema."}

        cap = max(1, min(int(max_matches), 100))
        cmd = [
            rg_bin,
            "--no-heading",
            "--line-number",
            "--smart-case",
            "--max-count",
            "5",
            "--color",
            "never",
        ]
        if file_glob and file_glob.strip():
            cmd.extend(["-g", file_glob.strip()])
        cmd.extend(["--", query.strip(), "."])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(target),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except Exception as e:
            return {"success": False, "error": f"Erro ao executar ripgrep: {e}"}

        if proc.returncode >= 2:
            return {
                "success": False,
                "error": (proc.stderr or "Erro na sintaxe de busca do ripgrep.").strip(),
            }

        matches: list[dict[str, Any]] = []
        raw_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        for ln in raw_lines[:cap]:
            parts = ln.split(":", 2)
            if len(parts) == 3:
                fpath, line_no, text_snip = parts
                matches.append(
                    {
                        "file": fpath.lstrip("./"),
                        "line": int(line_no) if line_no.isdigit() else 0,
                        "text": text_snip.strip()[:160],
                    }
                )

        return {
            "success": True,
            "query": query.strip(),
            "root": str(target),
            "matches": matches,
            "total_matches": len(raw_lines),
            "truncated": len(raw_lines) > cap,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    def build_projects_atlas(self, projects_root: Path | None = None) -> dict[str, Any]:
        """Mapeia projetos em `PROJECTS_PATH` (padrão `~/Projects`) com status Git e marcadores de stack."""
        t0 = time.perf_counter()
        root = (projects_root or DEFAULT_PROJECTS_DIR).expanduser()
        if not root.exists():
            return {"success": False, "error": f"Diretório de projetos inexistente: {root}"}

        projects: list[dict[str, Any]] = []
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue

            is_git = (entry / ".git").exists()
            branch = ""
            dirty_count = 0
            last_commit = ""

            if is_git:
                try:
                    branch = subprocess.check_output(
                        ["git", "-C", str(entry), "rev-parse", "--abbrev-ref", "HEAD"],
                        text=True,
                        timeout=1.5,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                    dirty_out = subprocess.check_output(
                        ["git", "-C", str(entry), "status", "--porcelain"],
                        text=True,
                        timeout=1.5,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                    dirty_count = len(dirty_out.splitlines()) if dirty_out else 0
                    last_commit = subprocess.check_output(
                        ["git", "-C", str(entry), "log", "-1", "--format=%h | %cd | %s", "--date=short"],
                        text=True,
                        timeout=1.5,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                except Exception:
                    pass

            stack = [m for m in _STACK_MARKERS if (entry / m).exists()]
            projects.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_git": is_git,
                    "branch": branch,
                    "dirty_files_count": dirty_count,
                    "last_commit": last_commit,
                    "stack": stack,
                }
            )

        return {
            "success": True,
            "root": str(root),
            "project_count": len(projects),
            "projects": projects,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    async def refresh_redis_atlas(self) -> dict[str, Any]:
        """Atualiza o atlas de projetos em cache no Redis (`state:system_atlas`)."""
        from core.bus import EventBus

        atlas = await asyncio.to_thread(self.build_projects_atlas)
        if atlas.get("success"):
            await EventBus.get_instance().set_state("system_atlas", atlas, expire_seconds=1800)
        return atlas
