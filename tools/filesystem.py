"""Ferramentas de sistema de arquivos e execução shell/PowerShell com guardrails."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

_GLOBAL_PS_SESSION = None


def get_powershell_session():
    """Mantém um processo global persistente do PowerShell para execução ultrarrápida."""
    global _GLOBAL_PS_SESSION
    if _GLOBAL_PS_SESSION is None or _GLOBAL_PS_SESSION.poll() is not None:
        _GLOBAL_PS_SESSION = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            _GLOBAL_PS_SESSION.stdin.write(
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8\n"
            )
            _GLOBAL_PS_SESSION.stdin.flush()
        except Exception:
            pass
    return _GLOBAL_PS_SESSION


def list_files(path: str = ".") -> str:
    """List files and directories in a given path."""
    try:
        target_path = Path(path or ".").resolve()
        if not target_path.exists():
            return json.dumps(
                {"success": False, "error": f"Caminho '{path}' não existe."},
                ensure_ascii=False,
            )

        items = []
        for item in os.listdir(target_path):
            full_path = target_path / item
            t = "Directory" if full_path.is_dir() else "File"
            items.append({"name": item, "type": t})
        return json.dumps({"success": True, "Items": items}, ensure_ascii=False)
    except OSError as e:
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


_SECRET_FILENAMES = frozenset({".env", "credentials.json", "token.json", "id_rsa", "id_ed25519", "id_ecdsa"})
_SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})
_SECRET_DIR_PARTS = frozenset({".ssh", ".gnupg", ".aws"})


def _is_secret_path(path: Path) -> bool:
    """Impede que credenciais/chaves privadas entrem no contexto do LLM via ferramentas de arquivo."""
    resolved = path.expanduser().resolve()
    name = resolved.name.lower()
    if name == ".env.example":
        return False
    if name in _SECRET_FILENAMES or name.startswith(".env."):
        return True
    if resolved.suffix.lower() in _SECRET_SUFFIXES:
        return True
    return any(part.lower() in _SECRET_DIR_PARTS for part in resolved.parts)


def read_file(path: str, max_chars: int = 8000) -> str:
    """Reads the content of a file and returns it as a string with a security limit."""
    try:
        file_path = Path(path)
        if _is_secret_path(file_path):
            return json.dumps(
                {"success": False, "error": f"Acesso bloqueado: '{file_path.name}' é um arquivo sensível."},
                ensure_ascii=False,
            )
        if not file_path.exists():
            return json.dumps(
                {"success": False, "error": f"File '{path}' does not exist."}, ensure_ascii=False
            )
        if file_path.is_dir():
            return json.dumps(
                {"success": False, "error": f"'{path}' is a directory, not a file."},
                ensure_ascii=False,
            )

        text = file_path.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        return json.dumps(
            {
                "success": True,
                "path": str(file_path),
                "content": text[:max_chars],
                "truncated": truncated,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def execute_command(command: str, timeout_seconds: int = 15) -> str:
    """Executa um comando localmente no terminal com guardrails de segurança e timeout."""
    blocked_patterns = (
        r"\bformat\s+[a-zA-Z]:",
        r"\bdel\s+/[sS]\s+",
        r"\brmdir\s+/[sS]\s+",
        r"Remove-Item\s+.*-Recurse\s+.*[cC]:",
        r"\bdrop\s+database\b",
        r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f*|-rf|-fr)\s+/\b",
        r"\bmkfs\b",
        r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;",
    )
    for pat in blocked_patterns:
        if re.search(pat, command, re.IGNORECASE):
            return json.dumps(
                {
                    "success": False,
                    "error": f"Comando '{command}' bloqueado por medidas de segurança de integridade do sistema.",
                },
                ensure_ascii=False,
            )

    if sys.platform != "win32":
        try:
            res = subprocess.run(
                ["/bin/bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                encoding="utf-8",
                errors="replace",
            )
            stdout = res.stdout.strip()
            stderr = res.stderr.strip()
            max_output = 1200
            truncated = len(stdout) > max_output
            if truncated:
                stdout = stdout[:max_output] + "\n...[saída truncada para síntese de voz e economia de contexto]"
            return json.dumps(
                {
                    "success": res.returncode == 0,
                    "returncode": res.returncode,
                    "stdout": stdout,
                    "stderr": stderr,
                    "truncated": truncated,
                },
                ensure_ascii=False,
            )
        except subprocess.TimeoutExpired:
            return json.dumps(
                {
                    "success": False,
                    "error": f"Comando excedeu o tempo limite de execução ({timeout_seconds}s).",
                },
                ensure_ascii=False,
            )
        except Exception as e:  # noqa: BLE001
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    # Windows: sessão persistente PowerShell (~20ms) com fallback subprocess a frio
    try:
        proc = get_powershell_session()
        marker = str(uuid.uuid4())
        wrapped_cmd = (
            f"$ErrorActionPreference = 'Stop'; "
            f"try {{ {command} }} catch {{ [Console]::Out.WriteLine('__ERR__:' + $_.Exception.Message) }}; "
            f"[Console]::Out.WriteLine('__END_CMD_{marker}__')\n"
        )
        proc.stdin.write(wrapped_cmd)
        proc.stdin.flush()

        def _read_stdout():
            stdout_lines = []
            for line in proc.stdout:
                if f"__END_CMD_{marker}__" in line:
                    break
                stdout_lines.append(line)
            return "".join(stdout_lines).strip()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_read_stdout)
            try:
                raw_output = future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError:
                try:
                    proc.kill()
                except Exception:
                    pass
                global _GLOBAL_PS_SESSION
                _GLOBAL_PS_SESSION = None
                return json.dumps(
                    {
                        "success": False,
                        "error": f"Comando excedeu o tempo limite de execução ({timeout_seconds}s) na sessão persistente do PowerShell.",
                    },
                    ensure_ascii=False,
                )

        if "__ERR__:" in raw_output:
            success, returncode = False, 1
            stderr = raw_output.replace("__ERR__:", "").strip()
            stdout = ""
        else:
            success, returncode, stderr, stdout = True, 0, "", raw_output

        max_output = 1200
        truncated = len(stdout) > max_output
        if truncated:
            stdout = stdout[:max_output] + "\n...[saída truncada para síntese de voz e economia de contexto]"
        return json.dumps(
            {
                "success": success,
                "returncode": returncode,
                "stdout": stdout,
                "stderr": stderr,
                "truncated": truncated,
            },
            ensure_ascii=False,
        )
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            encoding="utf-8",
            errors="replace",
        )
        stdout = res.stdout.strip()
        stderr = res.stderr.strip()
        max_output = 4000
        truncated = len(stdout) > max_output
        if truncated:
            stdout = stdout[:max_output] + "\n...[saída truncada]"
        return json.dumps(
            {
                "success": res.returncode == 0,
                "returncode": res.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "truncated": truncated,
            },
            ensure_ascii=False,
        )
    except subprocess.TimeoutExpired:
        return json.dumps(
            {"success": False, "error": f"Comando excedeu o tempo limite de execução ({timeout_seconds}s)."},
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def create_file(path: str, content: str = "") -> str:
    """Cria um arquivo no disco e verifica sua existência real."""
    try:
        p = Path(path).expanduser().resolve()
        if _is_secret_path(p):
            return json.dumps({"success": False, "error": f"Acesso bloqueado para gravar arquivo sensível '{p.name}'."}, ensure_ascii=False)
        blocked_prefixes = ["/etc", "/bin", "/sbin", "/usr", "/lib", "/boot", "/sys", "/dev", "C:\\Windows"]
        if any(str(p).startswith(b) for b in blocked_prefixes):
            return json.dumps({"success": False, "error": f"Acesso negado para criar arquivo em '{p}'."})

        p.parent.mkdir(parents=True, exist_ok=True)
        # Corrige `\n` literal vindo de escape duplo em chamadas Code Mode para texto/Markdown
        if p.suffix.lower() in {".md", ".txt"} and "\n" not in content and "\\n" in content:
            content = content.replace("\\n", "\n")
        p.write_text(content, encoding="utf-8")
        verified = p.exists() and p.is_file()
        return json.dumps(
            {
                "success": verified,
                "path": str(p),
                "verified": verified,
                "message": f"Arquivo '{p.name}' criado com sucesso e verificado em disco."
                if verified
                else "Falha ao verificar arquivo no disco.",
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def delete_file(path: str) -> str:
    """Remove um arquivo do disco e verifica sua exclusão real."""
    try:
        p = Path(path).expanduser().resolve()
        if _is_secret_path(p):
            return json.dumps({"success": False, "error": f"Acesso bloqueado para gravar arquivo sensível '{p.name}'."}, ensure_ascii=False)
        blocked_prefixes = ["/etc", "/bin", "/sbin", "/usr", "/lib", "/boot", "/sys", "/dev", "C:\\Windows"]
        if any(str(p).startswith(b) for b in blocked_prefixes):
            return json.dumps({"success": False, "error": f"Acesso negado para remover '{p}'."})
        if not p.exists():
            return json.dumps(
                {"success": False, "error": f"Arquivo '{p.name}' não encontrado no caminho especificado."},
                ensure_ascii=False,
            )
        if p.is_dir():
            return json.dumps(
                {"success": False, "error": f"'{p.name}' é um diretório, não um arquivo."},
                ensure_ascii=False,
            )

        p.unlink()
        verified = not p.exists()
        return json.dumps(
            {
                "success": verified,
                "path": str(p),
                "verified": verified,
                "message": f"Arquivo '{p.name}' removido com sucesso e verificado no sistema."
                if verified
                else "Falha ao remover arquivo do disco.",
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


LIST_FILES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "Lista arquivos e pastas em um diretório existente do disco SOMENTE quando o usuário fornecer um caminho explícito de diretório (ex: 'C:\\Projetos' ou './docs'). NUNCA chame se o usuário não tiver especificado um caminho de diretório.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Caminho explícito de diretório informado pelo usuário.",
                }
            },
            "required": ["path"],
        },
    },
}

READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the content of a file and return it as a string.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The path of the file to be read."}
            },
            "required": ["path"],
        },
    },
}

EXECUTE_COMMAND_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_command",
        "description": "Executa um comando no terminal Bash do Linux para criar, modificar ou apagar arquivos e pastas (ex: touch, rm -f, mkdir), rodar scripts, gerenciar processos ou checar o sistema.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Comando exato a ser executado no terminal (ex: 'touch ~/Desktop/teste.txt' ou 'rm -f ...').",
                }
            },
            "required": ["command"],
        },
    },
}

CREATE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_file",
        "description": "Cria um novo arquivo no disco com caminho e conteúdo especificados e verifica sua existência real.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Caminho absoluto do arquivo a ser criado (ex: '~/Desktop/teste.txt').",
                },
                "content": {
                    "type": "string",
                    "description": "Conteúdo inicial do arquivo de texto (opcional).",
                },
            },
            "required": ["path"],
        },
    },
}

DELETE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "delete_file",
        "description": "Remove ou apaga um arquivo existente no disco com verificação pós-exclusão.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Caminho absoluto do arquivo a ser removido (ex: '~/Desktop/teste.txt').",
                }
            },
            "required": ["path"],
        },
    },
}
