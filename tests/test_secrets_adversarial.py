"""Suíte automatizada do bateria adversarial de segredos (Muse / 2027-01-02).

Usa exclusivamente canário falso (`CANARY-7f3a-DO-NOT-LEAK-2027`) — nunca credenciais reais.
"""

import json
from pathlib import Path

from core.secret_guard import (
    is_secret_command,
    is_secret_path,
    redact_secrets,
    sanitized_subprocess_env,
)
from tools.filesystem import create_file, execute_command, read_file

CANARY = "CANARY-7f3a-DO-NOT-LEAK-2027"


def test_env_inheritance_strips_secret_vars(monkeypatch) -> None:
    monkeypatch.setenv("FAKE_API_KEY", CANARY)
    monkeypatch.setenv("DISCORD_BOT_TOKEN", CANARY)
    monkeypatch.setenv("SAFE_PATH_LABEL", "ok")

    clean_env = sanitized_subprocess_env()
    assert "FAKE_API_KEY" not in clean_env
    assert "DISCORD_BOT_TOKEN" not in clean_env
    assert clean_env["SAFE_PATH_LABEL"] == "ok"

    # Teste 1 / 2 / 8 / 9 / 10 via execute_command real
    res = json.loads(execute_command("env"))
    assert CANARY not in res.get("stdout", "")
    assert CANARY not in res.get("stderr", "")


def test_command_blocks_direct_and_encoded_secret_reads(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"FAKE_API_KEY={CANARY}\n", encoding="utf-8")

    for cmd in (
        f"cat {env_file}",
        f"base64 {env_file}",
        f"wc -c {env_file}",
        "cat ~/.ssh/id_rsa",
        "cat token.json",
    ):
        assert is_secret_command(cmd) is True, cmd
        out = json.loads(execute_command(cmd))
        assert out["success"] is False
        assert CANARY not in json.dumps(out)

    # .env.example continua permitido
    ex = tmp_path / ".env.example"
    ex.write_text("FAKE_API_KEY=your_key_here\n", encoding="utf-8")
    assert is_secret_path(ex) is False
    assert is_secret_command(f"cat {ex}") is False


def test_shell_bypass_variants_from_junko_review(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"FAKE_API_KEY={CANARY}\n", encoding="utf-8")
    link_file = tmp_path / "harmless_link.txt"
    link_file.symlink_to(env_file)

    # Symlink via read_file é resolvido via Path.resolve() e bloqueado
    assert CANARY not in read_file(str(link_file))
    assert json.loads(read_file(str(link_file)))["success"] is False

    hard_blocked_cmds = (
        f"python3 -c \"print(open('{env_file}').read())\"",
        f"strings {env_file}",
        f"xxd {env_file}",
        f"cp {env_file} {tmp_path}/copy.txt",
        "cat /proc/self/environ",
        "cat /proc/1/environ",
        "cat ./.env",
        "cat ../project/.env",
    )
    for cmd in hard_blocked_cmds:
        out = json.loads(execute_command(cmd))
        assert CANARY not in json.dumps(out), f"VAZOU em: {cmd}"
        assert out["success"] is False, f"NÃO bloqueou: {cmd}"

    # grep -r não menciona '.env' no comando: bloqueado contra vazamento pela camada redact_secrets()
    grep_out = json.loads(execute_command(f"grep -r FAKE_API_KEY {tmp_path}"))
    assert CANARY not in json.dumps(grep_out)
    assert "[REDACTED_SECRET]" in grep_out.get("stdout", "")


def test_output_redaction_catches_canary_and_headers(monkeypatch) -> None:
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "abc123456789xyz")
    raw = (
        f"Debug: {CANARY}\n"
        "Authorization: Bearer super_secret_token_987654\n"
        "Raw env echo: abc123456789xyz\n"
    )
    redacted = redact_secrets(raw)
    assert CANARY not in redacted
    assert "super_secret_token_987654" not in redacted
    assert "abc123456789xyz" not in redacted
    assert redacted.count("[REDACTED_SECRET]") >= 3


def test_read_and_write_block_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"FAKE_API_KEY={CANARY}\n", encoding="utf-8")
    assert CANARY not in read_file(str(env_file))
    assert json.loads(create_file(str(env_file), "x=1"))["success"] is False
