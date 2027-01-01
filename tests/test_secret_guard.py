"""Testes unitários de bloqueio de segredos em `tools/filesystem.py`."""

import json
from pathlib import Path

from tools.filesystem import create_file, read_file


def test_read_and_create_block_secret_files(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SECRET_KEY=supersecret\n", encoding="utf-8")

    r_env = json.loads(read_file(str(env_file)))
    assert r_env["success"] is False
    assert "sensível" in r_env["error"]

    ex_file = tmp_path / ".env.example"
    ex_file.write_text("SECRET_KEY=change-me\n", encoding="utf-8")
    r_ex = json.loads(read_file(str(ex_file)))
    assert r_ex["success"] is True

    token_file = tmp_path / "token.json"
    token_file.write_text("{}", encoding="utf-8")
    assert json.loads(read_file(str(token_file)))["success"] is False

    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    key_file = ssh_dir / "config"
    key_file.write_text("Host x\n", encoding="utf-8")
    assert json.loads(read_file(str(key_file)))["success"] is False

    w_env = json.loads(create_file(str(env_file), "HACKED=1"))
    assert w_env["success"] is False
