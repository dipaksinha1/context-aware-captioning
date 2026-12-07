"""Minimal .env support so HF_TOKEN can live in a file instead of the shell or the UI."""
import os
from pathlib import Path

ENV_FILE = Path(".env")


def _parse(line):
    key, sep, value = line.strip().removeprefix("export ").partition("=")
    if not sep or not key or key.startswith("#"):
        return None
    return key.strip(), value.strip().strip("'\"")


def load_env(path=ENV_FILE):
    """Copy non-empty values from .env into os.environ; the file wins over the shell."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if (pair := _parse(line)) and pair[1]:
            os.environ[pair[0]] = pair[1]


def save_env(key, value, path=ENV_FILE):
    """Set one key in .env, keeping other lines, and apply it to this process."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    entry = f"{key}={value}"
    for i, line in enumerate(lines):
        if (pair := _parse(line)) and pair[0] == key:
            lines[i] = entry
            break
    else:
        lines.append(entry)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if value:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)
