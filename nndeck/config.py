"""Where nnDeck keeps things, and the user's settings.

Three places, on purpose kept apart:

* the program folder (this repository or the unpacked zip),
* ``userdata/`` in the program folder: settings, API token, engine environments,
* the workspace: datasets, trained models, analyses. nnU-Net cannot use paths with
  non-ASCII characters on Windows, so the workspace always gets an ASCII-only path,
  even when nnDeck itself sits in a folder with a Chinese name.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
from pathlib import Path

APP_NAME = "nnDeck"
ROOT = Path(__file__).resolve().parent.parent
USERDATA = Path(os.environ.get("NNDECK_USERDATA", ROOT / "userdata"))
WEB = ROOT / "web"
RUNNER = ROOT / "engine_runner"

DEFAULTS = {
    "language": "",              # "" = follow the system
    "theme": "light",            # light | dark
    "workspace": "",             # "" = pick one automatically
    "linked_folders": [],        # read-only nnU-Net folders: [{"id", "name", "path"}]
    "engine_python": "",         # "" = the engine nnDeck installed itself
    "plugins_enabled": [],
    "lesion_min_mm3": 10.0,
    "lesion_merge_mm": 0.0,
    "llm": {
        "enabled": False,
        "base_url": "http://127.0.0.1:1234/v1",   # LM Studio's default
        "model": "",
        "api_key": "",
    },
    "external_api": {
        "enabled": False,        # HTTP API and MCP for other programs
        "allow_actions": False,  # may they start or stop work, or only read
    },
    "accepted_research_use": False,
}

_lock = threading.RLock()


def is_ascii(path: str | os.PathLike) -> bool:
    return str(path).isascii()


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        elif key in base:
            out[key] = value
    return out


def write_json(path: Path, data, ascii_only: bool = False) -> None:
    """Write next to the target and swap, so a crash never leaves half a file.

    ``ascii_only`` is for files nnU-Net reads: outside nnDeck it opens them with the system's
    encoding, which on a Chinese Windows is not UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=ascii_only, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load() -> dict:
    with _lock:
        return _merge(DEFAULTS, read_json(USERDATA / "settings.json", {}) or {})


def save(changes: dict) -> dict:
    with _lock:
        merged = _merge(load(), changes)
        write_json(USERDATA / "settings.json", merged)
        return merged


def default_workspace() -> Path:
    candidate = ROOT / "workspace"
    if is_ascii(candidate) or os.name != "nt":
        return candidate
    # The program folder has non-ASCII characters: use the root of the same drive.
    return Path(ROOT.anchor) / "nnDeck_workspace"


class Workspace:
    """Folder layout. Everything nnDeck writes for the user's work is below ``base``."""

    def __init__(self, base: Path):
        self.base = Path(base)
        self.raw = self.base / "nnUNet_raw"
        self.preprocessed = self.base / "nnUNet_preprocessed"
        self.results = self.base / "nnUNet_results"
        self.custom_models = self.base / "custom_models"
        self.trainers = self.base / "ext_trainers"
        self.analyses = self.base / "analyses"
        self.jobs = self.base / "jobs"
        self.private = self.base / "private"      # source names; never leaves this computer
        self.tmp = self.base / "tmp"

    def ensure(self) -> "Workspace":
        for p in (self.raw, self.preprocessed, self.results, self.custom_models, self.trainers,
                  self.analyses, self.jobs, self.private, self.tmp):
            p.mkdir(parents=True, exist_ok=True)
        return self


def workspace() -> Workspace:
    chosen = load()["workspace"]
    return Workspace(Path(chosen) if chosen else default_workspace()).ensure()


def api_token() -> str:
    """Token for other programs (HTTP API, MCP). Created once, can be renewed."""
    path = USERDATA / "api_token.txt"
    with _lock:
        try:
            token = path.read_text(encoding="ascii").strip()
            if token:
                return token
        except OSError:
            pass
        return renew_api_token()


def renew_api_token() -> str:
    token = secrets.token_urlsafe(32)
    path = USERDATA / "api_token.txt"
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token, encoding="ascii")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return token
