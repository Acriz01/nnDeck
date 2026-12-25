"""Plugins: small Python files that add measurements, corrections or export formats.

A plugin is a folder with ``plugin.json`` and ``plugin.py``. It may define any of

    def process(ctx):  change ctx.segmentation after the model (return the new array)
    def measure(ctx, lesion):  extra columns for one lesion (return a dict)
    def export(ctx, folder):  write files for one case into ``folder``

See docs/plugins.md. Plugins are normal programs with full access to this computer, so
nothing runs before the user switches a plugin on.
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, imaging
from .imaging import ImageProblem

API_VERSION = 1
_ID = re.compile(r"^[a-z0-9_]{2,40}$")
_loaded: dict[str, object] = {}


@dataclass
class Context:
    """What a plugin gets to see of a case. No file names and no patient data."""
    case: str
    image: np.ndarray
    segmentation: np.ndarray
    confidence: np.ndarray | None
    spacing: tuple[float, float, float]
    affine: np.ndarray
    labels: dict[int, str]
    lesions: list[dict] = field(default_factory=list)
    language: str = "en"               # en, zh-Hant or zh-Hans, for names of new columns


def _roots() -> list[Path]:
    return [config.ROOT / "plugins", config.USERDATA / "plugins"]


def list_all() -> list[dict]:
    enabled = set(config.load()["plugins_enabled"])
    out = {}
    for root in _roots():
        for p in sorted(root.glob("*/plugin.json")):
            meta = config.read_json(p)
            if not meta or not _ID.match(str(meta.get("id", ""))) or meta["id"] != p.parent.name:
                continue
            out[meta["id"]] = {
                "id": meta["id"], "name": meta.get("name", meta["id"]), "description": meta.get("description", ""),
                "version": str(meta.get("version", "")), "author": meta.get("author", ""),
                "compatible": meta.get("api") == API_VERSION, "enabled": meta["id"] in enabled,
                "bundled": root == config.ROOT / "plugins", "folder": str(p.parent)}
    return list(out.values())


def install(source: Path) -> str:
    """From a folder or a zip. The plugin stays switched off."""
    with imaging.ascii_tmp(config.workspace().tmp) as tmp:
        if source.is_file() and source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as z:
                root = tmp.resolve()
                if any(root not in (tmp / m.filename).resolve().parents for m in z.infolist() if not m.is_dir()):
                    raise ImageProblem("err.bad_zip")
                z.extractall(tmp)
            found = next(iter(sorted(tmp.rglob("plugin.json"), key=lambda p: len(p.parts))), None)
        else:
            found = source / "plugin.json" if (source / "plugin.json").is_file() else None
        meta = config.read_json(found) if found else None
        if not meta or not _ID.match(str(meta.get("id", ""))) or not (found.parent / "plugin.py").is_file():
            raise ImageProblem("err.not_a_plugin")
        target = config.USERDATA / "plugins" / meta["id"]
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(found.parent, target, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    set_enabled(meta["id"], False)
    return meta["id"]


def remove(plugin_id: str) -> None:
    p = next((x for x in list_all() if x["id"] == plugin_id), None)
    if not p or p["bundled"]:
        raise ImageProblem("err.plugin_bundled")
    set_enabled(plugin_id, False)
    shutil.rmtree(p["folder"], ignore_errors=True)


def set_enabled(plugin_id: str, on: bool) -> None:
    enabled = [p for p in config.load()["plugins_enabled"] if p != plugin_id]
    config.save({"plugins_enabled": enabled + ([plugin_id] if on else [])})
    _loaded.pop(plugin_id, None)


def _module(p: dict):
    if p["id"] not in _loaded:
        name = f"nndeck_plugin_{p['id']}"
        spec = importlib.util.spec_from_file_location(name, Path(p["folder"]) / "plugin.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _loaded[p["id"]] = module
    return _loaded[p["id"]]


def _active(hook: str):
    for p in list_all():
        if p["enabled"] and p["compatible"]:
            yield p, hook


def call(hook: str, log, *args):
    """Run a hook in every active plugin. A broken plugin is reported and skipped."""
    for p, _ in _active(hook):
        try:
            fn = getattr(_module(p), hook, None)
            if fn:
                yield p["id"], fn(*args)
        except Exception:                            # noqa: BLE001 - foreign code
            log(f"[plugin {p['id']}] {traceback.format_exc()}")
            yield p["id"], ImageProblem("err.plugin", name=p["id"])


def text(value, language: str) -> str:
    """Names may be plain text or {"en": ..., "zh-Hant": ...}."""
    if isinstance(value, dict):
        return value.get(language) or value.get("en") or next(iter(value.values()), "")
    return str(value)
