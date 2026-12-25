"""The user's own network designs (PyTorch code), usable as an alternative to nnU-Net's network."""
from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

from . import config
from .imaging import ImageProblem

MAX_BYTES = 50 * 1024 * 1024


def _slug(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9]", "", name) or "Model"
    root = config.workspace().custom_models
    slug, i = base[:30], 2
    while (root / slug).exists():
        slug, i = f"{base[:28]}{i}", i + 1
    return slug


def python_files(source: Path) -> list[str]:
    """Files that define at least one class, without running any of them."""
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*.py") if "__pycache__" not in p.parts)
    base = source.parent if source.is_file() else source
    out = []
    for p in files[:500]:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        if any(isinstance(n, ast.ClassDef) for n in ast.walk(tree)):
            out.append(p.relative_to(base).as_posix())
    return out


def add(source: Path, main_file: str, name: str) -> str:
    """Copy the code into the workspace. Returns the model's short name."""
    if not source.exists():
        raise ImageProblem("err.folder_missing")
    slug = _slug(name or source.stem)
    code = config.workspace().custom_models / slug / "code"
    if source.is_file():
        if source.suffix != ".py":
            raise ImageProblem("err.model_not_python")
        code.mkdir(parents=True)
        # A name that can be imported whatever the file was called.
        clean = re.sub(r"\W", "_", source.stem, flags=re.ASCII) or "model"
        shutil.copyfile(source, code / f"{clean}.py")
        main_file = f"{clean}.py"
    else:
        files = [p for p in source.rglob("*.py") if "__pycache__" not in p.parts]
        if not files or sum(p.stat().st_size for p in files) > MAX_BYTES:
            raise ImageProblem("err.model_not_python")
        # Keep the folder's own name: code often imports itself as "my_models.something".
        inner = code / source.name if re.fullmatch(r"[A-Za-z_]\w*", source.name) else code / "network"
        for p in files:
            out = inner / p.relative_to(source)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)
        main_file = f"{inner.name}/{main_file}"
    config.write_json(code.parent / "model.json", {
        "slug": slug, "name": name or source.stem, "file": main_file, "class_name": "", "classes": [],
        "learning_rate": 0.01, "extra": {}, "checked": False, "d2": None, "d3": None})
    return slug


def get(slug: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9]+", slug or ""):
        raise ImageProblem("err.no_such_model")
    data = config.read_json(config.workspace().custom_models / slug / "model.json")
    if not data:
        raise ImageProblem("err.no_such_model")
    return data


def update(slug: str, **changes) -> dict:
    data = {**get(slug), **changes}
    config.write_json(config.workspace().custom_models / slug / "model.json", data)
    return data


def list_all() -> list[dict]:
    return [d for p in sorted(config.workspace().custom_models.glob("*/model.json")) if (d := config.read_json(p))]


def delete(slug: str) -> None:
    get(slug)
    shutil.rmtree(config.workspace().custom_models / slug)
