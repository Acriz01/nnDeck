"""Trained models and how well they did, read from nnU-Net's own files.

A model is addressed as ``<source>~<dataset folder>~<model folder>``. Works for models
trained in nnDeck and for linked, read-only nnU-Net folders alike.
"""
from __future__ import annotations

import functools
import math
import os
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import config, datasets, imaging, lesions
from .imaging import ImageProblem

_MODEL = re.compile(r"^[\w.+-]+__[\w.+-]+__[\w.+-]+$")


def _folder(key: str) -> tuple[datasets.Source, str, Path]:
    try:
        sid, ds, model = key.split("~")
    except ValueError:
        raise ImageProblem("err.no_such_model") from None
    if not datasets._DS.match(ds) or not _MODEL.match(model):
        raise ImageProblem("err.no_such_model")
    for s in datasets.sources():
        if s.id == sid:
            for base in s.results:
                if (base / ds / model).is_dir():
                    return s, ds, base / ds / model
    raise ImageProblem("err.no_such_model")


def folder(key: str) -> Path:
    return _folder(key)[2]


def _checkpoint(fold: Path) -> bool:
    return any((fold / f"checkpoint_final.{e}").is_file() for e in ("safetensors", "pth"))


@functools.lru_cache(maxsize=2000)
def _epochs_in_log(log: Path, _changed: int) -> int | None:
    """Last epoch in a training log, plus one because nnU-Net counts from zero."""
    last = None
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.search(r": Epoch (\d+)\s*$", line)
                if m:
                    last = int(m[1]) + 1
    except OSError:
        pass
    return last


def _epochs(trainer: str, path: Path) -> int | None:
    """How long a model was trained. A trainer's name often does not say, and guessing nnU-Net's
    1000 would be wrong for many, so the log decides. None when nothing is known."""
    m = re.search(r"_(\d+)epochs", trainer)
    if m:
        return int(m[1])
    for fold in sorted(path.glob("fold_*")):
        found = [_epochs_in_log(p, p.stat().st_mtime_ns) for p in fold.glob("training_log_*.txt")]
        if any(found):
            return max(x for x in found if x)
    return 1000 if trainer == "nnUNetTrainer" else None


def describe(key: str) -> dict:
    s, ds, path = _folder(key)
    trainer, plans, configuration = path.name.split("__", 2)
    folds = sorted(p.name[5:] for p in path.glob("fold_*") if p.is_dir())
    ready = [f for f in folds if _checkpoint(path / f"fold_{f}")]
    checked = [f for f in folds if (path / f"fold_{f}" / "validation" / "summary.json").is_file()]
    dice = []
    for f in checked:
        data = config.read_json(path / f"fold_{f}" / "validation" / "summary.json", {})
        v = (data.get("foreground_mean") or {}).get("Dice")
        if v is not None and not math.isnan(v):
            dice.append(v)
    meta = config.read_json(path / "nndeck.json", {}) or {}
    ds_meta = config.read_json(path / "dataset.json", {}) or {}
    return {
        "key": key, "source": s.id, "source_name": s.name, "read_only": s.read_only, "dataset_folder": ds,
        "dataset_name": ds_meta.get("display_name") or ds_meta.get("name") or ds[11:],
        "trainer": trainer, "plans": plans, "configuration": configuration,
        "name": meta.get("name", ""), "network": meta.get("network", ""), "parameters": meta.get("parameters"),
        "epochs": meta.get("epochs") or _epochs(trainer, path),
        "folds_ready": ready, "folds_checked": checked,
        "dice": round(sum(dice) / len(dice), 4) if dice else None,
        "labels": datasets._labels(ds_meta),
        "channels": list((ds_meta.get("channel_names") or {}).values()),
        "lesions": lesion_summary(key),
    }


def list_all(dataset_folder: str | None = None) -> list[dict]:
    out = []
    for s in datasets.sources():
        for base in s.results:
            if not base.is_dir():
                continue
            for ds in sorted(base.iterdir()):
                if not datasets._DS.match(ds.name) or (dataset_folder and ds.name != dataset_folder):
                    continue
                for m in sorted(ds.iterdir()):
                    if m.is_dir() and _MODEL.match(m.name) and (m / "plans.json").is_file():
                        out.append(describe(f"{s.id}~{ds.name}~{m.name}"))
    return out


def _case_name(path_text: str) -> str:
    # Files written on Windows and read elsewhere, or the other way round.
    name = PureWindowsPath(path_text).name if "\\" in path_text else PurePosixPath(path_text).name
    return imaging.stem(name)


def per_case(key: str) -> dict:
    """Dice for every checked case. ``why`` explains a zero, which can mean very different things."""
    path = folder(key)
    cases = {}
    for summary in sorted(path.glob("fold_*/validation/summary.json")):
        fold = summary.parent.parent.name[5:]
        data = config.read_json(summary, {})
        for row in data.get("metric_per_case", []):
            values = {}
            for label, m in row["metrics"].items():
                d = m.get("Dice")
                d = None if d is None or math.isnan(d) else round(float(d), 4)
                why = ""
                if d == 0:
                    why = "empty" if m.get("n_pred") == 0 else "no_annotation" if m.get("n_ref") == 0 else "elsewhere"
                values[label] = {"dice": d, "why": why}
            present = [v["dice"] for v in values.values() if v["dice"] is not None]
            cases[_case_name(row["prediction_file"])] = {
                "fold": fold, "labels": values, "dice": round(sum(present) / len(present), 4) if present else None}
    return cases


def prediction_path(key: str, case: str, confidence: bool = False) -> Path:
    datasets._check_name(case)
    for p in folder(key).glob("fold_*/validation"):
        for end in imaging.NIFTI:
            f = (p / "confidence" if confidence else p) / f"{case}{end}"
            if f.is_file():
                return f
    raise ImageProblem("err.no_prediction", case=case)


# ------------------------------------------------------------------ lesion level

def _lesion_file(key: str) -> Path:
    # Not next to the model, because linked folders are never written to.
    return config.workspace().base / "cache" / "lesions" / (key.replace("~", "__") + ".json")


def lesion_summary(key: str) -> dict | None:
    data = config.read_json(_lesion_file(key))
    return data["labels"] if data else None


def evaluate_lesions(key: str, progress) -> dict:
    """Count found, missed and falsely reported lesions over all checked cases."""
    s, ds, path = _folder(key)
    meta = config.read_json(path / "dataset.json", {}) or {}
    labels = datasets._labels(meta)
    settings = config.load()
    cases = sorted(per_case(key))
    collected: dict[int, list] = {v: [] for v in labels.values() if v}
    with_scores, skipped = True, []
    for i, case in enumerate(cases):
        progress(i / max(1, len(cases)), "job.stage.lesions", done=i, total=len(cases))
        try:
            pred = imaging.read_labels(prediction_path(key, case))
            truth = imaging.read_labels(_truth(s, ds, case))
        except (ImageProblem, OSError):
            skipped.append(case)
            continue
        if pred.data.shape != truth.data.shape:
            skipped.append(case)
            continue
        conf = None
        try:
            conf = imaging.read_volume(prediction_path(key, case, True)).data / 100.0
        except (ImageProblem, OSError):
            with_scores = False
        for value, rows in collected.items():
            rows.append(lesions.match(pred.data, truth.data, truth.spacing, value, conf,
                                      min_mm3=settings["lesion_min_mm3"], merge_mm=settings["lesion_merge_mm"]))
    names = {v: k for k, v in labels.items()}
    out = {"min_mm3": settings["lesion_min_mm3"], "merge_mm": settings["lesion_merge_mm"], "skipped": skipped,
           "labels": [{"label": v, "name": names[v], **lesions.summarize(rows, with_scores)}
                      for v, rows in collected.items() if rows]}
    config.write_json(_lesion_file(key), out)
    return out


def _truth(source: datasets.Source, ds: str, case: str) -> Path:
    """The annotation of a case: same source first, then any other source with this dataset."""
    for s in [source] + [x for x in datasets.sources() if x.id != source.id]:
        try:
            return datasets.label_path(f"{s.id}~{ds}", case)
        except (ImageProblem, TypeError):
            continue
    raise ImageProblem("err.no_label", case=case)


# ------------------------------------------------------------------ bring in, give away, remove

def write_meta(key: str, **data) -> None:
    path = folder(key) / "nndeck.json"
    config.write_json(path, {**(config.read_json(path, {}) or {}), **data})


def import_model(source: Path, name: str, progress, trust_code: bool = False) -> str:
    """Take over a trained nnU-Net model from a folder or an exported zip.

    Weights are data, but a model with its own network also brings Python code, which could do
    anything on this computer. That needs the user's explicit yes (``trust_code``)."""
    ws = config.workspace()
    if source.is_file() and source.suffix.lower() == ".zip":
        with imaging.ascii_tmp(ws.tmp) as tmp:
            with zipfile.ZipFile(source) as z:
                root = tmp.resolve()
                members = z.infolist()
                for i, m in enumerate(members):
                    target = (tmp / m.filename).resolve()
                    if root != target and root not in target.parents:
                        raise ImageProblem("err.bad_zip")
                    z.extract(m, tmp)
                    progress(0.5 * (i + 1) / len(members), "job.unpacking", done=i + 1, total=len(members))
            return _adopt(tmp, name, progress, trust_code)
    if source.is_dir():
        return _adopt(source, name, progress, trust_code)
    raise ImageProblem("err.folder_missing")


def _adopt(root: Path, name: str, progress, trust_code: bool) -> str:
    found = [p.parent for p in [root / "plans.json", *root.rglob("plans.json")]
             if p.is_file() and (p.parent / "dataset.json").is_file() and any(p.parent.glob("fold_*"))]
    if not found:
        raise ImageProblem("err.not_a_model")
    path = found[0]
    ws = config.workspace()
    model = path.name if _MODEL.match(path.name) else "nnUNetTrainer__nnUNetPlans__3d_fullres"
    ds = path.parent.name
    if not datasets._DS.match(ds):
        meta = config.read_json(path / "dataset.json", {})
        ds = f"Dataset{datasets.next_id():03d}_{datasets.ascii_slug(name or meta.get('name', ''))}"
    target = ws.results / ds / model
    if target.exists():
        raise ImageProblem("err.model_exists", name=f"{ds}/{model}")
    keep = [p for p in path.rglob("*") if p.is_file() and p.suffix != ".npz"
            and not p.name.startswith(("checkpoint_latest", "checkpoint_best"))]
    if not any(p.name.startswith("checkpoint_final") for p in keep):
        raise ImageProblem("err.model_unfinished")
    trainers = root / "nndeck_trainers"
    if trainers.is_dir() and not trust_code:
        raise ImageProblem("err.model_has_code")
    for i, p in enumerate(keep):
        out = target / p.relative_to(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out)
        progress(0.5 + 0.5 * (i + 1) / len(keep), "job.copying", done=i + 1, total=len(keep))
    if trainers.is_dir():
        shutil.copytree(trainers, ws.trainers, dirs_exist_ok=True)
    key = f"{datasets.OWN}~{ds}~{model}"
    if name:
        write_meta(key, name=name)
    return key


def export_model(key: str, target: Path, progress) -> None:
    """A zip with nnU-Net's own layout, plus the code of an imported network if there is one."""
    s, ds, path = _folder(key)
    files = [p for p in path.rglob("*") if p.is_file() and "validation" not in p.parts
             and not p.name.startswith(("checkpoint_latest", "checkpoint_best", "training_log", "debug.json"))]
    # Logs are left out on purpose: they hold folder paths and case names of the training data.
    extra = []
    trainer = path.name.split("__")[0]
    if trainer.startswith("nnDeckTrainer_"):
        package = config.workspace().trainers / f"nndeck_{trainer.split('_')[1].lower()}"
        extra = [p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    tmp = target.with_name(target.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for i, p in enumerate(files):
            z.write(p, f"{ds}/{path.name}/{p.relative_to(path).as_posix()}")
            progress((i + 1) / len(files), "job.copying", done=i + 1, total=len(files))
        for p in extra:
            z.write(p, f"nndeck_trainers/{p.relative_to(config.workspace().trainers).as_posix()}")
    os.replace(tmp, target)


def delete(key: str) -> None:
    s, ds, path = _folder(key)
    if s.read_only:
        raise ImageProblem("err.read_only")
    shutil.rmtree(path)
