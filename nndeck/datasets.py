"""Datasets: list them, check them, bring new ones in.

A dataset is addressed as ``<source>~<folder>``, for example ``own~Dataset001_Liver`` or
``link1~Dataset006_Lung``. Linked sources are read-only: nnDeck never writes there.
"""
from __future__ import annotations

import csv
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config, imaging
from .imaging import ImageProblem

_DS = re.compile(r"^Dataset(\d{3})_(.+)$")
OWN = "own"


@dataclass
class Source:
    id: str
    name: str
    raw: Path | None
    preprocessed: Path | None
    results: list[Path]
    read_only: bool


def sources() -> list[Source]:
    ws = config.workspace()
    out = [Source(OWN, "", ws.raw, ws.preprocessed, [ws.results], False)]
    for link in config.load()["linked_folders"]:
        base = Path(link["path"])
        found = inspect_link(base)
        out.append(Source(link["id"], link["name"], found["raw"], found["preprocessed"], found["results"], True))
    return out


def inspect_link(base: Path) -> dict:
    """Find the nnU-Net folders in a folder the user points at: its parent, or one of them."""
    def first(name):
        for p in (base / name, base if base.name == name else None):
            if p and p.is_dir():
                return p
        return None
    results = []
    for p in (base / "nnUNet_results", base if base.name.startswith("nnUNet_results") else None):
        if p and p.is_dir():
            results.append(p)
    if base.is_dir() and not results and not (base / "nnUNet_raw").is_dir():
        # A plain folder of model folders also works.
        if any(_DS.match(p.name) and any(p.glob("*__*__*")) for p in base.iterdir() if p.is_dir()):
            results.append(base)
    return {"raw": first("nnUNet_raw"), "preprocessed": first("nnUNet_preprocessed"), "results": results}


def _source(key: str) -> tuple[Source, str]:
    sid, _, folder = key.partition("~")
    if not _DS.match(folder):
        raise ImageProblem("err.no_such_dataset", name=folder)
    for s in sources():
        if s.id == sid:
            return s, folder
    raise ImageProblem("err.no_such_dataset", name=folder)


def dataset_json(key: str) -> dict:
    s, folder = _source(key)
    for base in (s.raw, s.preprocessed):
        if base:
            data = config.read_json(base / folder / "dataset.json")
            if data:
                return data
    return {}


def _labels(meta: dict) -> dict[str, int]:
    """name -> value. Region-based datasets keep their first value for display."""
    out = {}
    for name, value in (meta.get("labels") or {}).items():
        if name == "ignore":
            continue
        out[name] = int(value[0]) if isinstance(value, (list, tuple)) else int(value)
    return out


def describe(key: str) -> dict:
    s, folder = _source(key)
    meta = dataset_json(key)
    base = s.raw / folder if s.raw else None
    label_dir = base / "labelsTr" if base else None
    count = sum(1 for p in label_dir.iterdir() if p.is_file()) if label_dir and label_dir.is_dir() else 0
    tests = {_case_of(p.name) for p in (base / "imagesTs").iterdir()} if base and (base / "imagesTs").is_dir() else set()
    m = _DS.match(folder)
    return {
        "key": key, "source": s.id, "source_name": s.name, "read_only": s.read_only, "folder": folder,
        "id": int(m[1]), "name": meta.get("display_name") or meta.get("name") or m[2],
        "cases": count, "test_cases": len(tests),
        "channels": [str(v) for _, v in sorted((meta.get("channel_names") or meta.get("modality") or {}).items(),
                                               key=lambda kv: int(kv[0]))],
        "labels": _labels(meta), "file_ending": meta.get("file_ending", ".nii.gz"),
        "has_images": bool(base and (base / "imagesTr").is_dir()),
        "note": meta.get("description", ""),
    }


def list_all() -> list[dict]:
    out = []
    for s in sources():
        folders = set()
        for base in (s.raw,):
            if base and base.is_dir():
                folders |= {p.name for p in base.iterdir() if p.is_dir() and _DS.match(p.name)}
        for folder in sorted(folders):
            try:
                out.append(describe(f"{s.id}~{folder}"))
            except (OSError, ValueError, ImageProblem):
                continue
    return out


def _case_of(filename: str) -> str:
    return re.sub(r"_\d{4}$", "", imaging.stem(filename))


def cases(key: str) -> list[dict]:
    s, folder = _source(key)
    base = s.raw / folder
    labels = {imaging.stem(p.name) for p in (base / "labelsTr").iterdir()} if (base / "labelsTr").is_dir() else set()
    rows = [{"case": c, "part": "train", "labelled": True} for c in labels]
    if (base / "imagesTs").is_dir():
        rows += [{"case": c, "part": "test", "labelled": False}
                 for c in {_case_of(p.name) for p in (base / "imagesTs").iterdir() if p.is_file()} - labels]
    return sorted(rows, key=lambda r: _natural(r["case"]))


def _natural(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def image_path(key: str, case: str, channel: int = 0) -> Path:
    s, folder = _source(key)
    end = dataset_json(key).get("file_ending", ".nii.gz")
    _check_name(case)
    for part in ("imagesTr", "imagesTs"):
        p = s.raw / folder / part / f"{case}_{channel:04d}{end}"
        if p.is_file():
            return p
    raise ImageProblem("err.no_image", case=case)


def label_path(key: str, case: str) -> Path:
    s, folder = _source(key)
    end = dataset_json(key).get("file_ending", ".nii.gz")
    _check_name(case)
    for p in (s.raw / folder / "labelsTr" / f"{case}{end}",
              (s.preprocessed / folder / "gt_segmentations" / f"{case}{end}") if s.preprocessed else None):
        if p and p.is_file():
            return p
    raise ImageProblem("err.no_label", case=case)


def _check_name(case: str) -> None:
    if not case or any(c in case for c in "/\\:") or ".." in case:
        raise ImageProblem("err.no_image", case=case)


# ------------------------------------------------------------------ bringing data in

def next_id() -> int:
    # Models outlive their data set. Reusing its number would mix two data sets in one folder.
    ws = config.workspace()
    used = {int(m[1]) for base in (ws.raw, ws.preprocessed, ws.results) for p in base.iterdir() if (m := _DS.match(p.name))}
    return next(i for i in range(1, 1000) if i not in used)


def ascii_slug(name: str, fallback: str = "Data") -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "", "".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z0-9]+", name)))
    return slug[:40] or fallback


def scan_pairs(images: Path, labels: Path) -> dict:
    """Match image files to label files by name, before anything is copied."""
    if not images.is_dir() or not labels.is_dir():
        raise ImageProblem("err.folder_missing")
    label_files = {imaging.stem(p.name): p for p in sorted(labels.iterdir()) if p.is_file() and imaging.ending(p.name)}
    channels: dict[str, dict[int, Path]] = {}
    for p in sorted(images.iterdir()):
        if not p.is_file() or not imaging.ending(p.name):
            continue
        name = imaging.stem(p.name)
        m = re.match(r"^(.*)_(\d{4})$", name)
        if m and m[1] in label_files:
            channels.setdefault(m[1], {})[int(m[2])] = p
        elif name in label_files:
            channels.setdefault(name, {})[0] = p
        else:
            channels.setdefault(name, {})[0] = p
    matched = sorted((c for c in channels if c in label_files), key=_natural)
    n_channels = max((len(channels[c]) for c in matched), default=0)
    return {
        "matched": matched, "channels": n_channels,
        "images_without_label": sorted(set(channels) - set(label_files), key=_natural),
        "labels_without_image": sorted(set(label_files) - set(channels), key=_natural),
        "_images": channels, "_labels": label_files,
    }


def looks_like_dataset(folder: Path) -> bool:
    return (folder / "dataset.json").is_file() and (folder / "imagesTr").is_dir() and (folder / "labelsTr").is_dir()


def label_values(paths: list[Path]) -> list[int]:
    values: set[int] = set()
    for p in paths:
        values |= {int(v) for v in np.unique(imaging.read_labels(p).data)}
    return sorted(values)


def import_pairs(images: Path, labels: Path, name: str, channel_names: list[str],
                 label_names: dict[int, str], progress, number_cases: bool = True) -> str:
    """Copy image/label pairs into the workspace as an nnU-Net dataset. Returns its key.

    ``number_cases`` replaces file names by case_0001 and so on, because hospital file names
    often are patient names or numbers. The list of old and new names stays in ``private/``.
    """
    found = scan_pairs(images, labels)
    if not found["matched"]:
        raise ImageProblem("err.no_pairs")
    ws = config.workspace()
    number = next_id()
    folder = f"Dataset{number:03d}_{ascii_slug(name)}"
    work = ws.tmp / f"import_{folder}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "imagesTr").mkdir(parents=True)
    (work / "labelsTr").mkdir(parents=True)
    source_names, seen_values = [], set()
    total = len(found["matched"])
    try:
        for i, case in enumerate(found["matched"]):
            files = found["_images"][case]
            if len(files) != found["channels"]:
                raise ImageProblem("err.missing_channel", case=case)
            usable = case.isascii() and re.fullmatch(r"[\w.-]+", case)
            safe = case if usable and not number_cases else f"case_{i + 1:04d}"
            label_out = work / "labelsTr" / f"{safe}.nii.gz"
            imaging.to_nifti(found["_labels"][case], label_out, ws.tmp)
            label_head = imaging.read_header(label_out)
            for channel, path in enumerate(files[k] for k in sorted(files)):
                out = work / "imagesTr" / f"{safe}_{channel:04d}.nii.gz"
                imaging.to_nifti(path, out, ws.tmp)
                if not imaging.same_geometry(imaging.read_header(out), label_head):
                    raise ImageProblem("err.geometry", case=case)
            seen_values |= {int(v) for v in np.unique(imaging.read_labels(label_out).data)}
            source_names.append((safe, case))
            progress((i + 1) / total, "job.copying", done=i + 1, total=total)

        foreground = sorted(v for v in seen_values if v != 0)
        if not foreground:
            raise ImageProblem("err.labels_empty")
        # nnU-Net needs consecutive values. Renumber when a dataset uses for example 1, 2, 4.
        mapping = {v: i + 1 for i, v in enumerate(foreground)}
        if any(k != v for k, v in mapping.items()):
            _renumber(work / "labelsTr", mapping)
        labels_out = {"background": 0}
        for value in foreground:
            text = (label_names.get(value) or f"label {value}").strip()
            while text in labels_out:
                text += " "
            labels_out[text] = mapping[value]
        config.write_json(work / "dataset.json", {
            "name": ascii_slug(name), "display_name": name,
            "channel_names": {str(i): (channel_names[i] if i < len(channel_names) else f"channel {i}")
                              for i in range(found["channels"])},
            "labels": labels_out, "numTraining": total, "file_ending": ".nii.gz",
        }, ascii_only=True)
        shutil.move(work, ws.raw / folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    _remember_names(folder, source_names)
    return f"{OWN}~{folder}"


def _renumber(folder: Path, mapping: dict[int, int]) -> None:
    import nibabel as nib
    for p in folder.iterdir():
        img = nib.load(str(p))
        data = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
        out = np.zeros(data.shape, np.uint8)
        for old, new in mapping.items():
            out[data == old] = new
        nib.save(nib.Nifti1Image(out, img.affine), str(p))


def import_dataset(folder: Path, name: str, progress) -> str:
    """Copy a dataset that already has nnU-Net's layout (or link's dataset) into the workspace."""
    if not looks_like_dataset(folder):
        raise ImageProblem("err.not_a_dataset")
    ws = config.workspace()
    meta = config.read_json(folder / "dataset.json", {})
    target_name = f"Dataset{next_id():03d}_{ascii_slug(name or meta.get('name', ''))}"
    files = [p for part in ("imagesTr", "labelsTr", "imagesTs") if (folder / part).is_dir()
             for p in (folder / part).iterdir() if p.is_file()]
    work = ws.tmp / f"import_{target_name}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        for i, p in enumerate(files):
            out = work / p.parent.name / p.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)
            progress((i + 1) / len(files), "job.copying", done=i + 1, total=len(files))
        if name:
            meta["display_name"] = name
        config.write_json(work / "dataset.json", meta, ascii_only=True)
        shutil.move(work, ws.raw / target_name)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return f"{OWN}~{target_name}"


def _remember_names(folder: str, pairs: list[tuple[str, str]]) -> None:
    """Original file names can hold patient names. They stay in ``private/`` and are never
    given to the language model, the MCP server or exports."""
    path = config.workspace().private / f"{folder}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case", "original name"])
        w.writerows(pairs)


def delete(key: str) -> None:
    s, folder = _source(key)
    if s.read_only:
        raise ImageProblem("err.read_only")
    for base in (s.raw, s.preprocessed):
        if (base / folder).is_dir():
            shutil.rmtree(base / folder)


def own_dataset_id(key: str) -> int:
    s, folder = _source(key)
    if s.read_only:
        raise ImageProblem("err.train_needs_copy")
    return int(_DS.match(folder)[1])
