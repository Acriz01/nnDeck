"""What the jobs actually do."""
from __future__ import annotations

import csv
import io
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from . import config, custom_models, datasets, engines, hardware, imaging, lesions, plugins, results
from .imaging import ImageProblem
from .jobs import Job, Stopped

MIN_CASES = 5        # nnU-Net divides the cases into five parts


def _machine_plan():
    machine = hardware.inspect(config.workspace().base)
    return machine, hardware.recommend(machine)


# ------------------------------------------------------------------ engine

def install_engine(job: Job) -> None:
    engine = engines.get()
    machine, _ = _machine_plan()
    if machine.free_disk_gb < 12:
        raise ImageProblem("err.disk_engine", free=machine.free_disk_gb)
    steps = engine.install_steps(machine)
    cache = {"UV_CACHE_DIR": str(config.USERDATA / "download_cache"), "UV_PYTHON_INSTALL_DIR": str(config.USERDATA / "python"),
             "UV_LINK_MODE": "copy", "UV_HTTP_TIMEOUT": "300"}
    for i, step in enumerate(steps):
        job.set(i / (len(steps) + 1), step["key"], step=i + 1, steps=len(steps) + 1)
        job.run(step["command"], cache)
    engine.mark_ready()
    job.set(len(steps) / (len(steps) + 1), "engine.step.test", step=len(steps) + 1, steps=len(steps) + 1)
    job.result = check_engine(job)
    shutil.rmtree(config.USERDATA / "download_cache", ignore_errors=True)


def check_engine(job: Job) -> dict:
    engine = engines.get()
    found = {}
    _, plan = _machine_plan()
    path = job.folder / "probe.json"
    config.write_json(path, {})
    job.run(engine.command("probe", path), engine.environment(plan), on_event=found.update)
    found.pop("event", None)
    config.write_json(config.USERDATA / "engine_status.json", found)
    return found


def _need_engine():
    engine = engines.get()
    if not engine.installed():
        raise ImageProblem("err.engine_missing")
    return engine


# ------------------------------------------------------------------ data

def import_dataset(job: Job) -> None:
    p = job.params
    if p["mode"] == "dataset":
        key = datasets.import_dataset(Path(p["folder"]), p.get("name", ""), job.set)
    else:
        key = datasets.import_pairs(Path(p["images"]), Path(p["labels"]), p["name"], p.get("channel_names", []),
                                    {int(k): v for k, v in p.get("label_names", {}).items()}, job.set,
                                    bool(p.get("number_cases", True)))
    job.result = {"dataset": key}


def import_model(job: Job) -> None:
    job.result = {"model": results.import_model(Path(job.params["path"]), job.params.get("name", ""), job.set,
                                                bool(job.params.get("trust_code")))}


def export_model(job: Job) -> None:
    results.export_model(job.params["model"], Path(job.params["target"]), job.set)


def evaluate_lesions(job: Job) -> None:
    results.evaluate_lesions(job.params["model"], job.set)


def check_model(job: Job) -> None:
    """Run the user's network once with test data, in the engine's environment."""
    engine = _need_engine()
    slug = job.params["slug"]
    model = custom_models.get(slug)
    found = {}
    path = job.folder / "check.json"
    config.write_json(path, {"code_dir": str(config.workspace().custom_models / slug / "code"), "file": model["file"],
                             "class_name": job.params.get("class_name") or model["class_name"], "extra": model["extra"]})
    _, plan = _machine_plan()
    env = {**engine.environment(plan), "CUDA_VISIBLE_DEVICES": "-1"}     # never disturb a running training
    job.run(engine.command("check_model", path), env, on_event=found.update)
    custom_models.update(slug, class_name=found["class_name"], classes=found["classes"], d2=found["d2"],
                         d3=found["d3"], checked=True)
    job.result = {"slug": slug}


# ------------------------------------------------------------------ training

def train(job: Job) -> None:
    engine = _need_engine()
    p = job.params
    number = datasets.own_dataset_id(p["dataset"])
    info = datasets.describe(p["dataset"])
    if info["cases"] < MIN_CASES:
        raise ImageProblem("err.too_few_cases", count=info["cases"], needed=MIN_CASES)
    machine, plan = _machine_plan()
    if machine.free_disk_gb < 10:
        raise ImageProblem("err.disk_full")
    if not plan.can_train and p["epochs"] > 5:
        raise ImageProblem("err.no_gpu_training")       # it would take weeks; the 5-epoch test is allowed
    env = engine.environment(plan)
    trainer = engine.trainer(p["epochs"], p.get("custom_model"))
    folds = p["folds"]
    # Preparing is short next to training; it gets a fixed small part of the bar.
    share = 0.05

    found = {}

    def on_prepare(e):
        if e["event"] == "stage":
            job.set(share * e["progress"], e["key"])
        elif e["event"] == "plan":
            found.update(e)
            job.info["plan"] = {k: e[k] for k in ("configuration", "patch_size", "batch_size", "spacing", "cases")}

    path = job.folder / "prepare.json"
    config.write_json(path, {"dataset_id": number, "planner": plan.planner, "vram_target": plan.vram_target_gb,
                             "plans_name": plan.plans_name, "configuration": p.get("configuration", "auto"),
                             "allow_3d": plan.allow_3d or plan.device == "cpu", "workers": plan.preprocess_workers})
    job.set(0.0, "job.stage.check")
    job.run(engine.command("prepare", path), env, on_event=on_prepare)
    config.write_json(job.folder / "plan.json", found)

    model_key = f"{p['dataset']}~{trainer}__{found['plans']}__{found['configuration']}"
    job.result = {"model": model_key}
    finished = _finished_folds(model_key)
    if "folds_done" not in job.info:
        # Folds trained earlier with the same settings are kept: "once" can be extended to "five times".
        job.info["folds_done"] = [f for f in folds if f in finished]
        if len(job.info["folds_done"]) == len(folds):
            raise ImageProblem("err.already_trained")
    seconds: list[float] = []

    for n, fold in enumerate(folds):
        if fold in job.info["folds_done"]:
            continue

        def on_event(e, n=n, fold=fold):
            if e["event"] == "network":
                job.info["network"] = {k: e[k] for k in ("name", "custom", "parameters", "batch_size", "epochs")}
                if p.get("custom_model") and not e["custom"]:
                    # Must never happen, and must never go unnoticed if it does.
                    job.log("[nnDeck] the imported network is NOT the one being trained")
                    job.info["network"]["wrong"] = True
                    job.stop(now=True)
            elif e["event"] == "epoch":
                seconds.append(e["seconds"])
                recent = sorted(seconds[-20:])
                pace = recent[len(recent) // 2]
                left = (e["epochs"] - e["epoch"]) + (len(folds) - n - 1) * e["epochs"]
                job.info["seconds_per_epoch"], job.info["eta_seconds"] = pace, round(left * pace)
                job.history.append({"fold": fold, **{k: e[k] for k in ("epoch", "train_loss", "val_loss", "dice",
                                                                       "dice_smooth", "seconds")}})
                part = (n + e["epoch"] / e["epochs"]) / len(folds)
                job.set(share + (0.97 - share) * part, "job.stage.train", fold=n + 1, folds=len(folds),
                        epoch=e["epoch"], epochs=e["epochs"])
            elif e["event"] == "stage":
                job.set(None, e["key"], fold=n + 1, folds=len(folds))

        path = job.folder / f"train_{fold}.json"
        config.write_json(path, {"dataset_id": number, "configuration": found["configuration"], "fold": fold,
                                 "trainer": trainer, "plans_name": found["plans"], "device": plan.device})
        # After a restart epochs that were trained before the last checkpoint are repeated.
        job.run(engine.command("train", path), env, on_event=on_event)
        if job.info.get("network", {}).get("wrong"):
            raise ImageProblem("err.wrong_network")
        job.info["folds_done"].append(fold)
        job.save()

    custom = custom_models.get(p["custom_model"]) if p.get("custom_model") else None
    results.write_meta(model_key, name=p.get("name", ""), epochs=p["epochs"], trained=time.time(),
                       network=custom["name"] if custom else "", parameters=job.info.get("network", {}).get("parameters"))
    job.set(0.98, "job.stage.lesions")
    results.evaluate_lesions(model_key, lambda *_a, **_k: None)


def _finished_folds(model_key: str) -> set[int]:
    try:
        m = results.describe(model_key)
    except ImageProblem:
        return set()
    return {int(f) for f in m["folds_ready"] if f in m["folds_checked"] and f.isdigit()}


# ------------------------------------------------------------------ analysing new images

def analysis_folder(analysis_id: str) -> Path:
    if not analysis_id or not all(c.isalnum() or c == "-" for c in analysis_id):
        raise ImageProblem("err.no_such_analysis")
    return config.workspace().analyses / analysis_id


def scan_images(source: Path) -> dict:
    """What would be analysed: image files and DICOM series below a file or folder."""
    if source.is_file() and imaging.ending(source.name):
        return {"images": [str(source)], "dicom": []}
    if not source.is_dir():
        raise ImageProblem("err.folder_missing")
    images = [str(p) for p in sorted(source.iterdir()) if p.is_file() and imaging.ending(p.name)]
    if images:
        return {"images": images, "dicom": []}
    series = [s for s in imaging.find_dicom_series(source) if s.modality not in ("SEG", "RTSTRUCT", "SR", "PR")]
    return {"images": [], "dicom": [{"uid": s.uid, "modality": s.modality, "description": s.description,
                                     "slices": s.slices} for s in series]}


def _stage_inputs(job: Job, folder: Path, channels: int) -> list[dict]:
    """Copy the images under neutral names (case_001 ...). The original names go to private/."""
    p, ws = job.params, config.workspace()
    source = Path(p["source"])
    target = folder / "images"
    rows, names = [], []
    if p.get("series"):
        chosen = [s for s in imaging.find_dicom_series(source) if s.uid in p["series"]]
        if channels != 1:
            raise ImageProblem("err.dicom_channels", channels=channels)
        groups = [([s], s.description or s.modality) for s in chosen]
    else:
        files = [Path(f) for f in scan_images(source)["images"]]
        by_case: dict[str, dict[int, Path]] = {}
        for f in files:
            name = imaging.stem(f.name)
            head, _, tail = name.rpartition("_")
            if channels > 1 or (head and tail == "0000"):
                if not (head and len(tail) == 4 and tail.isdigit()):
                    raise ImageProblem("err.channel_names", channels=channels)
                by_case.setdefault(head, {})[int(tail)] = f
            else:
                by_case.setdefault(name, {})[0] = f
        for case, parts in by_case.items():
            if sorted(parts) != list(range(channels)):
                raise ImageProblem("err.missing_channel", case=case)
        groups = [([parts[i] for i in sorted(parts)], case) for case, parts in by_case.items()]
    if not groups:
        raise ImageProblem("err.no_images")
    for i, (parts, original) in enumerate(groups):
        case = f"case_{i + 1:03d}"
        out = []
        for channel, part in enumerate(parts):
            f = target / f"{case}_{channel:04d}.nii.gz"
            if isinstance(part, imaging.DicomSeries):
                imaging.dicom_to_nifti(part, f, ws.tmp)
            else:
                imaging.to_nifti(part, f, ws.tmp)
            out.append(str(f))
        rows.append({"case": case, "files": out})
        names.append((case, original))
        job.set(0.1 * (i + 1) / len(groups), "job.stage.read", done=i + 1, total=len(groups))
    with open(ws.private / f"analysis_{folder.name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case", "original name"])
        w.writerows(names)
    return rows


def analyze(job: Job) -> None:
    engine = _need_engine()
    p = job.params
    model = results.describe(p["model"])
    if not model["folds_ready"]:
        raise ImageProblem("err.model_unfinished")
    _, plan = _machine_plan()
    folder = analysis_folder(job.id)
    rows = _stage_inputs(job, folder, max(1, len(model["channels"])))
    record = {"id": job.id, "title": job.title, "created": job.created, "model": p["model"],
              "model_name": model["name"] or model["trainer"], "labels": model["labels"], "channels": model["channels"], "cases": []}
    config.write_json(folder / "analysis.json", record)
    job.result = {"analysis": job.id}
    names = {v: k for k, v in model["labels"].items()}

    def on_event(e):
        if e["event"] == "stage":
            job.set(None, e["key"])
        elif e["event"] == "case":
            done = e["index"] + (e["state"] != "start")
            job.set(0.1 + 0.8 * done / e["total"], "job.stage.predict", done=done, total=e["total"])
            if e["state"] == "failed":
                record["cases"].append({"case": e["case"], "error": e["key"]})

    folds = model["folds_ready"] if p.get("accurate", True) else model["folds_ready"][:1]
    path = job.folder / "predict.json"
    config.write_json(path, {"model_folder": str(results.folder(p["model"])), "folds": folds, "cases": rows,
                             "output": str(folder / "prediction"), "accurate": bool(p.get("accurate", True)),
                             "device": plan.device, "workers": plan.predict_workers})
    job.run(engine.command("predict", path), engine.environment(plan), on_event=on_event)
    failed = {c["case"] for c in record["cases"]}
    for i, row in enumerate(rows):
        if row["case"] in failed:
            continue
        job.set(0.9 + 0.1 * i / len(rows), "job.stage.measure", done=i, total=len(rows))
        record["cases"].append(measure_case(folder, row["case"], names, job.log))
        config.write_json(folder / "analysis.json", record)
    record["cases"].sort(key=lambda c: c["case"])
    config.write_json(folder / "analysis.json", record)


def measure_case(folder: Path, case: str, names: dict[int, str], log) -> dict:
    """Findings of one case, including what active plugins add."""
    settings = config.load()
    seg_path = folder / "prediction" / f"{case}.nii.gz"
    seg = imaging.read_labels(seg_path)
    image = imaging.read_volume(folder / "images" / f"{case}_0000.nii.gz")
    conf_path = folder / "prediction" / "confidence" / f"{case}.nii.gz"
    conf = imaging.read_volume(conf_path).data / 100.0 if conf_path.is_file() else None
    ctx = plugins.Context(case, image.data, seg.data, conf, seg.spacing, seg.affine, names,
                          language=settings["language"] or "en")
    problems, changed = [], False
    for pid, out in plugins.call("process", log, ctx):
        if isinstance(out, ImageProblem):
            problems.append(pid)
        elif out is not None and np.shape(out) == ctx.segmentation.shape:
            ctx.segmentation, changed = np.asarray(out).astype(np.uint8), True
    if changed:
        # Keep what the model itself said next to the corrected version.
        shutil.copyfile(seg_path, folder / "prediction" / f"{case}_model.nii.gz")
        nib.save(nib.Nifti1Image(ctx.segmentation, seg.affine), str(seg_path))
    found = [x.to_dict() for x in lesions.find(ctx.segmentation, seg.spacing, seg.affine, conf, image.data,
                                               settings["lesion_min_mm3"], settings["lesion_merge_mm"])]
    ctx.lesions = found
    for x in found:
        x["name"], x["extra"] = names.get(x["label"], str(x["label"])), {}
        for pid, out in plugins.call("measure", log, ctx, x):
            if isinstance(out, ImageProblem):
                problems.append(pid)
            elif isinstance(out, dict):
                x["extra"].update({str(k): v for k, v in out.items()})
    export = folder / "exports" / case
    export.mkdir(parents=True, exist_ok=True)
    for pid, out in plugins.call("export", log, ctx, export):
        if isinstance(out, ImageProblem):
            problems.append(pid)
    voxel = float(np.prod(seg.spacing))
    totals = {names.get(v, str(v)): round(float((ctx.segmentation == v).sum()) * voxel / 1000, 2) for v in names if v}
    return {"case": case, "lesions": found, "volume_ml": totals, "plugin_problems": sorted(set(problems))}


def analyses() -> list[dict]:
    out = []
    for p in config.workspace().analyses.glob("*/analysis.json"):
        d = config.read_json(p)
        if d:
            out.append({k: d[k] for k in ("id", "title", "created", "model", "model_name")} |
                       {"cases": len(d["cases"]), "lesions": sum(len(c.get("lesions", [])) for c in d["cases"])})
    return sorted(out, key=lambda d: -d["created"])


def analysis(analysis_id: str) -> dict:
    d = config.read_json(analysis_folder(analysis_id) / "analysis.json")
    if not d:
        raise ImageProblem("err.no_such_analysis")
    return d


def delete_analysis(analysis_id: str) -> None:
    analysis(analysis_id)
    shutil.rmtree(analysis_folder(analysis_id))
    (config.workspace().private / f"analysis_{analysis_id}.csv").unlink(missing_ok=True)


def findings_csv(analysis_id: str) -> str:
    d = analysis(analysis_id)
    rows = [(c["case"], x) for c in d["cases"] for x in c.get("lesions", [])]
    extra = sorted({k for _, x in rows for k in x.get("extra", {})})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case", "number", "class", "volume_mm3", "longest_diameter_mm", "sphere_diameter_mm", "confidence",
                "mean_intensity", "center_x_mm", "center_y_mm", "center_z_mm", *extra])
    for case, x in rows:
        w.writerow([case, x["number"], x["name"], x["volume_mm3"], x["longest_mm"], x["sphere_mm"],
                    "" if x["confidence"] is None else x["confidence"], x["mean_intensity"], *x["center_mm"],
                    *[x.get("extra", {}).get(k, "") for k in extra]])
    return "\ufeff" + buf.getvalue()             # so that Excel recognises UTF-8


HANDLERS = {
    "engine": install_engine, "import_dataset": import_dataset, "import_model": import_model,
    "export_model": export_model, "check_model": check_model, "train": train, "analyze": analyze,
    "evaluate": evaluate_lesions,
}

__all__ = ["HANDLERS", "Stopped"]
