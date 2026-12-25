"""The local web server behind the window. Listens on 127.0.0.1 only.

Two doors with separate keys:
* the window itself, with a random key made at every start and kept in a cookie,
* other programs (``/api/external``), with the token from the settings, and only while the
  user has switched that on.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import secrets
import string
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool

from . import (__version__, assistant, config, custom_models, datasets, engines, hardware, imaging, plugins, results,
               tools, work)
from .imaging import ImageProblem
from .jobs import JobCenter

WINDOW_KEY = secrets.token_urlsafe(32)
COOKIE = "nndeck"


def create_app() -> FastAPI:
    app = FastAPI(title="nnDeck", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    center = JobCenter(work.HANDLERS)
    app.state.center = center
    toolbox = tools.build(center)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # A web page open in the user's browser must not be able to talk to nnDeck, neither
        # directly nor by pointing its own host name at 127.0.0.1.
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return JSONResponse({"error": "host"}, 403)
        path = request.url.path
        if path.startswith("/api/external/"):
            s = config.load()["external_api"]
            given = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
            if not s["enabled"]:
                return JSONResponse({"error": "off"}, 403)
            if not secrets.compare_digest(given.encode(), config.api_token().encode()):
                return JSONResponse({"error": "token"}, 401)
        elif path == "/open":
            pass
        elif not secrets.compare_digest(request.cookies.get(COOKIE, "").encode(), WINDOW_KEY.encode()):
            return HTMLResponse("nnDeck: please use the nnDeck window.", 401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; connect-src 'self' data: blob:; "
            "frame-ancestors 'none'")
        if not path.startswith("/api/") or "/volume" not in path:
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(ImageProblem)
    async def problem(_request, e: ImageProblem):
        values = dict(e.values)
        return JSONResponse({"error": {"key": e.key, "detail": values.pop("detail", ""), "values": values}}, 400)

    @app.exception_handler(KeyError)
    async def missing(_request, e: KeyError):
        return JSONResponse({"error": {"key": "err.unexpected", "detail": f"missing {e}", "values": {}}}, 400)

    @app.get("/open")
    def open_window(key: str = ""):
        if not secrets.compare_digest(key.encode(), WINDOW_KEY.encode()):
            return HTMLResponse("nnDeck: please use the nnDeck window.", 401)
        r = RedirectResponse("/", 303)
        r.set_cookie(COOKIE, WINDOW_KEY, httponly=True, samesite="strict")
        return r

    # -------------------------------------------------------------- start page

    @app.get("/api/state")
    def state():
        s = config.load()
        engine = engines.get()
        return {"version": __version__, "settings": _public(s), "engine": {
                    "id": engine.id, "name": engine.name, "installed": engine.installed(),
                    "status": config.read_json(config.USERDATA / "engine_status.json"),
                    "epochs": engine.epoch_choices},
                "workspace": str(config.workspace().base), "workspace_ascii": config.is_ascii(config.workspace().base),
                "root": str(config.ROOT), "windows": os.name == "nt"}

    @app.get("/api/hardware")
    def machine():
        m = hardware.inspect(config.workspace().base)
        plan = hardware.recommend(m)
        hours = {str(e): {"one": hardware.rough_hours(plan.size, e, 1), "five": hardware.rough_hours(plan.size, e, 5)}
                 for e in engines.get().epoch_choices}
        return {"machine": m.to_dict(), "plan": plan.to_dict(), "hours": hours}

    @app.post("/api/engine/install")
    def install():
        if any(j.kind == "engine" and j.state in ("queued", "running") for j in center.jobs.values()):
            raise ImageProblem("err.job_running")
        return center.start("engine", "nnU-Net", {}).to_dict()

    # -------------------------------------------------------------- settings

    @app.post("/api/settings")
    async def settings(request: Request):
        changes = await request.json()
        if changes.get("workspace"):
            p = Path(changes["workspace"])
            if os.name == "nt" and not config.is_ascii(p):
                raise ImageProblem("err.path_ascii")
            if center.running():
                raise ImageProblem("err.job_running")
            try:
                p.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise ImageProblem("err.folder_write", detail=str(e)) from e
        if (changes.get("llm") or {}).get("api_key") == "":
            changes["llm"].pop("api_key")            # an empty field means unchanged
        for protected in ("linked_folders", "plugins_enabled"):
            changes.pop(protected, None)
        return _public(config.save(changes))

    @app.post("/api/settings/token")
    def new_token():
        return {"token": config.renew_api_token()}

    @app.get("/api/settings/connection")
    def connection():
        python = Path(os.sys.executable)
        python = python.with_name(python.name.replace("pythonw", "python"))
        return {"token": config.api_token(), "url": f"http://127.0.0.1:{app.state.port}/api/external",
                "mcp": {"mcpServers": {"nndeck": {"command": str(python), "args": ["-m", "nndeck.mcp_server"],
                                                  "env": {"PYTHONPATH": str(config.ROOT)}}}}}

    @app.post("/api/links")
    async def add_link(request: Request):
        path = Path((await request.json())["path"])
        found = datasets.inspect_link(path) if path.is_dir() else None
        if not found or not (found["raw"] or found["results"]):
            raise ImageProblem("err.link_nothing")
        links = config.load()["linked_folders"]
        if any(Path(x["path"]) == path for x in links):
            raise ImageProblem("err.link_exists")
        number = next(i for i in range(1, 100) if f"link{i}" not in {x["id"] for x in links})
        config.save({"linked_folders": links + [{"id": f"link{number}", "name": path.name or str(path),
                                                 "path": str(path)}]})
        return {"ok": True}

    @app.delete("/api/links/{link_id}")
    def remove_link(link_id: str):
        config.save({"linked_folders": [x for x in config.load()["linked_folders"] if x["id"] != link_id]})
        return {"ok": True}

    # -------------------------------------------------------------- choosing files

    @app.get("/api/browse")
    def browse(path: str = "", files: str = ""):
        """Folder picker for browsers; the desktop window uses the normal Windows dialog."""
        if not path:
            if os.name == "nt":
                drives = [f"{c}:\\" for c in string.ascii_uppercase if Path(f"{c}:\\").exists()]
                return {"path": "", "parent": None, "folders": drives, "files": []}
            path = str(Path.home())
        p = Path(path)
        folders, names = [], []
        try:
            for x in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                try:
                    if x.is_dir():
                        if not x.name.startswith((".", "$")):
                            folders.append(str(x))
                    elif files and x.name.lower().endswith(tuple(files.split(","))):
                        names.append(str(x))
                except OSError:
                    continue
        except OSError as e:
            raise ImageProblem("err.folder_read", detail=str(e)) from e
        parent = str(p.parent) if p.parent != p else ("" if os.name == "nt" else None)
        return {"path": str(p), "parent": parent, "folders": folders, "files": names[:2000]}

    # -------------------------------------------------------------- data sets

    @app.get("/api/datasets")
    def list_datasets():
        return datasets.list_all()

    @app.get("/api/datasets/{key}/cases")
    def list_cases(key: str):
        return datasets.cases(key)

    @app.delete("/api/datasets/{key}")
    def delete_dataset(key: str):
        if any(j.params.get("dataset") == key for j in center.running()):
            raise ImageProblem("err.job_running")
        datasets.delete(key)
        return {"ok": True}

    @app.post("/api/datasets/scan")
    async def scan(request: Request):
        b = await request.json()
        return await run_in_threadpool(_scan, b)

    @app.post("/api/datasets/import")
    async def import_data(request: Request):
        b = await request.json()
        return center.start("import_dataset", b.get("name") or Path(b.get("folder") or b["images"]).name, b).to_dict()

    # -------------------------------------------------------------- models

    @app.get("/api/models")
    def list_models(dataset: str = ""):
        return results.list_all(dataset or None)

    @app.get("/api/models/{key}/cases")
    def model_cases(key: str):
        return results.per_case(key)

    @app.post("/api/models/{key}/lesions")
    def model_lesions(key: str):
        return center.start("evaluate", results.describe(key)["trainer"], {"model": key}).to_dict()

    @app.post("/api/models/{key}/rename")
    async def rename(key: str, request: Request):
        if results.describe(key)["read_only"]:
            raise ImageProblem("err.read_only")
        results.write_meta(key, name=str((await request.json())["name"])[:120])
        return {"ok": True}

    @app.delete("/api/models/{key}")
    def delete_model(key: str):
        if center.running():
            raise ImageProblem("err.job_running")
        results.delete(key)
        return {"ok": True}

    @app.post("/api/models/import")
    async def import_model(request: Request):
        b = await request.json()
        return center.start("import_model", b.get("name") or Path(b["path"]).name, b).to_dict()

    @app.post("/api/models/{key}/export")
    async def export_model(key: str, request: Request):
        d = results.describe(key)
        target = Path((await request.json())["folder"]) / f"{d['dataset_folder']}_{d['trainer']}_{d['configuration']}.zip"
        return center.start("export_model", target.name, {"model": key, "target": str(target)}).to_dict()

    @app.get("/api/networks")
    def networks():
        return custom_models.list_all()

    @app.post("/api/networks/files")
    async def network_files(request: Request):
        return {"files": custom_models.python_files(Path((await request.json())["path"]))}

    @app.post("/api/networks")
    async def add_network(request: Request):
        b = await request.json()
        slug = custom_models.add(Path(b["path"]), b.get("file", ""), b.get("name", ""))
        return {"slug": slug, "job": center.start("check_model", b.get("name") or slug, {"slug": slug}).to_dict()}

    @app.post("/api/networks/{slug}")
    async def change_network(slug: str, request: Request):
        b = await request.json()
        if "learning_rate" in b:
            lr = float(b["learning_rate"])
            if not 1e-6 <= lr <= 1:
                raise ImageProblem("err.learning_rate")
            custom_models.update(slug, learning_rate=lr)
        if b.get("class_name"):
            return center.start("check_model", slug, {"slug": slug, "class_name": b["class_name"]}).to_dict()
        return custom_models.get(slug)

    @app.delete("/api/networks/{slug}")
    def delete_network(slug: str):
        custom_models.delete(slug)
        return {"ok": True}

    # -------------------------------------------------------------- work

    @app.get("/api/jobs")
    def jobs():
        return [j.to_dict(False) for j in sorted(center.jobs.values(), key=lambda j: -j.created)][:100]

    @app.get("/api/jobs/{job_id}")
    def one_job(job_id: str):
        job = _job(job_id)
        return {**job.to_dict(), "log": job.tail()[-200:]}

    @app.post("/api/jobs/{job_id}/{what}")
    def control(job_id: str, what: str):
        _job(job_id)
        if what == "stop":
            return center.stop(job_id).to_dict(False)
        if what == "kill":
            return center.stop(job_id, now=True).to_dict(False)
        if what == "resume":
            return center.resume(job_id).to_dict(False)
        raise ImageProblem("err.unexpected")

    @app.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str):
        _job(job_id)
        center.remove(job_id)
        return {"ok": True}

    def _job(job_id: str):
        if job_id not in center.jobs:
            raise ImageProblem("err.no_such_job")
        return center.jobs[job_id]

    @app.post("/api/train")
    async def train(request: Request):
        b = await request.json()
        datasets.own_dataset_id(b["dataset"])
        folds = sorted({int(f) for f in b["folds"]} & {0, 1, 2, 3, 4})
        if not folds or b["epochs"] not in engines.get().epoch_choices:
            raise ImageProblem("err.unexpected")
        params = {"dataset": b["dataset"], "epochs": b["epochs"], "folds": folds, "name": b.get("name", "")[:120],
                  "configuration": b.get("configuration", "auto"), "custom_model": b.get("custom_model") or None}
        return center.start("train", b.get("name") or datasets.describe(b["dataset"])["name"], params).to_dict()

    # -------------------------------------------------------------- analyses

    @app.post("/api/analyses/scan")
    async def scan_analysis(request: Request):
        b = await request.json()
        return await run_in_threadpool(work.scan_images, Path(b["source"]))

    @app.post("/api/analyses")
    async def analyze(request: Request):
        b = await request.json()
        m = results.describe(b["model"])
        params = {k: b.get(k) for k in ("model", "source", "series")} | {"accurate": bool(b.get("accurate", True))}
        # The folder name can be a patient's name, so the title is the model's.
        return center.start("analyze", b.get("title") or m["name"] or m["dataset_name"], params).to_dict()

    @app.get("/api/analyses")
    def analyses():
        return work.analyses()

    @app.get("/api/analyses/{analysis_id}")
    def analysis(analysis_id: str):
        d = work.analysis(analysis_id)
        return {**d, "folder": str(work.analysis_folder(analysis_id))}

    @app.delete("/api/analyses/{analysis_id}")
    def delete_analysis(analysis_id: str):
        work.delete_analysis(analysis_id)
        return {"ok": True}

    @app.get("/api/analyses/{analysis_id}/findings.csv")
    def findings(analysis_id: str):
        return Response(work.findings_csv(analysis_id), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="findings_{analysis_id}.csv"'})

    # -------------------------------------------------------------- volumes for the viewer

    @app.get("/api/volume/{kind}/{key}/{case}/{part}")
    def volume(kind: str, key: str, case: str, part: str):
        part = part.removesuffix(".nii.gz")
        if kind == "dataset":
            path = datasets.label_path(key, case) if part == "label" else datasets.image_path(key, case, int(part))
        elif kind == "model":
            path = results.prediction_path(key, case)
        elif kind == "analysis":
            datasets._check_name(case)
            base = work.analysis_folder(key)
            path = base / "images" / f"{case}_{int(part):04d}.nii.gz" if part.isdigit() else base / "prediction" / f"{case}.nii.gz"
        else:
            raise ImageProblem("err.unexpected")
        return _send_volume(path)

    @app.get("/api/regions/{kind}/{key}/{case}")
    def regions(kind: str, key: str, case: str):
        """Lesions of an annotation or a prediction, computed on demand for the viewer's list."""
        path = datasets.label_path(key, case) if kind == "dataset" else results.prediction_path(key, case)
        s = config.load()
        v = imaging.read_labels(path)
        from . import lesions
        return [x.to_dict() for x in lesions.find(v.data, v.spacing, v.affine, min_mm3=s["lesion_min_mm3"],
                                                  merge_mm=s["lesion_merge_mm"])][:300]

    # -------------------------------------------------------------- plugins

    @app.get("/api/plugins")
    def list_plugins():
        lang = config.load()["language"] or "en"
        return [{**p, "name": plugins.text(p["name"], lang), "description": plugins.text(p["description"], lang)}
                for p in plugins.list_all()]

    @app.post("/api/plugins/install")
    async def install_plugin(request: Request):
        return {"id": plugins.install(Path((await request.json())["path"]))}

    @app.post("/api/plugins/{plugin_id}/{state_}")
    def switch_plugin(plugin_id: str, state_: str):
        if plugin_id not in {p["id"] for p in plugins.list_all()}:
            raise ImageProblem("err.not_a_plugin")
        plugins.set_enabled(plugin_id, state_ == "on")
        return {"ok": True}

    @app.delete("/api/plugins/{plugin_id}")
    def remove_plugin(plugin_id: str):
        plugins.remove(plugin_id)
        return {"ok": True}

    # -------------------------------------------------------------- language model

    @app.get("/api/assistant/models")
    def llm_models():
        return {"models": assistant.models(), "local": assistant.is_local(config.load()["llm"]["base_url"])}

    @app.post("/api/assistant/chat")
    async def chat(request: Request):
        b = await request.json()
        return await run_in_threadpool(assistant.chat, toolbox, b["messages"], b.get("language", "en"))

    # -------------------------------------------------------------- other programs

    @app.get("/api/external/tools")
    def external_tools():
        allowed = config.load()["external_api"]["allow_actions"]
        return [{"name": t.name, "description": t.description, "parameters": t.parameters, "action": t.action}
                for t in toolbox.values() if allowed or not t.action]

    @app.post("/api/external/tools/{name}")
    async def external_call(name: str, request: Request):
        body = await request.body()
        arguments = await request.json() if body else {}
        return await run_in_threadpool(tools.call, toolbox, name, arguments,
                                       config.load()["external_api"]["allow_actions"])

    # -------------------------------------------------------------- the page itself

    @app.get("/{path:path}")
    def static(path: str):
        f = (config.WEB / (path or "index.html")).resolve()
        if config.WEB.resolve() not in f.parents or not f.is_file():
            return Response(status_code=404)
        types = {".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".html": "text/html",
                 ".woff2": "font/woff2", ".svg": "image/svg+xml"}
        # Windows can have a wrong type for .js in its registry, so types are fixed here.
        return FileResponse(f, media_type=types.get(f.suffix, "application/octet-stream"))

    return app


def _public(s: dict) -> dict:
    out = {**s, "llm": {**s["llm"], "has_key": bool(s["llm"]["api_key"])}}
    out["llm"].pop("api_key")
    return out


def _scan(b: dict) -> dict:
    if b.get("folder"):
        folder = Path(b["folder"])
        if not datasets.looks_like_dataset(folder):
            raise ImageProblem("err.not_a_dataset")
        meta = config.read_json(folder / "dataset.json", {})
        if not meta.get("labels") or not meta.get("file_ending"):
            raise ImageProblem("err.old_dataset")
        count = sum(1 for p in (folder / "labelsTr").iterdir() if p.is_file())
        return {"mode": "dataset", "name": meta.get("name", folder.name), "cases": count,
                "labels": datasets._labels(meta), "channels": len(meta.get("channel_names", {}))}
    found = datasets.scan_pairs(Path(b["images"]), Path(b["labels"]))
    if not found["matched"]:
        raise ImageProblem("err.no_pairs")
    # Reading every label can take minutes; a sample is enough to ask for the class names.
    sample = found["matched"][:: max(1, len(found["matched"]) // 8)][:8]
    values = set()
    with imaging.ascii_tmp(config.workspace().tmp) as tmp:
        for case in sample:
            f = tmp / "label.nii.gz"
            imaging.to_nifti(found["_labels"][case], f, config.workspace().tmp)
            values |= set(datasets.label_values([f]))
        # Air is about -1000 in a CT. Nothing else has such values, so the question can be prefilled.
        kinds = []
        for channel in range(found["channels"]):
            f = tmp / "image.nii.gz"
            files = found["_images"][sample[0]]
            imaging.to_nifti(files[sorted(files)[min(channel, len(files) - 1)]], f, config.workspace().tmp)
            kinds.append("CT" if float(imaging.read_volume(f).data.min()) < -500 else "MRI")
    return {"mode": "pairs", "cases": len(found["matched"]), "channels": found["channels"],
            "images_without_label": found["images_without_label"], "labels_without_image": found["labels_without_image"],
            "values": sorted(v for v in values if v), "kinds": kinds}


def _send_volume(path: Path) -> Response:
    """NIfTI as it is; other formats are converted once and kept in the cache."""
    kind = imaging.ending(path.name)
    if kind not in imaging.NIFTI:
        ws = config.workspace()
        name = hashlib.sha1(f"{path}{path.stat().st_mtime_ns}".encode()).hexdigest()
        cached = ws.base / "cache" / "volumes" / f"{name}.nii.gz"
        if not cached.is_file():
            imaging.to_nifti(path, cached, ws.tmp)
        path = cached
    headers = {"Cache-Control": "private, max-age=600"}
    if path.name.lower().endswith(".nii"):
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=1) as z:
            z.write(path.read_bytes())
        return Response(buf.getvalue(), media_type="application/octet-stream", headers=headers)
    return FileResponse(path, media_type="application/octet-stream", headers=headers)
