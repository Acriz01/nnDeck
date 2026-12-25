"""What a language model or another program may ask nnDeck for.

One list, used by the built-in assistant, the HTTP API and the MCP server. Answers hold
case names, measurements and settings. They never hold images, original file names, folder
paths or anything read from DICOM patient fields. Case names are numbers unless the user
imported a data set with its own file names or linked an existing one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import config, custom_models, datasets, engines, hardware, results, work
from .imaging import ImageProblem


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable
    action: bool = False         # starts or stops something, so it needs the user's permission


def _object(**properties) -> dict:
    required = [k for k, v in properties.items() if not v.pop("optional", False)]
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _text(description: str, optional: bool = False) -> dict:
    return {"type": "string", "description": description, "optional": optional}


def build(center) -> dict[str, Tool]:
    def list_datasets():
        keep = ("key", "name", "cases", "test_cases", "channels", "labels", "read_only")
        return [{k: d[k] for k in keep} for d in datasets.list_all()]

    def list_models():
        keep = ("key", "name", "dataset_name", "trainer", "configuration", "epochs", "dice", "folds_ready", "network",
                "parameters", "labels")
        return [{k: m[k] for k in keep} for m in results.list_all()]

    def get_model_quality(model: str):
        d = results.describe(model)
        cases = results.per_case(model)
        worst = sorted((c for c in cases.items() if c[1]["dice"] is not None), key=lambda c: c[1]["dice"])[:10]
        return {"model": model, "mean_dice_over_folds": d["dice"], "folds_checked": d["folds_checked"],
                "cases": len(cases), "lesion_level": d["lesions"],
                "ten_lowest_cases": [{"case": k, "dice": v["dice"], "labels": v["labels"]} for k, v in worst],
                "note": "Dice values come from cross-validation on the training data set, not from new patients."}

    def list_analyses():
        keep = ("id", "created", "model_name", "cases", "lesions")
        return [{k: a[k] for k in keep} for a in work.analyses()]

    def get_findings(analysis: str, case: str = ""):
        d = work.analysis(analysis)
        rows = [c for c in d["cases"] if not case or c["case"] == case]
        return {"model": d["model_name"], "cases": rows,
                "note": "Research use only. Produced by a model, not confirmed by a physician."}

    def get_computer():
        m = hardware.inspect(config.workspace().base)
        return {"machine": m.to_dict(), "chosen_settings": hardware.recommend(m).to_dict(),
                "engine_installed": engines.get().installed()}

    def list_jobs():
        keep = ("id", "kind", "state", "progress", "stage", "stage_values", "info", "error")
        jobs = sorted(center.jobs.values(), key=lambda j: -j.created)[:20]
        out = [{k: v for k, v in j.to_dict(False).items() if k in keep} for j in jobs]
        for row in out:
            # Technical details can hold folder paths, and those can hold names.
            row["error"] = row["error"]["key"] if row["error"] else None
        return out

    def start_training(dataset: str, epochs: int = 250, all_folds: bool = False, custom_model: str = ""):
        datasets.own_dataset_id(dataset)
        if custom_model:
            custom_models.get(custom_model)
        if epochs not in engines.get().epoch_choices:
            raise ImageProblem("err.epochs", choices=str(engines.get().epoch_choices))
        name = datasets.describe(dataset)["name"]
        job = center.start("train", name, {"dataset": dataset, "epochs": epochs, "configuration": "auto",
                                           "folds": [0, 1, 2, 3, 4] if all_folds else [0],
                                           "custom_model": custom_model or None})
        return {"job": job.id, "state": job.state}

    def stop_job(job: str):
        if job not in center.jobs:
            raise ImageProblem("err.no_such_job")
        return {"job": job, "state": center.stop(job).state,
                "note": "A training stops after the current epoch and can be resumed."}

    items = [
        Tool("list_datasets", "List the data sets with their classes and number of cases.", _object(), list_datasets),
        Tool("list_models", "List trained models with their mean Dice from cross-validation.", _object(), list_models),
        Tool("get_model_quality", "Quality of one model: Dice, lesions found and missed, false alarms, and the weakest "
             "cases with the reason for a zero.", _object(model=_text("model key from list_models")), get_model_quality),
        Tool("list_analyses", "List analyses of new images.", _object(), list_analyses),
        Tool("get_findings", "Findings of an analysis: for every lesion its class, volume, diameters, position and "
             "confidence.", _object(analysis=_text("analysis id from list_analyses"),
                                    case=_text("one case, for example case_001", True)), get_findings),
        Tool("get_computer", "Hardware of this computer and the training settings chosen for it.", _object(),
             get_computer),
        Tool("list_jobs", "Running and finished work with progress and remaining time.", _object(), list_jobs),
        Tool("start_training", "Start training a model on a data set. Takes hours to days.",
             _object(dataset=_text("data set key from list_datasets"),
                     epochs={"type": "integer", "enum": list(engines.get().epoch_choices), "optional": True},
                     all_folds={"type": "boolean", "description": "train all five folds", "optional": True},
                     custom_model=_text("name of an imported network", True)), start_training, True),
        Tool("stop_job", "Stop a running or waiting job.", _object(job=_text("job id from list_jobs")), stop_job, True),
    ]
    return {t.name: t for t in items}


def call(tools: dict[str, Tool], name: str, arguments: dict, allow_actions: bool) -> dict:
    tool = tools.get(name)
    if not tool:
        return {"error": f"unknown tool {name}"}
    if tool.action and not allow_actions:
        return {"error": "The user has not allowed other programs to start or stop work. "
                         "They can change this in nnDeck under Settings."}
    known = tool.parameters["properties"]
    try:
        return {"result": tool.run(**{k: v for k, v in (arguments or {}).items() if k in known})}
    except ImageProblem as e:
        return {"error": e.key, "values": e.values}
    except TypeError as e:
        return {"error": f"wrong arguments: {e}"}
