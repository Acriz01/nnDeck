"""MCP server: lets Claude Desktop, Cursor, LM Studio and others use nnDeck.

Started by the other program over standard input/output. It holds no data itself and passes
every call to the running nnDeck window, where the user's permissions apply. So nothing is
reachable while nnDeck is closed or the interface is switched off in the settings.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from . import __version__, config

server = MCPServer("nnDeck", version=__version__, instructions=(
    "nnDeck trains and applies medical image segmentation models on this computer. Results are for research, "
    "come from a model and need to be checked by a physician. Images and patient names are never returned."))


def _call(name: str, **arguments) -> str:
    where = config.read_json(config.USERDATA / "running.json")
    if not where:
        return "nnDeck is not open. Ask the user to start nnDeck first."
    try:
        r = httpx.post(f"http://127.0.0.1:{int(where['port'])}/api/external/tools/{name}", json=arguments, timeout=60,
                       headers={"Authorization": f"Bearer {config.api_token()}"}, trust_env=False)
    except httpx.HTTPError:
        return "nnDeck is not open. Ask the user to start nnDeck first."
    if r.status_code == 403:
        return "The user has switched this interface off. It can be switched on in nnDeck under Settings."
    return json.dumps(r.json(), ensure_ascii=False)


@server.tool()
def list_datasets() -> str:
    """List the data sets with their classes and number of cases."""
    return _call("list_datasets")


@server.tool()
def list_models() -> str:
    """List trained models with their mean Dice from cross-validation."""
    return _call("list_models")


@server.tool()
def get_model_quality(model: Annotated[str, Field(description="model key from list_models")]) -> str:
    """Quality of one model: Dice, lesions found and missed, false alarms, and the weakest cases."""
    return _call("get_model_quality", model=model)


@server.tool()
def list_analyses() -> str:
    """List analyses of new images."""
    return _call("list_analyses")


@server.tool()
def get_findings(analysis: Annotated[str, Field(description="analysis id from list_analyses")],
                 case: Annotated[str, Field(description="one case, for example case_001; empty for all")] = "") -> str:
    """Findings of an analysis: class, volume, diameters, position and confidence of every lesion."""
    return _call("get_findings", analysis=analysis, case=case)


@server.tool()
def get_computer() -> str:
    """Hardware of this computer and the training settings chosen for it."""
    return _call("get_computer")


@server.tool()
def list_jobs() -> str:
    """Running and finished work with progress and remaining time."""
    return _call("list_jobs")


@server.tool()
def start_training(dataset: Annotated[str, Field(description="data set key from list_datasets")],
                   epochs: Literal[5, 100, 250, 500, 1000] = 250, all_folds: bool = False,
                   custom_model: Annotated[str, Field(description="name of an imported network, or empty")] = "") -> str:
    """Start training a model. Takes hours to days. Only works when the user has allowed actions."""
    return _call("start_training", dataset=dataset, epochs=epochs, all_folds=all_folds, custom_model=custom_model)


@server.tool()
def stop_job(job: Annotated[str, Field(description="job id from list_jobs")]) -> str:
    """Stop a running or waiting job. Only works when the user has allowed actions."""
    return _call("stop_job", job=job)


if __name__ == "__main__":
    server.run()
