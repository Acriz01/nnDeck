"""The slot a training engine plugs into.

nnDeck's pages, job queue, viewer, lesion analysis and interfaces only talk to this class.
An engine lives in its own Python environment and is started as a separate process, so it
can have completely different dependencies, crash without taking nnDeck down, and be
replaced, including by a network and training loop written from scratch.

A step script gets one JSON file as argument and reports through ``@@ND {json}`` lines on
standard output (see ``engine_runner/common.py``):

========= ====================================================================
prepare   emits ``plan`` with ``configuration`` and ``plans``
train     one fold; emits ``network``, ``epoch`` and finally ``done``
predict   writes ``<case>.nii.gz`` and ``confidence/<case>.nii.gz`` (0-100)
probe     emits ``probe``: does the engine work here, on which device
========= ====================================================================
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Engine(ABC):
    id: str
    name: str

    @abstractmethod
    def python(self) -> Path | None:
        """Interpreter of the engine's environment, or None when it is not installed."""

    @abstractmethod
    def install_steps(self, machine) -> list[dict]:
        """Commands that set the engine up: [{"key": translation key, "command": [...]}]."""

    @abstractmethod
    def command(self, step: str, job_file: Path) -> list[str]:
        ...

    @abstractmethod
    def environment(self, plan) -> dict[str, str]:
        ...

    @abstractmethod
    def trainer(self, epochs: int, custom_model: str | None) -> str:
        """Name of the training recipe. Also makes sure that it exists."""

    epoch_choices: tuple[int, ...] = ()

    def installed(self) -> bool:
        p = self.python()
        return bool(p and p.exists())
