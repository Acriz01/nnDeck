"""Engine: nnU-Net v2, unchanged, in its own environment."""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from .. import config
from .base import Engine

NNUNET = "nnunetv2==2.9.2"
# torchvision comes along because one of nnU-Net's packages needs it. Installed on its own later, pip's
# plain CPU build would end up next to a CUDA PyTorch, and the two do not work together.
TORCH = ["torch>=2.7,!=2.9.*", "torchvision"]           # 2.9 trains 3D networks much slower
TORCH_OLD_CARDS = ["torch==2.8.*", "torchvision==0.23.*"]     # has a CUDA 12.6 build for cards before RTX 20


def uv() -> str:
    exe = config.ROOT / "bin" / ("uv.exe" if os.name == "nt" else "uv")
    return str(exe) if exe.exists() and (os.name == "nt") == (exe.suffix == ".exe") else (shutil.which("uv") or "uv")


def custom_trainer_name(slug: str, epochs: int) -> str:
    return f"nnDeckTrainer_{slug}_{epochs}epochs"


class NnUNet(Engine):
    id = "nnunet"
    name = "nnU-Net"
    epoch_choices = (5, 100, 250, 500, 1000)

    def env_dir(self) -> Path:
        return config.USERDATA / "engines" / "nnunet"

    def python(self) -> Path | None:
        chosen = config.load()["engine_python"]
        if chosen:
            return Path(chosen)
        sub = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        p = self.env_dir() / sub
        return p if p.exists() and (self.env_dir() / "nndeck_ready").exists() else None

    def install_steps(self, machine) -> list[dict]:
        env = self.env_dir()
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        gpu = machine.best_gpu()
        torch_cmd = [uv(), "pip", "install", "--python", str(python)]
        if gpu and 0 < gpu.compute_cap < 7.0:
            torch_cmd += [*TORCH_OLD_CARDS, "--torch-backend", "cu126"]
        elif sys.platform in ("win32", "linux"):
            # uv looks at the driver and takes the matching build: CUDA, or CPU without a card.
            torch_cmd += [*TORCH, "--torch-backend", "auto" if gpu else "cpu"]
        else:
            torch_cmd += TORCH
        return [
            {"key": "engine.step.python", "command": [uv(), "venv", "--python", "3.12", "--allow-existing", str(env)]},
            {"key": "engine.step.torch", "command": torch_cmd},
            {"key": "engine.step.nnunet", "command": [uv(), "pip", "install", "--python", str(python), NNUNET]},
        ]

    def mark_ready(self) -> None:
        (self.env_dir() / "nndeck_ready").write_text(NNUNET, encoding="ascii")

    def command(self, step: str, job_file: Path) -> list[str]:
        return [str(self.python()), "-u", str(config.RUNNER / f"{step}.py"), str(job_file)]

    def environment(self, plan) -> dict[str, str]:
        ws = config.workspace()
        env = {
            "nnUNet_raw": str(ws.raw), "nnUNet_preprocessed": str(ws.preprocessed),
            "nnUNet_results": str(ws.results), "nnUNet_extTrainer": str(ws.trainers),
            "nnUNet_n_proc_DA": str(plan.augment_workers), "nnUNet_def_n_proc": str(plan.preprocess_workers),
            "nnUNet_wandb_enabled": "0", "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True" if os.name != "nt" else "",
        }
        if plan.gpu_index >= 0:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"          # same numbering as nvidia-smi
            env["CUDA_VISIBLE_DEVICES"] = str(plan.gpu_index)
        return env

    def trainer(self, epochs: int, custom_model: str | None) -> str:
        if epochs not in self.epoch_choices:
            raise ValueError(f"epochs must be one of {self.epoch_choices}")
        if custom_model:
            return self._write_custom_trainer(custom_model, epochs)
        return "nnUNetTrainer" if epochs == 1000 else f"nnUNetTrainer_{epochs}epochs"

    def _write_custom_trainer(self, slug: str, epochs: int) -> str:
        if not re.fullmatch(r"[A-Za-z0-9]+", slug):
            raise ValueError("bad model name")
        ws = config.workspace()
        meta = config.read_json(ws.custom_models / slug / "model.json")
        if not meta:
            raise ValueError("unknown model")
        name = custom_trainer_name(slug, epochs)
        package = ws.trainers / f"nndeck_{slug.lower()}"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        shutil.copytree(ws.custom_models / slug / "code", package / "network_code", dirs_exist_ok=True)
        shared = (config.RUNNER / "custom_network.py").read_text(encoding="utf-8")
        body = _TRAINER.format(name=name, epochs=epochs, lr=repr(float(meta["learning_rate"])), file=meta["file"],
                               class_name=meta["class_name"], extra=repr(meta.get("extra", {})))
        (package / f"{name}.py").write_text(shared + body, encoding="utf-8")
        return name


_TRAINER = '''

# ---------------------------------------------------------------- written by nnDeck
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

_CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "network_code")


class {name}(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = {epochs}
        self.initial_lr = {lr}
        self.enable_deep_supervision = False

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return build(_CODE, {file!r}, {class_name!r}, {extra}, num_input_channels, num_output_channels)

    def set_deep_supervision_enabled(self, enabled):
        pass                       # the network has one output

    def initialize(self):
        first = not self.was_initialized
        super().initialize()
        if first and self.device.type == "cuda" and not self.is_ddp:
            self.batch_size = largest_batch(self.network, self.num_input_channels, self.configuration_manager.patch_size,
                                            self.batch_size, self.device, self.print_to_log_file)
'''
