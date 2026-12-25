"""Look at the computer and choose training settings for it.

The user never has to know what a patch size is: this module turns "RTX 5060 Ti, 16 GB,
56 GB RAM" into an nnU-Net planner, a memory target, worker counts and an honest estimate
of how long training takes.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field

import psutil

NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# Hours for one fold of 1000 epochs, from the nnU-Net documentation, measured on an A100.
_A100_HOURS = {"standard": 9.0, "M": 12.0, "L": 35.0, "XL": 66.0}


@dataclass
class Gpu:
    index: int
    name: str
    vram_gb: float
    free_gb: float
    driver: str = ""
    compute_cap: float = 0.0


@dataclass
class Machine:
    os: str
    cpu: str
    cores: int
    threads: int
    ram_gb: float
    free_disk_gb: float
    gpus: list[Gpu] = field(default_factory=list)
    other_gpu: str = ""

    def best_gpu(self) -> Gpu | None:
        return max(self.gpus, key=lambda g: g.vram_gb, default=None)

    def to_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=NO_WINDOW, encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia() -> list[Gpu]:
    fields = "index,name,memory.total,memory.free,driver_version,compute_cap"
    text = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(Gpu(index=int(parts[0]), name=parts[1].replace("NVIDIA ", ""),
                            vram_gb=round(float(parts[2]) / 1024, 1), free_gb=round(float(parts[3]) / 1024, 1),
                            driver=parts[4], compute_cap=float(parts[5]) if len(parts) > 5 else 0.0))
        except ValueError:
            continue
    return gpus


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _other_gpu() -> str:
    """A display adapter that is not NVIDIA, so the page can explain why it is not used."""
    if sys.platform != "win32":
        return ""
    out = _run(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController).Name -join '; '"], timeout=15)
    names = [n.strip() for n in out.split(";") if n.strip() and "nvidia" not in n.lower()]
    return "; ".join(names)


def _os_name() -> str:
    if sys.platform == "win32":
        build = sys.getwindowsversion().build
        return f"Windows {'11' if build >= 22000 else '10'}"
    return f"{platform.system()} {platform.release()}"


def inspect(workspace_path) -> Machine:
    gpus = _nvidia()
    return Machine(
        os=_os_name(), cpu=_cpu_name(),
        cores=psutil.cpu_count(logical=False) or 1, threads=psutil.cpu_count() or 1,
        ram_gb=round(psutil.virtual_memory().total / 1024 ** 3, 1),
        free_disk_gb=round(shutil.disk_usage(str(workspace_path)).free / 1024 ** 3, 1),
        gpus=gpus, other_gpu="" if gpus else _other_gpu())


@dataclass
class Plan:
    """What nnDeck will use on this computer. ``notes`` are translation keys."""
    can_train: bool
    device: str                  # cuda | cpu
    gpu_index: int
    planner: str
    plans_name: str
    vram_target_gb: float
    size: str                    # standard | M | L | XL
    allow_3d: bool
    augment_workers: int
    preprocess_workers: int
    predict_workers: int
    notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def recommend(m: Machine) -> Plan:
    """Map the machine to nnU-Net settings.

    nnU-Net's presets aim at 8 GB (standard and ResEnc M), 24 GB (L) and 40 GB (XL) cards.
    Between those sizes the documented way is a preset planner with another memory target
    and its own plans name, which is what is done here. About 1.5-2 GB stay free because a
    desktop computer also draws its screens with the same card.
    """
    gpu = m.best_gpu()
    notes: list[str] = []
    ram_workers = max(1, int((m.ram_gb - 6) // 3))
    augment = max(2, min(12, m.threads - 2, ram_workers))
    preprocess = max(1, min(8, m.cores - 1, int((m.ram_gb - 4) // 6)))
    predict = max(1, min(3, int((m.ram_gb - 8) // 8)))
    if m.ram_gb < 16:
        notes.append("hw.note.low_ram")
    if m.free_disk_gb < 50:
        notes.append("hw.note.low_disk")

    if gpu is None:
        notes.insert(0, "hw.note.other_gpu" if m.other_gpu else "hw.note.no_gpu")
        return Plan(False, "cpu", -1, "ExperimentPlanner", "nnUNetPlans", 8, "standard", False,
                    min(augment, 4), preprocess, 1, notes)

    v = gpu.vram_gb
    if v >= 39:
        size, planner, name, target = "XL", "nnUNetPlannerResEncXL", "nnUNetResEncUNetXLPlans", 40
    elif v >= 23:
        size, planner, name, target = "L", "nnUNetPlannerResEncL", "nnUNetResEncUNetLPlans", 24
    elif v >= 11.5:
        target = int(v - 2)
        size, planner, name = "M", "nnUNetPlannerResEncM", f"nnUNetResEncUNetPlans_{target}G"
    elif v >= 9.5:
        size, planner, name, target = "M", "nnUNetPlannerResEncM", "nnUNetResEncUNetMPlans", 8
    elif v >= 5.5:
        # An 8 GB card cannot give nnU-Net's 8 GB default while Windows also uses it.
        target = max(4, int(v - 1.5))
        size, planner, name = "standard", "ExperimentPlanner", f"nnUNetPlans_{target}G"
        notes.append("hw.note.small_gpu")
    else:
        target = 4
        size, planner, name = "standard", "ExperimentPlanner", "nnUNetPlans_4G"
        notes.append("hw.note.tiny_gpu")
    if 0 < gpu.compute_cap < 7.0:
        notes.append("hw.note.old_gpu")
    return Plan(v >= 3.5, "cuda", gpu.index, planner, name, float(target), size, v >= 5.5,
                augment, preprocess, predict, notes)


def rough_hours(size: str, epochs: int, folds: int) -> tuple[float, float]:
    """Range of hours before training starts. After the first epochs the measured time replaces it.

    The published numbers come from an A100. Measured on desktop cards, the standard 3D network
    took about twice as long on an RTX 5080 and about four times as long on an RTX 5060 Ti.
    """
    base = _A100_HOURS.get(size, 9.0) * epochs / 1000 * folds
    return round(base * 1.5, 1), round(base * 4.5, 1)


def keep_awake(on: bool) -> None:
    """Stop Windows from going to sleep in the middle of an overnight training."""
    if os.name != "nt":
        return
    import ctypes
    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system_required if on else 0))
