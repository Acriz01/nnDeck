"""Does the engine work on this computer? Runs a real calculation instead of trusting versions."""
from common import emit, guarded


def main():
    import torch
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "gpus": [], "gpu_works": False,
            "gpu_error": "", "nnunet": ""}
    try:
        from importlib.metadata import version
        info["nnunet"] = version("nnunetv2")
    except Exception as e:                           # noqa: BLE001
        info["nnunet_error"] = str(e)
    if info["cuda"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({"name": p.name, "vram_gb": round(p.total_memory / 1024 ** 3, 1)})
        try:
            # A card that is too new or too old for this PyTorch shows up as available and fails here.
            net = torch.nn.Conv3d(1, 4, 3, padding=1).cuda()
            with torch.autocast("cuda"):
                net(torch.randn(1, 1, 16, 32, 32, device="cuda")).sum().backward()
            info["gpu_works"] = True
        except Exception as e:                       # noqa: BLE001
            info["gpu_error"] = str(e)[:400]
    emit("probe", **info)


guarded(main)
