"""Try out an imported network before any long training starts."""
import traceback

from common import emit, fail, guarded, read_job
from custom_network import build, candidates, load_module


def try_dimension(job, dims):
    import torch
    patch = [64, 64, 64] if dims == 3 else [128, 128]
    n_in, n_out = job.get("n_in", 1), job.get("n_out", 3)
    try:
        net = build(job["code_dir"], job["file"], job["class_name"], job.get("extra", {}), n_in, n_out)
        x = torch.randn(2, n_in, *patch)
        y = net(x)
        y.float().mean().backward()
    except Exception as e:                           # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if tuple(y.shape) != (2, n_out, *patch):
        return {"ok": False, "error": f"output {tuple(y.shape)}, expected {(2, n_out, *patch)}"}
    y = y.detach().float()
    # nnU-Net's loss applies softmax itself. A network that already ends in sigmoid or softmax
    # would get it twice, can never be confident, and learns badly without any error message.
    activated = bool(y.min() >= 0 and y.max() <= 1)
    unused = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    return {"ok": True, "parameters": sum(p.numel() for p in net.parameters()), "already_activated": activated,
            "unused_parameters": len(unused)}


def main():
    job = read_job()
    try:
        module = load_module(job["code_dir"], job["file"])
    except Exception as e:                           # noqa: BLE001
        traceback.print_exc()
        fail("err.model_import", f"{type(e).__name__}: {e}")
    names = candidates(module)
    if not names:
        fail("err.model_no_class", job["file"])
    chosen = job.get("class_name") or names[0]
    if chosen not in names:
        fail("err.model_no_class", chosen)
    job["class_name"] = chosen
    emit("model", classes=names, class_name=chosen, d2=try_dimension(job, 2), d3=try_dimension(job, 3))


guarded(main)
