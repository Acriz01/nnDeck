"""Use the user's own PyTorch network inside nnU-Net.

nnDeck writes a copy of this file, plus a small trainer class, for every imported network,
so a trained model stays usable without nnDeck. Keep it free of nnDeck imports.
"""
import importlib.util
import inspect
import os
import re
import sys

import torch
from torch import nn

IN_NAMES = ("in_channels", "in_ch", "in_chans", "input_channels", "n_channels", "num_input_channels", "in_channel",
            "img_ch", "inchannels", "channels_in", "in_c")
OUT_NAMES = ("out_channels", "out_ch", "num_classes", "n_classes", "output_channels", "num_output_channels", "classes",
             "out_chans", "out_channel", "output_ch", "channels_out", "out_c", "nclasses", "num_class")


def load_module(code_dir: str, file: str):
    """Import ``file`` (relative to ``code_dir``) with its neighbours importable as well."""
    path = os.path.join(code_dir, file)
    for folder in (code_dir, os.path.dirname(path)):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    name = os.path.splitext(file)[0].replace("\\", "/").replace("/", ".")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def channel_arguments(cls):
    """Which constructor arguments are the input and output channels? (None, None) if unknown."""
    names = list(inspect.signature(cls.__init__).parameters)[1:]
    low = {n.lower(): n for n in names}
    return (next((low[n] for n in IN_NAMES if n in low), None),
            next((low[n] for n in OUT_NAMES if n in low), None))


def candidates(module):
    """Network classes defined in this file that can be told their channel counts.

    Complete networks come first, largest first. Building blocks (classes that another class in
    the file uses) come last: picking a block by accident would train happily and mean nothing.
    """
    out = []
    for name, cls in vars(module).items():
        if isinstance(cls, type) and issubclass(cls, nn.Module) and cls.__module__ == module.__name__:
            a, b = channel_arguments(cls)
            if not (a and b):
                continue
            params = list(inspect.signature(cls.__init__).parameters.values())[1:]
            missing = [p.name for p in params if p.default is p.empty and p.name not in (a, b)
                       and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            if not missing:
                out.append(name)

    def is_block(name):
        word = re.compile(rf"\b{re.escape(name)}\s*\(")
        for other in out:
            if other != name:
                body = inspect.getsource(getattr(module, other)).split("\n", 1)[-1]   # without "class X(Base):"
                if word.search(body):
                    return True
        return False

    def size(name):
        cls = getattr(module, name)
        a, b = channel_arguments(cls)
        try:
            return sum(p.numel() for p in cls(**{a: 1, b: 2}).parameters())
        except Exception:                            # noqa: BLE001 - the real check reports it properly
            return 0
    return sorted(out, key=lambda n: (is_block(n), -size(n)))


class NNDeckNetwork(nn.Module):
    """Wraps the user's network and returns only its main output."""

    def __init__(self, model):
        super().__init__()
        self.nndeck_model = model

    def forward(self, x):
        out = self.nndeck_model(x)
        while not torch.is_tensor(out):
            out = next(iter(out.values())) if isinstance(out, dict) else out[0]
        return out


def build(code_dir, file, class_name, extra, n_in, n_out):
    cls = getattr(load_module(code_dir, file), class_name)
    a, b = channel_arguments(cls)
    return NNDeckNetwork(cls(**{**extra, a: n_in, b: n_out}))


def largest_batch(net, n_in, patch, start, device, log=print):
    """Halve the batch until one training step fits on the graphics card.

    nnU-Net plans its batch size for its own network. A foreign one can need several times
    more memory, and running out after an hour is worse than testing for a few seconds.
    """
    batch = start
    while True:
        try:
            with torch.autocast("cuda"):
                net(torch.randn(batch, n_in, *patch, device=device)).float().square().mean().backward()
            net.zero_grad(set_to_none=True)
            used = torch.cuda.max_memory_allocated(device)
            total = torch.cuda.get_device_properties(device).total_memory
            if used < 0.9 * total or batch <= 2:
                return batch
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
        finally:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        batch = max(1, batch // 2)
        log(f"[nnDeck] batch size reduced to {batch} so that this network fits on the graphics card")
