"""Installed engines. A new engine is one class (see ``base.py``) and one line here."""
from .nnunet import NnUNet

ENGINES = {e.id: e for e in (NnUNet(),)}


def get(engine_id: str = "nnunet"):
    return ENGINES[engine_id]
