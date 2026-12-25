"""Shared by the scripts that run inside the engine's own Python environment.

nnDeck starts these scripts as separate processes. They print normal text (kept in the
log) and, between it, single lines that start with ``@@ND`` and carry JSON for nnDeck.
This folder must not import anything from the ``nndeck`` package: the engine environment
does not have it, so any engine can be replaced without touching the rest.
"""
import json
import os
import sys
import traceback

MARK = "@@ND "


def emit(event: str, **data) -> None:
    sys.stdout.write("\n" + MARK + json.dumps({"event": event, **data}, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def fail(key: str, detail: str = "", **data) -> None:
    emit("error", key=key, detail=detail[-1500:], **data)
    sys.exit(3)


def stop_requested() -> bool:
    path = os.environ.get("NNDECK_STOP_FILE", "")
    return bool(path) and os.path.exists(path)


def guarded(main) -> None:
    """Run main and turn well-known failures into messages a non-programmer understands."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:                       # noqa: BLE001 - last line of defence
        traceback.print_exc()
        text = f"{type(e).__name__}: {e}"
        low = text.lower()
        if "out of memory" in low and ("cuda" in low or "OutOfMemory" in type(e).__name__):
            fail("err.gpu_memory", text)
        if "no space left" in low or getattr(e, "errno", None) == 28 or getattr(e, "winerror", None) == 112:
            fail("err.disk_full", text)
        if isinstance(e, MemoryError) or "paging file" in low or getattr(e, "winerror", None) == 1455:
            fail("err.ram", text)
        fail("err.engine", text)


def read_job() -> dict:
    with open(sys.argv[1], encoding="utf-8") as f:
        return json.load(f)


def confidence_file(probabilities, segmentation, properties, reader_writer, target: str) -> None:
    """Save how sure the model is, 0-100 per voxel, with exactly the geometry of the segmentation.

    nnU-Net's probability files are in its internal orientation and huge. Writing this map with
    the same reader/writer as the segmentation puts it in the image's space, so the rest of
    nnDeck needs to know nothing about axis orders.
    """
    import numpy as np
    n = probabilities.shape[0]
    out = np.zeros(segmentation.shape, np.uint8)
    for c in range(1, n):
        mask = segmentation == c
        if mask.any():
            out[mask] = np.clip(np.rint(probabilities[c][mask] * 100), 1, 100).astype(np.uint8)
    reader_writer.write_seg(out, target, properties)
