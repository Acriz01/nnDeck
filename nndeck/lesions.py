"""From a segmentation to findings: which lesions, where, how big, how sure.

nnU-Net answers "which voxels". A doctor asks "how many nodules, and where". This module is
nnDeck's own detection layer. It works on any segmentation, from any engine:

* ``find``      connected regions with position, volume, diameters and confidence
* ``match``     compare found lesions with annotated ones, one to one
* ``froc``      sensitivity against false alarms per scan, and average precision
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError

_FULL = np.ones((3, 3, 3), bool)      # voxels touching at a corner belong together


@dataclass
class Lesion:
    number: int
    label: int
    volume_mm3: float
    longest_mm: float                  # longest diameter within one axial slice
    sphere_mm: float                   # diameter of a ball of the same volume
    center_vox: tuple[int, int, int]   # a voxel inside the lesion
    center_mm: tuple[float, float, float]
    point_mm: tuple[float, float, float]   # center_vox in patient coordinates
    box: tuple[tuple[int, int, int], tuple[int, int, int]]
    slices: tuple[int, int]
    confidence: float | None           # 0..1, None when the model gave no probabilities
    mean_intensity: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _axial_axis(affine: np.ndarray) -> int:
    """The array axis that runs head to foot, whatever order the file uses."""
    return int(np.argmax(np.abs(affine[2, :3])))


def _longest_in_slice(mask: np.ndarray, spacing, axis: int) -> float:
    in_plane = [a for a in range(3) if a != axis]
    step = np.array([spacing[a] for a in in_plane])
    best = 0.0
    for k in range(mask.shape[axis]):
        plane = np.take(mask, k, axis=axis)
        pts = np.argwhere(plane)
        if len(pts) == 0:
            continue
        # Corners of the voxels, so a lesion of one voxel measures one voxel and not zero.
        extent = (np.ptp(pts, axis=0) + 1) * step
        if np.hypot(*extent) <= best:
            continue
        corners = (pts[:, None, :] + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])).reshape(-1, 2) * step
        corners = np.unique(corners, axis=0)
        try:
            hull = corners[ConvexHull(corners).vertices]
        except (QhullError, ValueError):
            hull = corners
        d = hull[:, None, :] - hull[None, :, :]
        best = max(best, float(np.sqrt((d ** 2).sum(-1)).max()))
    return best


def _components(mask: np.ndarray, spacing, merge_mm: float) -> tuple[np.ndarray, int]:
    if merge_mm <= 0:
        return ndimage.label(mask, structure=_FULL)
    # Regions closer than merge_mm count as one lesion: grow by half the gap, label, cut back.
    near = ndimage.distance_transform_edt(~mask, sampling=spacing) <= merge_mm / 2
    labels, n = ndimage.label(near, structure=_FULL)
    labels[~mask] = 0
    return labels, n


def find(seg: np.ndarray, spacing, affine: np.ndarray, confidence: np.ndarray | None = None,
         image: np.ndarray | None = None, min_mm3: float = 0.0, merge_mm: float = 0.0,
         labels: list[int] | None = None) -> list[Lesion]:
    voxel = float(np.prod(spacing))
    axis = _axial_axis(affine)
    out: list[Lesion] = []
    wanted = labels or [int(v) for v in np.unique(seg) if v != 0]
    for label in wanted:
        full = seg == label
        boxes = ndimage.find_objects(full.astype(np.uint8))
        if not boxes or boxes[0] is None:
            continue
        # Work in the box around this label only: a CT has 100 million voxels, a nodule 500.
        pad = [int(np.ceil(merge_mm / s)) + 1 for s in spacing]
        window = tuple(slice(max(0, b.start - p), min(n, b.stop + p)) for b, p, n in zip(boxes[0], pad, seg.shape))
        origin = np.array([w.start for w in window])
        comp, n = _components(full[window], spacing, merge_mm)
        for i, box in enumerate(ndimage.find_objects(comp, max_label=n), start=1):
            if box is None:
                continue
            part = comp[box] == i
            count = int(part.sum())
            volume = count * voxel
            if count == 0 or volume < min_mm3:
                continue
            start = origin + np.array([b.start for b in box])
            stop = origin + np.array([b.stop for b in box])
            pts = np.argwhere(part)
            middle = pts.mean(0)
            # The centre of a ring lies outside it, so take the lesion voxel closest to the centre.
            inside = pts[np.argmin((((pts - middle) * np.array(spacing)) ** 2).sum(1))] + start
            glob = tuple(slice(a, b) for a, b in zip(start, stop))
            conf = None
            if confidence is not None:
                # The mean, not the maximum: nnU-Net is almost always "100 % sure" somewhere inside
                # a lesion, which tells a reader nothing and cannot rank lesions.
                conf = round(float(confidence[glob][part].mean()), 3)
            mean = round(float(image[glob][part].mean()), 1) if image is not None else None
            mm = affine @ np.array([*(middle + start), 1.0])
            point = affine @ np.array([*inside, 1.0])
            out.append(Lesion(0, int(label), round(volume, 1),
                              round(_longest_in_slice(part, spacing, axis), 1),
                              round(float((6 * volume / np.pi) ** (1 / 3)), 1),
                              tuple(int(v) for v in inside), tuple(round(float(v), 1) for v in mm[:3]),
                              tuple(round(float(v), 2) for v in point[:3]),
                              (tuple(int(v) for v in start), tuple(int(v) - 1 for v in stop)),
                              (int(start[axis]), int(stop[axis]) - 1), conf, mean))
    out.sort(key=lambda x: (x.label, -x.volume_mm3))
    for i, lesion in enumerate(out, start=1):
        lesion.number = i
    return out


# ------------------------------------------------------------------ quality per lesion

@dataclass
class CaseMatch:
    """Result for one case. ``scores`` belong to the found lesions, ``hit`` says whether
    each of them matches an annotated lesion."""
    annotated: int
    found: int
    hits: int
    scores: list[float]
    hit: list[bool]
    specks: int = 0                    # annotated fragments below the size limit, not counted


def match(pred: np.ndarray, truth: np.ndarray, spacing, label: int = 1, confidence: np.ndarray | None = None,
          min_iou: float = 0.1, min_mm3: float = 0.0, merge_mm: float = 0.0) -> CaseMatch:
    """Pair found and annotated lesions so that each is used once.

    IoU >= 0.1 counts as found, the usual choice for small 3D lesions, where even good
    outlines overlap little (nnDetection evaluates at 0.1 as well).

    ``min_mm3`` applies to both sides. Annotations often contain stray fragments of a few voxels;
    counting them as missed lesions would make every model look bad. A found lesion that only
    touches such a fragment is neither a hit nor a false alarm.
    """
    voxel = float(np.prod(spacing))
    p_lab, p_n = _components(pred == label, spacing, merge_mm)
    t_lab, t_n = _components(truth == label, spacing, merge_mm)
    p_size = np.bincount(p_lab.ravel(), minlength=p_n + 1)
    t_size = np.bincount(t_lab.ravel(), minlength=t_n + 1)
    p_ids = [i for i in range(1, p_n + 1) if p_size[i] * voxel >= min_mm3 and p_size[i] > 0]
    t_all = [i for i in range(1, t_n + 1) if t_size[i] > 0]
    t_ids = [i for i in t_all if t_size[i] * voxel >= min_mm3]
    t_small = [i for i in t_all if t_size[i] * voxel < min_mm3]
    scores = []
    for i in p_ids:
        scores.append(float(confidence[p_lab == i].mean()) if confidence is not None else 1.0)
    hit = [False] * len(p_ids)
    neutral = [False] * len(p_ids)
    if p_ids and t_all:
        both = (p_lab > 0) & (t_lab > 0)
        pairs = np.zeros((p_n + 1, t_n + 1), np.int64)
        np.add.at(pairs, (p_lab[both], t_lab[both]), 1)
        inter = pairs[np.ix_(p_ids, t_ids)]
        union = p_size[p_ids][:, None] + t_size[t_ids][None, :] - inter
        iou = inter / union
        usable = np.where(iou >= min_iou, iou, 0.0)
        for r, c in zip(*linear_sum_assignment(-usable)):
            if usable[r, c] > 0:
                hit[r] = True
        if t_small:
            touches_small = pairs[np.ix_(p_ids, t_small)].any(1)
            touches_real = inter.any(1) if t_ids else np.zeros(len(p_ids), bool)
            neutral = [bool(s and not r) for s, r in zip(touches_small, touches_real)]
    keep = [i for i in range(len(p_ids)) if not neutral[i]]
    return CaseMatch(len(t_ids), len(keep), sum(hit), [scores[i] for i in keep], [hit[i] for i in keep], len(t_small))


def summarize(results: list[CaseMatch], with_scores: bool) -> dict:
    annotated = sum(r.annotated for r in results)
    found = sum(r.found for r in results)
    hits = sum(r.hits for r in results)
    out = {
        "cases": len(results), "annotated": annotated, "found": found, "hits": hits,
        "missed": annotated - hits, "false_alarms": found - hits, "specks_ignored": sum(r.specks for r in results),
        "sensitivity": round(hits / annotated, 4) if annotated else None,
        "precision": round(hits / found, 4) if found else None,
        "false_alarms_per_scan": round((found - hits) / len(results), 3) if results else None,
    }
    if with_scores and results:
        out.update(froc(results))
    return out


FROC_POINTS = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def froc(results: list[CaseMatch]) -> dict:
    """Sweep the confidence threshold from strict to loose."""
    annotated = sum(r.annotated for r in results)
    items = sorted(((s, h) for r in results for s, h in zip(r.scores, r.hit)), key=lambda t: -t[0])
    if not annotated:
        return {"froc": [], "froc_score": None, "average_precision": None}
    fp_rate, sens, precision = [0.0], [0.0], [1.0]
    tp = fp = 0
    for i, (score, is_hit) in enumerate(items):
        tp += is_hit
        fp += not is_hit
        if i + 1 < len(items) and items[i + 1][0] == score:
            continue            # equal scores cannot be separated by a threshold
        fp_rate.append(fp / len(results))
        sens.append(tp / annotated)
        precision.append(tp / (tp + fp))
    points = []
    for limit in FROC_POINTS:
        reachable = [s for f, s in zip(fp_rate, sens) if f <= limit]
        points.append({"false_alarms_per_scan": limit, "sensitivity": round(max(reachable), 4)})
    best = np.maximum.accumulate(np.array(precision)[::-1])[::-1]
    ap = float(np.sum(np.diff(np.array(sens)) * best[1:]))
    return {"froc": points, "froc_score": round(float(np.mean([p["sensitivity"] for p in points])), 4),
            "average_precision": round(ap, 4)}
