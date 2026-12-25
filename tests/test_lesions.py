import numpy as np
import pytest

from nndeck import lesions

EYE = np.eye(4)


def ball(shape, center, r, spacing=(1, 1, 1)):
    g = np.indices(shape).astype(float)
    return sum(((g[i] - center[i]) * spacing[i]) ** 2 for i in range(3)) <= r ** 2


def test_size_and_position_with_uneven_voxels():
    spacing = (0.7, 0.7, 2.5)
    aff = np.diag([0.7, 0.7, 2.5, 1.0])
    aff[:3, 3] = [-10, 5, 100]
    seg = ball((60, 60, 30), (30, 25, 12), 10, spacing).astype(np.uint8)
    (x,) = lesions.find(seg, spacing, aff)
    assert x.sphere_mm == pytest.approx(20, rel=0.05)
    assert x.longest_mm == pytest.approx(20, rel=0.08)
    assert x.center_mm == pytest.approx((30 * 0.7 - 10, 25 * 0.7 + 5, 12 * 2.5 + 100), abs=0.3)
    assert seg[x.center_vox] == 1
    assert x.volume_mm3 == pytest.approx(seg.sum() * 0.7 * 0.7 * 2.5, abs=0.1)


def test_axial_diameter_when_file_is_sagittal():
    # Array axis 0 runs head to foot. A tall thin rod is long, but its axial diameter is small.
    aff = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])
    seg = np.zeros((40, 20, 20), np.uint8)
    seg[5:35, 8:11, 8:11] = 1
    (x,) = lesions.find(seg, (1, 1, 1), aff)
    assert x.longest_mm == pytest.approx(np.hypot(3, 3), abs=0.1)
    assert x.slices == (5, 34)


def test_ring_point_lies_inside_the_lesion():
    seg = (ball((40, 40, 9), (20, 20, 4), 14) & ~ball((40, 40, 9), (20, 20, 4), 9)).astype(np.uint8)
    (x,) = lesions.find(seg, (1, 1, 1), EYE)
    assert seg[x.center_vox] == 1


def test_corner_contact_and_merging():
    seg = np.zeros((20, 20, 20), np.uint8)
    seg[2:5, 2:5, 2:5] = 1
    seg[5:8, 5:8, 5:8] = 1                     # touches the first one at a corner only
    seg[11:14, 5:8, 5:8] = 1                   # 3 voxels away
    assert len(lesions.find(seg, (1, 1, 1), EYE)) == 2
    assert len(lesions.find(seg, (1, 1, 1), EYE, merge_mm=5)) == 1
    assert len(lesions.find(seg, (1, 1, 1), EYE, min_mm3=30)) == 1


def test_confidence_is_the_mean_inside():
    seg = np.zeros((10, 10, 10), np.uint8)
    seg[2:6, 2:4, 2:4] = 1
    conf = np.zeros(seg.shape)
    conf[2:4], conf[4:6] = 1.0, 0.6
    (x,) = lesions.find(seg, (1, 1, 1), EYE, conf)
    assert x.confidence == pytest.approx(0.8)


def test_matching_counts_each_lesion_once():
    truth = np.zeros((60, 30, 30), np.uint8)
    pred = np.zeros_like(truth)
    truth[ball(truth.shape, (10, 15, 15), 5)] = 1
    truth[ball(truth.shape, (30, 15, 15), 5)] = 1
    pred[ball(truth.shape, (11, 15, 15), 5)] = 1       # hit
    pred[ball(truth.shape, (50, 15, 15), 4)] = 1       # false alarm
    m = lesions.match(pred, truth, (1, 1, 1))
    assert (m.annotated, m.found, m.hits) == (2, 2, 1)


def test_stray_annotation_voxels_are_not_missed_lesions():
    truth = np.zeros((40, 30, 30), np.uint8)
    truth[ball(truth.shape, (10, 15, 15), 5)] = 1
    truth[30, 15, 15] = 1                               # one stray voxel
    pred = np.zeros_like(truth)
    pred[ball(truth.shape, (10, 15, 15), 5)] = 1
    pred[29:33, 14:18, 14:18] = 1                       # covers the stray voxel: neither good nor bad
    m = lesions.match(pred, truth, (1, 1, 1), min_mm3=10)
    assert (m.annotated, m.found, m.hits, m.specks) == (1, 1, 1, 1)


def test_froc_and_average_precision_by_hand():
    # Two scans, three annotated lesions. Sorted by score: hit, false alarm, hit, false alarm.
    a = lesions.CaseMatch(2, 2, 1, [0.9, 0.8], [True, False])
    b = lesions.CaseMatch(1, 2, 1, [0.7, 0.6], [True, False])
    r = lesions.froc([a, b])
    by = {p["false_alarms_per_scan"]: p["sensitivity"] for p in r["froc"]}
    assert by[0.125] == pytest.approx(1 / 3, abs=1e-4)
    assert by[0.5] == by[8] == pytest.approx(2 / 3, abs=1e-4)
    assert r["average_precision"] == pytest.approx(1 / 3 * 1 + 1 / 3 * 2 / 3, abs=1e-4)


def test_empty_cases():
    z = np.zeros((10, 10, 10), np.uint8)
    m = lesions.match(z, z, (1, 1, 1))
    s = lesions.summarize([m], True)
    assert s["sensitivity"] is None and s["false_alarms_per_scan"] == 0
    assert lesions.find(z, (1, 1, 1), EYE) == []
