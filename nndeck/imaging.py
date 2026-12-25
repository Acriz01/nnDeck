"""Reading and converting medical images.

SimpleITK (and nnU-Net with it) cannot open files below a folder with a non-ASCII name on
Windows. Python itself can. So files from the user's folders are first copied with Python
to an ASCII-only temporary folder and only then opened.
"""
from __future__ import annotations

import gzip
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

NIFTI = (".nii.gz", ".nii")
CONVERTIBLE = (".mha", ".mhd", ".nrrd", ".gipl")
IMAGE_ENDINGS = NIFTI + CONVERTIBLE


class ImageProblem(Exception):
    """A problem the user can act on. ``key`` is a translation key, ``args`` its values."""

    def __init__(self, key: str, **values):
        super().__init__(f"{key} {values}" if values else key)
        self.key, self.values = key, values


def ending(name: str) -> str:
    low = name.lower()
    return next((e for e in IMAGE_ENDINGS if low.endswith(e)), "")


def stem(name: str) -> str:
    e = ending(name)
    return name[: len(name) - len(e)] if e else Path(name).stem


@contextmanager
def ascii_tmp(tmp_root: Path):
    path = Path(tempfile.mkdtemp(prefix="nd_", dir=tmp_root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def to_nifti(source: Path, target: Path, tmp_root: Path) -> None:
    """Copy or convert one image file to ``target`` (.nii.gz)."""
    kind = ending(source.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if kind == ".nii.gz":
        shutil.copyfile(source, target)
        return
    if kind == ".nii":
        with open(source, "rb") as fin, gzip.open(target, "wb", compresslevel=3) as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
        return
    if kind not in CONVERTIBLE:
        raise ImageProblem("err.unsupported_file", file=source.name)
    import SimpleITK as sitk
    with ascii_tmp(tmp_root) as tmp:
        local = tmp / f"image{kind}"
        shutil.copyfile(source, local)
        if kind == ".mhd":
            # The pixel data sit in a second file that the header names.
            for line in local.read_text(errors="replace").splitlines():
                if line.startswith("ElementDataFile"):
                    raw = line.split("=", 1)[1].strip()
                    if raw.upper() != "LOCAL":
                        shutil.copyfile(source.parent / raw, tmp / raw)
        out = tmp / "out.nii.gz"
        sitk.WriteImage(sitk.ReadImage(str(local)), str(out))
        shutil.move(out, target)


@dataclass
class DicomSeries:
    uid: str
    files: list[Path]
    modality: str
    description: str
    slices: int


def find_dicom_series(folder: Path, limit_files: int = 200_000) -> list[DicomSeries]:
    """Group every DICOM file below ``folder`` by series. Patient fields are never read."""
    import pydicom
    from pydicom.errors import InvalidDicomError
    tags = ["SeriesInstanceUID", "Modality", "SeriesDescription", "Rows", "InstanceNumber"]
    groups: dict[str, dict] = {}
    for i, path in enumerate(p for p in sorted(folder.rglob("*")) if p.is_file()):
        if i >= limit_files:
            break
        if ending(path.name) or path.suffix.lower() in (".txt", ".json", ".xml", ".jpg", ".png", ".zip", ".exe"):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        except (InvalidDicomError, OSError, ValueError, KeyError, AttributeError):
            continue
        uid = str(ds.get("SeriesInstanceUID", ""))
        if not uid or not ds.get("Rows"):
            continue            # DICOMDIR, reports, structure sets
        g = groups.setdefault(uid, {"files": [], "modality": str(ds.get("Modality", "")),
                                    "description": str(ds.get("SeriesDescription", ""))})
        g["files"].append(path)
    return [DicomSeries(uid, g["files"], g["modality"], g["description"], len(g["files"]))
            for uid, g in groups.items()]


def dicom_to_nifti(series: DicomSeries, target: Path, tmp_root: Path) -> None:
    import SimpleITK as sitk
    if series.modality in ("SEG", "RTSTRUCT", "SR", "PR"):
        raise ImageProblem("err.dicom_not_image", modality=series.modality)
    target.parent.mkdir(parents=True, exist_ok=True)
    with ascii_tmp(tmp_root) as tmp:
        for i, f in enumerate(series.files):
            shutil.copyfile(f, tmp / f"{i:06d}.dcm")
        reader = sitk.ImageSeriesReader()
        names = reader.GetGDCMSeriesFileNames(str(tmp))
        if not names:
            raise ImageProblem("err.dicom_unreadable")
        reader.SetFileNames(names)
        image = reader.Execute()
        if image.GetNumberOfComponentsPerPixel() > 1:
            raise ImageProblem("err.dicom_color")
        out = tmp / "out.nii.gz"
        # NIfTI written this way holds geometry and pixel values only: no patient name, ID or date.
        sitk.WriteImage(image, str(out))
        shutil.move(out, target)


@dataclass
class Volume:
    data: np.ndarray            # x, y, z
    spacing: tuple[float, float, float]
    affine: np.ndarray


def read_volume(path: Path) -> Volume:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.dtype == np.float64:
        data = data.astype(np.float32)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[..., None]
    if data.ndim != 3:
        raise ImageProblem("err.not_3d", file=Path(path).name)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return Volume(data, zooms if len(zooms) == 3 else (*zooms, 1.0)[:3], img.affine)


def read_labels(path: Path) -> Volume:
    v = read_volume(path)
    if v.data.dtype.kind == "f":
        rounded = np.rint(v.data)
        if not np.allclose(rounded, v.data, atol=1e-3):
            raise ImageProblem("err.label_not_integer", file=Path(path).name)
        v.data = rounded
    v.data = v.data.astype(np.int32 if v.data.max(initial=0) > 255 else np.uint8)
    return v


def read_header(path: Path):
    img = nib.load(str(path))
    return img.shape, img.affine


def same_geometry(a, b) -> bool:
    (shape_a, aff_a), (shape_b, aff_b) = a, b
    return tuple(shape_a[:3]) == tuple(shape_b[:3]) and np.allclose(aff_a, aff_b, atol=1e-2)
