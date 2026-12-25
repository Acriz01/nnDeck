"""Bringing images in: formats, names, geometry, privacy."""
import nibabel as nib
import numpy as np
import pytest

from nndeck import config, datasets, hardware, imaging, results, work
from nndeck.imaging import ImageProblem

NAME = "王^小明"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USERDATA", tmp_path / "ud")
    config.save({"workspace": str(tmp_path / "ws")})
    return tmp_path


def save(path, data, affine=np.diag([0.8, 0.8, 2.0, 1.0])):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def pairs(root, n=5, names=None, values=(0, 1)):
    rng = np.random.default_rng(0)
    for i in range(n):
        name = names[i] if names else f"p{i}"
        save(root / "影像" / f"{name}_0000.nii.gz", rng.integers(-1000, 1000, (12, 11, 10)).astype(np.int16))
        lab = np.zeros((12, 11, 10), np.uint8)
        for k, v in enumerate(values):
            lab[k * 3:k * 3 + 3, 2:6, 2:6] = v
        save(root / "標註" / f"{name}.nii.gz", lab)
    return root / "影像", root / "標註"


def quiet(*_a, **_k):
    pass


def test_import_numbers_cases_and_keeps_names_private(home):
    img, lab = pairs(home / "醫院", names=["王小明", "李大華", "張三", "李四", "陳五"])
    key = datasets.import_pairs(img, lab, "肺結節", ["CT"], {1: "結節"}, quiet)
    d = datasets.describe(key)
    assert (d["cases"], d["name"], d["labels"]) == (5, "肺結節", {"background": 0, "結節": 1})
    ws = config.workspace()
    inside = [str(p.relative_to(ws.raw)) for p in ws.raw.rglob("*")]
    assert all(x.isascii() for x in inside)
    assert "王小明" in next(ws.private.glob("*.csv")).read_text(encoding="utf-8-sig")
    assert (ws.raw / key.split("~")[1] / "dataset.json").read_bytes().isascii()


def test_label_values_become_consecutive(home):
    img, lab = pairs(home / "a", values=(0, 2, 5))
    key = datasets.import_pairs(img, lab, "x", ["MRI"], {2: "liver", 5: "tumour"}, quiet)
    assert datasets.describe(key)["labels"] == {"background": 0, "liver": 1, "tumour": 2}
    v = imaging.read_labels(datasets.label_path(key, "case_0001")).data
    assert set(np.unique(v)) == {0, 1, 2}


def test_geometry_mismatch_is_refused_and_leaves_nothing(home):
    img, lab = pairs(home / "a")
    save(lab / "p2.nii.gz", np.ones((12, 11, 9), np.uint8))
    with pytest.raises(ImageProblem) as e:
        datasets.import_pairs(img, lab, "x", ["CT"], {}, quiet)
    assert e.value.key == "err.geometry" and e.value.values["case"] == "p2"
    ws = config.workspace()
    assert not list(ws.raw.iterdir()) and not list(ws.tmp.iterdir())


def test_other_formats_keep_their_geometry(home):
    import SimpleITK as sitk
    im = sitk.GetImageFromArray(np.arange(60, dtype=np.int16).reshape(3, 4, 5))
    im.SetSpacing((0.7, 0.8, 2.5))
    im.SetOrigin((-10, 20, 30))
    for end in (".mha", ".nrrd"):
        src = home / f"病人{end}"
        tmp = home / f"x{end}"
        sitk.WriteImage(im, str(tmp))
        tmp.rename(src)
        out = home / "ws" / f"o{end[1:]}.nii.gz"
        imaging.to_nifti(src, out, config.workspace().tmp)
        back = sitk.ReadImage(str(out))
        assert back.GetSpacing() == pytest.approx(im.GetSpacing())
        assert back.GetOrigin() == pytest.approx(im.GetOrigin())
        assert (sitk.GetArrayFromImage(back) == sitk.GetArrayFromImage(im)).all()


def dicom_series(folder, n=12):
    import pydicom
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    folder.mkdir(parents=True)
    series, study, frame = generate_uid(), generate_uid(), generate_uid()
    order = np.random.default_rng(1).permutation(n)
    for k in order:                                  # files on disk are not in slice order
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.SpecificCharacterSet = "ISO_IR 192"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = NAME, "A123456789", "19700101"
        ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.FrameOfReferenceUID = series, study, frame
        ds.Modality, ds.SeriesDescription, ds.InstanceNumber = "CT", "Chest 2.5mm", int(k) + 1
        ds.Rows, ds.Columns, ds.PixelSpacing, ds.SliceThickness = 16, 18, [0.7, 0.6], 2.5
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [-5, -6, 100 + 2.5 * int(k)], [1, 0, 0, 0, 1, 0]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = np.full((16, 18), int(k) * 10, np.int16).tobytes()
        ds.save_as(folder / f"IM{int(k):04d}{int(order[0])}", enforce_file_format=True)


def test_dicom_is_sorted_converted_and_nameless(home):
    src = home / "王小明_CT"
    dicom_series(src / "sub")
    scan = work.scan_images(src)
    (s,) = scan["dicom"]
    assert (s["slices"], s["modality"], s["description"]) == (12, "CT", "Chest 2.5mm")
    (series,) = imaging.find_dicom_series(src)
    out = home / "ws" / "c.nii.gz"
    imaging.dicom_to_nifti(series, out, config.workspace().tmp)
    v = imaging.read_volume(out)
    assert v.data.shape == (18, 16, 12)
    assert v.spacing == pytest.approx((0.6, 0.7, 2.5), abs=1e-4)
    assert list(v.data[0, 0, :]) == [k * 10 - 1024 for k in range(12)]
    import gzip
    raw = gzip.decompress(out.read_bytes())
    for secret in (NAME.encode(), b"A123456789", b"19700101", b"Chest"):
        assert secret not in raw


def test_names_cannot_leave_their_folder(home):
    img, lab = pairs(home / "a")
    key = datasets.import_pairs(img, lab, "x", ["CT"], {}, quiet)
    for bad in ("../x", "..\\x", "C:x", ""):
        with pytest.raises(ImageProblem):
            datasets.image_path(key, bad)
    with pytest.raises(ImageProblem):
        results.folder("own~..~a__b__c")
    with pytest.raises(ImageProblem):
        work.analysis_folder("../x")


def test_linked_folders_are_never_written(home):
    img, lab = pairs(home / "a")
    key = datasets.import_pairs(img, lab, "x", ["CT"], {}, quiet)
    other = home / "thesis" / "nnUNet_raw"
    other.parent.mkdir()
    (config.workspace().raw).rename(other)
    config.save({"linked_folders": [{"id": "link1", "name": "t", "path": str(other.parent)}]})
    linked = "link1~" + key.split("~")[1]
    before = sorted((str(p), p.stat().st_mtime_ns) for p in other.rglob("*"))
    assert datasets.describe(linked)["read_only"]
    datasets.cases(linked)
    for forbidden in (lambda: datasets.delete(linked), lambda: datasets.own_dataset_id(linked)):
        with pytest.raises(ImageProblem):
            forbidden()
    assert before == sorted((str(p), p.stat().st_mtime_ns) for p in other.rglob("*"))


@pytest.mark.parametrize("vram, ram, planner, target, size", [
    (6.0, 16, "ExperimentPlanner", 4, "standard"), (8.0, 16, "ExperimentPlanner", 6, "standard"),
    (11.0, 32, "nnUNetPlannerResEncM", 8, "M"), (15.9, 56, "nnUNetPlannerResEncM", 13, "M"),
    (24.0, 64, "nnUNetPlannerResEncL", 24, "L"), (47.5, 128, "nnUNetPlannerResEncXL", 40, "XL")])
def test_settings_fit_the_card(vram, ram, planner, target, size):
    m = hardware.Machine("Windows 11", "x", 8, 16, ram, 500, [hardware.Gpu(0, "g", vram, vram, "", 8.9)])
    p = hardware.recommend(m)
    assert (p.planner, p.vram_target_gb, p.size, p.can_train, p.device) == (planner, target, size, True, "cuda")
    assert 1 <= p.preprocess_workers <= 8 and 2 <= p.augment_workers <= 12


def test_no_card_means_no_training():
    p = hardware.recommend(hardware.Machine("Windows 11", "x", 8, 16, 32, 500, [], "AMD Radeon"))
    assert not p.can_train and p.device == "cpu" and "hw.note.other_gpu" in p.notes
