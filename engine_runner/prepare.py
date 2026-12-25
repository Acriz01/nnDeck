"""Look at the dataset, plan the network for this computer, preprocess the images."""
from os.path import isdir, join

from common import emit, fail, guarded, read_job


def main():
    job = read_job()
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.experiment_planning.plan_and_preprocess_api import (extract_fingerprints, plan_experiments,
                                                                       preprocess)
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import convert_id_to_dataset_name

    d = job["dataset_id"]
    emit("stage", key="job.stage.check", progress=0.02)
    try:
        extract_fingerprints([d], num_processes=job["workers"], check_dataset_integrity=True, clean=False)
    except (RuntimeError, AssertionError, ValueError) as e:
        fail("err.dataset_check", str(e))

    emit("stage", key="job.stage.plan", progress=0.3)
    plans = plan_experiments([d], job["planner"], job["vram_target"], overwrite_plans_name=job["plans_name"])
    plans = plans or job["plans_name"]

    folder = join(str(nnUNet_preprocessed), convert_id_to_dataset_name(d))
    data = load_json(join(folder, plans + ".json"))
    available = data["configurations"]
    wanted = job["configuration"]
    if wanted == "auto":
        # The user's own images decide: 3D whenever there is a third dimension and the card can hold it.
        wanted = "3d_fullres" if "3d_fullres" in available and job["allow_3d"] else "2d"
    if wanted not in available:
        fail("err.configuration", wanted)
    cfg = available[wanted]
    emit("plan", configuration=wanted, plans=plans, patch_size=[int(v) for v in cfg["patch_size"]],
         batch_size=int(cfg["batch_size"]), spacing=[round(float(v), 3) for v in cfg["spacing"] if v is not None],
         cases=len(load_json(join(folder, "dataset_fingerprint.json"))["spacings"]))

    emit("stage", key="job.stage.preprocess", progress=0.4)
    if not isdir(join(folder, cfg["data_identifier"])) or job.get("redo"):
        preprocess([d], plans, configurations=[wanted], num_processes=[job["workers"]])
    emit("done")


if __name__ == "__main__":
    guarded(main)
