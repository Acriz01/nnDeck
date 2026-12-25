"""Apply a trained model to new images, one case after the other.

One case at a time is a little slower than nnU-Net's batch mode, but needs far less memory,
shows real progress, and one broken image does not take the others down.
"""
import time
import traceback
from os import makedirs
from os.path import join

from common import confidence_file, emit, fail, guarded, read_job, stop_requested


def main():
    job = read_job()
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    device = torch.device(job["device"])
    if device.type == "cuda":
        torch.set_num_threads(max(1, job["workers"]))
    emit("stage", key="job.stage.load_model")
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=job["accurate"],
                        perform_everything_on_device=device.type == "cuda", device=device, allow_tqdm=False)
    folds = tuple(int(f) if str(f).isdigit() else f for f in job["folds"])
    p.initialize_from_trained_model_folder(job["model_folder"], folds, "checkpoint_final.safetensors")
    rw = p.plans_manager.image_reader_writer_class()
    end = p.dataset_json["file_ending"]
    makedirs(join(job["output"], "confidence"), exist_ok=True)
    failed = 0
    for i, case in enumerate(job["cases"]):
        if stop_requested():
            emit("stopped")
            return
        t = time.time()
        emit("case", case=case["case"], index=i, total=len(job["cases"]), state="start")
        try:
            image, props = rw.read_images(case["files"])
            for attempt_on_gpu in (True, False):
                try:
                    p.perform_everything_on_device = attempt_on_gpu and device.type == "cuda"
                    seg, prob = p.predict_single_npy_array(image, props, None, None, True)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if not attempt_on_gpu:
                        raise
                    print("[nnDeck] large image: collecting the result in main memory instead of on the card")
            rw.write_seg(seg, join(job["output"], case["case"] + end), props)
            confidence_file(prob, seg, props, rw, join(job["output"], "confidence", case["case"] + end))
            emit("case", case=case["case"], index=i, total=len(job["cases"]), state="done",
                 seconds=round(time.time() - t, 1))
        except Exception as e:                       # noqa: BLE001 - go on with the next case
            traceback.print_exc()
            failed += 1
            memory = isinstance(e, (torch.OutOfMemoryError, MemoryError))
            emit("case", case=case["case"], index=i, total=len(job["cases"]), state="failed",
                 key="err.gpu_memory" if memory else "err.case_failed", detail=str(e)[:300])
    if failed == len(job["cases"]):
        fail("err.all_cases_failed")
    emit("done", failed=failed)


if __name__ == "__main__":
    guarded(main)
