"""Train one fold with nnU-Net and report progress.

nnU-Net itself is not changed. Three things are attached from outside:
* every epoch is reported to nnDeck,
* a stop button that works on Windows: nnU-Net can stop cleanly after an epoch, but only
  through a signal Windows does not have, so its check also looks for nnDeck's stop file,
* a checkpoint every 10 epochs instead of 50, so a power cut costs minutes, not hours.
"""
import os
import time
from os.path import exists, join

from common import confidence_file, emit, fail, guarded, read_job, stop_requested


def attach(job):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as T
    epoch_end, check, train_start = T.on_epoch_end, T._exit_signal_received, T.on_train_start

    def on_train_start(self):
        self.save_every = 10
        if os.environ.get("NNDECK_TEST_ITERATIONS"):  # automated tests on machines without a GPU
            self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = int(os.environ["NNDECK_TEST_ITERATIONS"]), 2
        out = train_start(self)
        net = self.network
        for name in ("module", "_orig_mod"):
            net = getattr(net, name, net)
        inner = getattr(net, "nndeck_model", net)
        # Which network really trains. A custom network that silently was not used is the
        # kind of mistake that ruins months of work, so it is shown, not assumed.
        emit("network", name=type(inner).__name__, custom=hasattr(net, "nndeck_model"),
             parameters=sum(p.numel() for p in net.parameters()), epochs=self.num_epochs,
             batch_size=int(self.batch_size), epoch=self.current_epoch, folder=self.output_folder)
        return out

    def on_epoch_end(self):
        epoch, log = self.current_epoch, self.logger
        try:
            epoch_end(self)
        finally:
            def last(key):
                try:
                    v = log.get_value(key, step=-1)
                    return [round(float(x), 4) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 4)
                except Exception:                    # noqa: BLE001
                    return None
            emit("epoch", epoch=epoch + 1, epochs=self.num_epochs, train_loss=last("train_losses"),
                 val_loss=last("val_losses"), dice=last("dice_per_class_or_region"), dice_smooth=last("ema_fg_dice"),
                 seconds=round((last("epoch_end_timestamps") or 0) - (last("epoch_start_timestamps") or 0), 1),
                 time=time.time())

    T.on_train_start = on_train_start
    T.on_epoch_end = on_epoch_end
    T._exit_signal_received = lambda self: check(self) or stop_requested()


def write_confidence(job, folder):
    """Turn the probability files of the final check into small confidence maps."""
    import numpy as np
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    val = join(folder, "validation")
    base = os.path.dirname(folder)
    plans = PlansManager(join(base, "plans.json"))
    end = load_json(join(base, "dataset.json"))["file_ending"]
    rw = plans.image_reader_writer_class()
    target = join(val, "confidence")
    os.makedirs(target, exist_ok=True)
    from nnunetv2.utilities.serialization import load_properties
    for name in sorted(os.listdir(val)):
        if not name.endswith(".npz"):
            continue
        case = name[:-4]
        seg = rw.read_seg(join(val, case + end))[0][0]
        with np.load(join(val, name)) as z:
            confidence_file(z["probabilities"], seg.astype(np.int32), load_properties(join(val, case)), rw,
                            join(target, case + end))
        if not job.get("keep_probabilities"):
            os.remove(join(val, name))


def main():
    job = read_job()
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args, run_training
    attach(job)
    device = torch.device(job["device"])
    # nnunetv2's own command does the same: with a GPU, more threads here only slow the loaders down.
    torch.set_num_threads(1 if device.type == "cuda" else os.cpu_count() or 1)
    # Same folder name nnU-Net derives itself; needed to see whether there is something to continue.
    probe = get_trainer_from_args(str(job["dataset_id"]), job["configuration"], job["fold"], job["trainer"],
                                  job["plans_name"], device=device)
    folder = probe.output_folder
    try:
        os.remove(probe.log_file)                    # the probe opened an empty log
    except OSError:
        pass
    del probe
    done = any(exists(join(folder, f"checkpoint_final.{e}")) for e in ("safetensors", "pth"))
    resume = any(exists(join(folder, f"checkpoint_{n}.{e}")) for n in ("latest", "best") for e in ("safetensors", "pth"))
    checked = exists(join(folder, "validation", "summary.json"))
    if not (done and checked):
        emit("stage", key="job.stage.validate" if done else "job.stage.train", fold=job["fold"])
        run_training(str(job["dataset_id"]), job["configuration"], job["fold"], job["trainer"], job["plans_name"],
                     export_validation_probabilities=True, continue_training=resume and not done,
                     only_run_validation=done, device=device)
    if not exists(join(folder, "validation", "summary.json")):
        fail("err.no_result", folder)
    emit("stage", key="job.stage.confidence", fold=job["fold"])
    write_confidence(job, folder)
    emit("done", folder=folder)


if __name__ == "__main__":                           # nnU-Net's workers import this file again
    guarded(main)
