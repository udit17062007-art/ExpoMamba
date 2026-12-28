"""Shared helpers for train.py and evaluate.py."""
import csv
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from IQA_pytorch import LPIPSvgg

from metrics import PSNR, SSIM
from models.expomamba_2d import ExpoMamba


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(path):
    """Return (train_names, val_names) from the fixed split JSON."""
    with open(path) as f:
        data = json.load(f)

    def pick(*keys):
        found = [k for k in keys if k in data]
        if len(found) != 1:
            raise KeyError(f"Expected exactly one of {keys} in {path}. Keys present: {list(data)}")
        entries = data[found[0]]
        if not all(isinstance(x, str) for x in entries):
            raise TypeError(f"'{found[0]}' must be a list of filename strings.")
        return [Path(x).name for x in entries]

    train = pick("training_files", "train_files", "train", "training")
    val = pick("validation_files", "val_files", "val", "validation")
    if len(set(train)) != len(train) or len(set(val)) != len(val):
        raise ValueError("Duplicate filenames in the split file.")
    if set(train) & set(val):
        raise ValueError("Train and validation sets overlap.")
    return train, val


def resume_mismatches(saved, current):
    """Config sections that differ. The patch map's ORDER matters to the batch sampler."""
    bad = [k for k in ("data", "model", "training", "loss") if saved[k] != current[k]]
    order = [list(c["data"]["patch_batch_map"].items()) for c in (saved, current)]
    if order[0] != order[1] and "data" not in bad:
        bad.append("data (patch_batch_map order)")
    return bad


def build_model(cfg, device):
    return ExpoMamba(**cfg["model"]).to(device)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class Evaluator:
    """PSNR and SSIM from the repo's metrics.py, LPIPS (VGG) from IQA_pytorch."""

    def __init__(self, device):
        self.device = device
        self.psnr = PSNR().to(device)
        self.ssim = SSIM(channels=3).to(device)
        self.lpips = LPIPSvgg(channels=3).to(device).eval()

    @torch.no_grad()
    def run(self, model, loader, image_dir=None):
        was_training = model.training
        model.eval()
        rows = []
        for batch in loader:
            low = batch["low"].to(self.device)
            high = batch["high"].to(self.device)
            raw = model(low)                 # full resolution, no cropping
            pred = raw.clamp(0, 1)           # clamped copy for metrics only
            rows.append({
                "name": batch["name"][0],
                # metrics.PSNR returns 0 for identical images; the true value is infinite.
                "psnr": float("inf") if torch.equal(pred, high) else float(self.psnr(pred, high)),
                "ssim": float(self.ssim(pred, high, as_loss=False).mean()),
                "lpips": float(self.lpips(pred, high, as_loss=False).mean()),
                "out_of_range": float(((raw < 0) | (raw > 1)).float().mean()),
            })
            if image_dir is not None:
                from torchvision.utils import save_image
                Path(image_dir).mkdir(parents=True, exist_ok=True)
                # left to right: low-light input, enhanced, ground truth
                save_image(torch.cat([low, pred, high], dim=3),
                           str(Path(image_dir) / batch["name"][0]))
        model.train(was_training)
        keys = ("psnr", "ssim", "lpips", "out_of_range")
        mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        return mean, rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, row):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def drop_uncheckpointed_rows(path, first_epoch):
    """Remove rows from epochs >= first_epoch: they are about to be trained again."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader
                if None not in r.values() and int(r["epoch"]) < first_epoch]  # None: cut-off line
    if not rows:
        path.unlink()
        return
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_checkpoint(state, path):
    """Write to a temporary file first so a disconnect cannot corrupt the old one."""
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
