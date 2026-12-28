"""Final evaluation on the 15 official LOL-v1 test images. Run once, after training.

    python evaluate.py --checkpoint <run_dir>/best.pt
"""
import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from data.lol_v1_dataset import LOLv1Dataset
from training_utils import Evaluator, build_model, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if ck["smoke_test"]:
        raise SystemExit("This is a smoke-test checkpoint. Keep the test set untouched.")
    out = Path(args.checkpoint).parent / "test_eval15"
    if out.exists():
        raise SystemExit(f"{out} already exists: the test set was already evaluated.")

    cfg = ck["config"]
    model = build_model(cfg, device)
    model.load_state_dict(ck["model"])
    loader = DataLoader(LOLv1Dataset(cfg["data"]["root"], split="eval"), batch_size=1)
    mean, rows = Evaluator(device).run(model, loader, image_dir=out / "comparisons")
    write_csv(out / "per_image.csv", rows)
    summary = {"checkpoint_epoch": ck["epoch"], "images": len(rows), **mean}
    (out / "summary.yml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(summary)


if __name__ == "__main__":
    main()
