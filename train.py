"""Train the ExpoMamba LOL-v1 baseline.

    python train.py --config config/config_lolv1_baseline.yml --smoke-test
    python train.py --config config/config_lolv1_baseline.yml
    python train.py --config config/config_lolv1_baseline.yml --resume
"""
import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data.dynamic_lol_v1_dataset import build_dynamic_lol_v1_dataloader
from data.lol_v1_dataset import LOLv1Dataset
from loss import LossFunctions, OverexposedRegularization
from scheduler import LinearWarmupCosineAnnealingLR
from training_utils import (Evaluator, append_csv, build_model, drop_uncheckpointed_rows,
                            git_commit, load_config,
                            load_split, resume_mismatches, save_checkpoint,
                            seed_everything, write_csv)
from vgg_loss import VGGLoss


class TotalLoss:
    def __init__(self, weights, device):
        fns = LossFunctions()
        self.w = weights
        self.l1 = fns.l1_loss
        self.ssim = fns.ssim_loss.to(device)
        self.lpips = fns.lpips_loss.to(device)
        self.vgg = VGGLoss(model="vgg16", layer=8, shift=0, reduction="mean").to(device)
        self.over = OverexposedRegularization(weights["overexposed_lambda"])
        # Fixed networks: eval mode and frozen weights. Gradients still flow to `pred`.
        for net in (self.ssim, self.lpips, self.vgg):
            net.eval()
            net.requires_grad_(False)
        self.vgg.model.eval()     # VGGLoss.train() does not recurse into its layers

    def __call__(self, pred, high):
        parts = {
            "l1": self.l1(pred, high),
            "vgg": self.vgg(pred, high),
            "ssim": self.ssim(pred, high, as_loss=True),
            "lpips": self.lpips(pred, high, as_loss=True),
        }
        base = sum(self.w[k] * v for k, v in parts.items())
        total = self.over(base, pred, high)
        parts["overexposed"] = total - base
        parts["total"] = total
        return total, parts


def train_one_epoch(model, loader, criterion, optimizer, epoch, seed, device, log_path):
    model.train()
    loader.batch_sampler.set_epoch(epoch)   # new shuffle and patch sizes
    torch.manual_seed(seed + epoch)         # same crops if this epoch is re-run
    torch.cuda.manual_seed_all(seed + epoch)

    sums, count, seen = {}, 0, []
    for step, batch in enumerate(loader):
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)          # 1. clear old gradients
        pred = model(low)                              # 2. forward (no clamp in training)
        total, parts = criterion(pred, high)           # 3. loss
        values = {k: v.item() for k, v in parts.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"Non-finite loss, epoch {epoch} step {step}: {values}")
        total.backward()                               # 4. gradients
        # max_norm=inf only measures the gradient norm; it does not clip.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient, epoch {epoch} step {step}")
        optimizer.step()                               # 5. update weights

        n = low.shape[0]
        count += n
        seen.extend(batch["name"])
        for k, v in values.items():
            sums[k] = sums.get(k, 0.0) + v * n
        append_csv(log_path, {"epoch": epoch, "step": step, "patch": low.shape[-1],
                              "batch": n, "grad_norm": grad_norm, **values})
        if step % 10 == 0:
            print(f"  epoch {epoch} step {step}/{len(loader)} patch {low.shape[-1]} "
                  + " ".join(f"{k}={v:.4f}" for k, v in values.items()), flush=True)
    return {k: v / count for k, v in sums.items()}, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config_lolv1_baseline.yml")
    ap.add_argument("--smoke-test", action="store_true", help="one epoch plus self-checks")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke_test and args.resume:
        ap.error("--smoke-test cannot be combined with --resume")

    cfg = load_config(args.config)
    tc = cfg["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(tc["seed"])

    name = cfg["run_name"]
    if args.smoke_test:
        name += f"_smoke_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(cfg["output_dir"]) / name
    latest, best = run_dir / "latest.pt", run_dir / "best.pt"
    if latest.exists() and not args.resume:
        raise SystemExit(f"{latest} exists. Use --resume or change run_name.")
    if args.resume and not latest.exists():
        raise SystemExit(f"Nothing to resume: {latest} not found.")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_names, val_names = load_split(cfg["data"]["split_file"])
    print(f"Split: {len(train_names)} train, {len(val_names)} validation")
    expected = (cfg["data"]["expected_train"], cfg["data"]["expected_val"])
    if (len(train_names), len(val_names)) != expected:
        raise SystemExit(f"Expected {expected} (train, validation) images.")
    train_loader = build_dynamic_lol_v1_dataloader(
        root=cfg["data"]["root"], filenames=train_names,
        patch_batch_map=cfg["data"]["patch_batch_map"], seed=tc["seed"],
        num_workers=cfg["data"]["num_workers"])
    full = LOLv1Dataset(root=cfg["data"]["root"], split="train", patch_size=None)
    wanted = set(val_names)
    val_idx = [i for i, pair in enumerate(full.pairs) if pair[2] in wanted]
    if len(val_idx) != len(wanted):
        raise SystemExit("Some validation files are missing from our485.")
    val_loader = DataLoader(Subset(full, val_idx), batch_size=1, shuffle=False)

    model = build_model(cfg, device)
    criterion = TotalLoss(cfg["loss"], device)
    evaluator = Evaluator(device)
    optimizer = torch.optim.RMSprop(model.parameters(), **tc["optimizer"])
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, max_epochs=tc["epochs"], **tc["scheduler"])

    start, best_psnr = 0, float("-inf")
    if args.resume:
        ck = torch.load(latest, map_location=device, weights_only=False)
        bad = resume_mismatches(ck["config"], cfg)
        if bad:
            raise SystemExit(f"Config differs from the checkpoint in: {bad}")
        if ck["split"] != {"train": train_names, "val": val_names}:
            raise SystemExit("Split differs from the checkpoint.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start, best_psnr = ck["epoch"] + 1, ck["best_psnr"]
        print(f"Resuming at epoch {start}, best val PSNR {best_psnr:.4f}")

    # After all resume checks, so a rejected resume leaves the logs untouched.
    drop_uncheckpointed_rows(run_dir / "batches.csv", start)

    (run_dir / "config.yml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = (f"commit: {git_commit()}\ntorch: {torch.__version__}\ncuda: {torch.version.cuda}\n"
           f"gpu: {torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}\n")
    (run_dir / "environment.txt").write_text(env)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\nRun dir: {run_dir}")

    if args.smoke_test:
        before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}

    end = 1 if args.smoke_test else tc["epochs"]
    for epoch in range(start, end):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        losses, seen = train_one_epoch(model, train_loader, criterion, optimizer, epoch,
                                       tc["seed"], device, run_dir / "batches.csv")
        train_s = time.time() - t0
        scheduler.step()                    # once per epoch
        peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

        val = None
        if (epoch + 1) % tc["val_every"] == 0 or epoch == end - 1:
            val, rows = evaluator.run(model, val_loader)
            write_csv(run_dir / "val_latest_per_image.csv", rows)
        is_best = val is not None and val["psnr"] > best_psnr
        if is_best:
            best_psnr = val["psnr"]

        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "best_psnr": best_psnr,
            "val": val, "config": cfg, "seed": tc["seed"], "smoke_test": args.smoke_test,
            "split": {"train": train_names, "val": val_names}, "commit": git_commit(),
        }
        if is_best:                       # best first: latest must never record a
            save_checkpoint(state, best)  # best score that best.pt does not hold
        save_checkpoint(state, latest)

        nan = float("nan")
        append_csv(run_dir / "history.csv", {
            "epoch": epoch, "lr": lr, **{f"train_{k}": v for k, v in losses.items()},
            **{f"val_{k}": (val[k] if val else nan) for k in ("psnr", "ssim", "lpips")},
            "train_seconds": train_s, "epoch_seconds": time.time() - t0, "peak_gpu_gb": peak})
        print(f"epoch {epoch}: loss={losses['total']:.4f} val={val} lr={lr:.2e} "
              f"time={time.time() - t0:.0f}s peak_gpu={peak:.2f}GB", flush=True)

    if args.smoke_test:
        smoke_checks(model, before, seen, train_names, latest, best, device)


def smoke_checks(model, before, seen, train_names, latest, best, device):
    unchanged = [n for n, p in model.named_parameters()
                 if torch.equal(p.detach().cpu(), before[n])]
    changed = len(before) - len(unchanged)
    reloaded = torch.load(latest, map_location="cpu", weights_only=False)["model"]
    checks = {
        "every training image used exactly once": sorted(seen) == sorted(train_names),
        "optimizer changed parameters": changed > 0,
        "latest and best checkpoints exist": latest.exists() and best.exists(),
        "reloaded weights match": all(torch.equal(v.cpu(), reloaded[k])
                                      for k, v in model.state_dict().items()),
    }
    print(f"\nParameter tensors changed: {changed}/{len(before)}")
    print("Unchanged (check each is expected):", *unchanged, sep="\n  ")
    for label, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    if not all(checks.values()):
        raise SystemExit("SMOKE TEST FAILED")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
