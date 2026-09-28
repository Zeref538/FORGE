"""Attempt 7, run 1: the 3-seed baseline, and the GPU calibration run.

Two jobs in one push, because a GPU push can sit queued for an hour and it
is wasteful to pay that twice:

  1. CALIBRATION. Every previous run in this project silently trained on
     CPU: the kernel metadata set enable_gpu but never machine_shape, so
     Kaggle assigned a P100, which current PyTorch cannot run, and
     usable_device() fell back to CPU. This run forces a T4 and records
     real seconds per epoch, so the attempt-7 budget is measured instead of
     guessed.
  2. BASELINE. The same configuration as the shipped model, but run with 3
     seeds and with per-family accuracy logged after EVERY epoch. Attempt 6
     shipped a number that came from one lucky checkpoint; nothing here gets
     compared against a single run again.

Nothing about the data changes. Same families, same 70/15/15 resplit, same
seed-0 partitioning as phase2_backbones.py, so the numbers are directly
comparable to the shipped 0.927.

SELECTION RULE, fixed before the run: for each seed, keep the epoch with the
highest overall validation accuracy. This is the rule the shipped model used
and it is written here so no epoch can be picked after the fact. Idea 3 will
change this rule deliberately, and will say so.
"""
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

OUT = Path("/kaggle/working")
OLD_PREFIX = "/kaggle/working/normalized/"
IMG_SIZE = 224
LR = 1e-4
SEEDS = [0, 1, 2]
EPOCHS = 5


# ---------------------------------------------------------------- guards
def guard_gpu():
    """Fail in the first seconds, not 40 minutes into a wasted run.

    A P100 reports cuda.is_available() == True and loads a model fine; it
    dies at the first real convolution with 'no kernel image is available'.
    Checking the compute capability against the build's arch list catches it
    immediately.
    """
    if not torch.cuda.is_available():
        print("!! no CUDA at all. Refusing: this run exists to measure GPU speed.")
        sys.exit(1)
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name}  capability {cap}")
    print(f"torch {torch.__version__} builds for: {archs}")
    if cap not in archs:
        print(f"!! {cap} is not in this PyTorch build. That is the P100 trap.")
        print("!! Set machine_shape to NvidiaTeslaT4 in kernel-metadata.json.")
        sys.exit(1)
    torch.zeros(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    print("GPU usable, arch check passed.\n", flush=True)
    return torch.device("cuda")


def find_data_root():
    hits = list(Path("/kaggle/input").rglob("splits.csv"))
    if not hits:
        print("!! splits.csv not found. Tree under /kaggle/input:")
        for p in sorted(Path("/kaggle/input").rglob("*"))[:60]:
            print("   ", p)
        raise FileNotFoundError("splits.csv missing")
    return hits[0].parent


DEVICE = guard_gpu()
DATA_ROOT = find_data_root()
BATCH = 32


# ------------------------------------------------------------------ data
def remap_path(p):
    return str(DATA_ROOT / p[len(OLD_PREFIX):]) if p.startswith(OLD_PREFIX) else p


def load_and_resplit():
    """Identical to phase2_backbones.load_and_resplit.

    Note the seed: the SPLIT is always seed 0 so every seed of every idea
    sees exactly the same train/val/test images. Only model initialisation
    and batch order vary with the run seed. Mixing those up would mean
    comparing different test sets and calling it a model difference.
    """
    with open(DATA_ROOT / "splits.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = remap_path(r["path"])
    random.seed(0)
    by_family = defaultdict(list)
    for r in rows:
        key = r["family"] if r["label"] == "fake" else f"real/{r['source_dataset']}"
        by_family[key].append(r)
    for frows in by_family.values():
        random.shuffle(frows)
        n = len(frows)
        n_train, n_val = int(n * 0.70), int(n * 0.15)
        for i, r in enumerate(frows):
            r["split"] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return rows


class FORGEDataset(Dataset):
    def __init__(self, rows, train):
        self.rows = rows
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(), norm,
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), norm,
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), (1.0 if r["label"] == "fake" else 0.0)


def build():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    return m.to(DEVICE)


# ------------------------------------------------------------- train/eval
def run_epoch(model, loader, loss_fn, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True).float()
            logits = model(x).squeeze(1)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * x.size(0)
            correct += ((logits > 0) == (y > 0.5)).sum().item()
            n += x.size(0)
    return total / n, correct / n


@torch.no_grad()
def eval_by_family(model, rows):
    model.eval()
    loader = DataLoader(FORGEDataset(rows, False), batch_size=64, shuffle=False, num_workers=2)
    preds = []
    for x, _ in loader:
        preds.extend((model(x.to(DEVICE)).squeeze(1) > 0).cpu().int().tolist())
    per = defaultdict(lambda: [0, 0])
    for r, p in zip(rows, preds):
        true = 1 if r["label"] == "fake" else 0
        key = r["family"] if r["label"] == "fake" else "real"
        per[key][0] += int(p == true)
        per[key][1] += 1
    out = {k: c / n for k, (c, n) in per.items()}
    out["_overall"] = sum(c for c, _ in per.values()) / sum(n for _, n in per.values())
    return out


def save_atomic(path, payload):
    """Temp file then os.replace, so a kill mid-write cannot destroy the
    only copy of results that took GPU hours to produce."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


# ------------------------------------------------------------------- main
def main():
    rows = load_and_resplit()
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]

    n_real = sum(1 for r in tr if r["label"] == "real")
    n_fake = len(tr) - n_real
    pos_weight = torch.tensor([n_real / n_fake], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"train={len(tr)} (real={n_real} fake={n_fake})  val={len(va)}  test={len(te)}")
    print(f"seeds={SEEDS}  epochs={EPOCHS}  batch={BATCH}\n", flush=True)

    results = {
        "config": "attempt7 baseline: efficientnet_b0, 224px, all families",
        "selection_rule": "highest overall validation accuracy, fixed before the run",
        "seeds": SEEDS, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
        "gpu": torch.cuda.get_device_name(0),
        "train_n": len(tr), "val_n": len(va), "test_n": len(te),
        "runs": {},
    }

    for seed in SEEDS:
        torch.manual_seed(seed)
        random.seed(1000 + seed)
        model = build()
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        train_loader = DataLoader(FORGEDataset(tr, True), batch_size=BATCH,
                                  shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(FORGEDataset(va, False), batch_size=BATCH,
                                shuffle=False, num_workers=2, pin_memory=True)

        per_epoch, best = [], None
        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            _, tr_acc = run_epoch(model, train_loader, loss_fn, opt)
            _, va_acc = run_epoch(model, val_loader, loss_fn)
            secs = time.time() - t0

            # per-family on val AND test every epoch (rule 3 of the plan)
            va_fam = eval_by_family(model, va)
            te_fam = eval_by_family(model, te)
            rec = {"epoch": ep, "secs": round(secs, 1), "train_acc": round(tr_acc, 4),
                   "val_acc": round(va_acc, 4), "val_by_family": va_fam,
                   "test_by_family": te_fam}
            per_epoch.append(rec)

            sg3 = te_fam.get("real-vs-fake-faces-stylegan3/Fake faces")
            print(f"seed {seed} epoch {ep}/{EPOCHS} {secs:6.0f}s "
                  f"train={tr_acc:.3f} val={va_acc:.3f} "
                  f"test={te_fam['_overall']:.3f} real={te_fam.get('real', 0):.3f} "
                  f"sg3={sg3:.3f}", flush=True)

            # apply the pre-written rule as we go
            if best is None or va_acc > best["val_acc"]:
                best = rec
                torch.save(model.state_dict(), OUT / f"attempt7_baseline_seed{seed}.pt")

            results["runs"][str(seed)] = {"per_epoch": per_epoch, "selected": best}
            save_atomic(OUT / "ATTEMPT7_BASELINE.json", results)

        print(f"seed {seed} selected epoch {best['epoch']} "
              f"(val {best['val_acc']:.3f})\n", flush=True)

    # ---- summary across seeds: mean and range, never a single best ----
    fams = sorted(results["runs"]["0"]["selected"]["test_by_family"])
    lines = ["# Attempt 7, run 1: baseline across 3 seeds\n\n",
             f"    gpu={results['gpu']}  epochs={EPOCHS}  batch={BATCH}  lr={LR}\n",
             f"    train={len(tr)}  val={len(va)}  test={len(te)}\n",
             f"    selection rule: {results['selection_rule']}\n\n",
             "Each seed contributes the epoch its selection rule chose.\n\n",
             "| family | mean | min | max | spread |\n|---|---:|---:|---:|---:|\n"]
    for f in fams:
        vals = [results["runs"][str(s)]["selected"]["test_by_family"][f] for s in SEEDS]
        lines.append(f"| {f} | {sum(vals)/len(vals):.3f} | {min(vals):.3f} | "
                     f"{max(vals):.3f} | {max(vals)-min(vals):.3f} |\n")

    secs = [e["secs"] for s in SEEDS for e in results["runs"][str(s)]["per_epoch"]]
    lines += [f"\n**Timing: {sum(secs)/len(secs):.0f}s per epoch on "
              f"{results['gpu']}** ({min(secs):.0f} to {max(secs):.0f}).\n",
              f"Total for {len(SEEDS)} seeds x {EPOCHS} epochs: "
              f"{sum(secs)/3600:.2f} GPU-hours.\n"]
    (OUT / "ATTEMPT7_BASELINE.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
