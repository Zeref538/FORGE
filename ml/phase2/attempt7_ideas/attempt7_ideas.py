"""Attempt 7, run 2: ideas 2 and 4, three seeds each.

Both need retraining, so they share one kernel and one queue wait. Idea 1
(threshold) and idea 3 (selection rule) need no GPU and were done on CPU.
Idea 5 (NPR) was dropped by its pre-check.

IDEA 2, resolution-matched input.
  The dataset is confounded. A decision tree given only the original file's
  width, height and format scores 0.861, against 0.927 for the real model,
  and eleven of twelve fake families are identified perfectly with no
  pixels at all. Class correlates almost exactly with source resolution:
  BigGAN is born at 128px and upscaled, Midjourney at 1024px and
  downscaled. Upsampling blur survives into the tensor, so "how much was
  this enlarged" is usable as a stand-in for "is this fake".

  Phase 1 normalised every image to 512px JPEG, which equalised the
  container but not the resampling history already baked in. Rebuilding
  from the original files would be the clean fix and costs a full dataset
  rebuild and re-upload.

  Cheaper equivalent used here: put every image through the SAME
  destructive cycle, downscale to 128 (the smallest native size in the
  corpus) then back up to 224. Everything ends up equally degraded, so the
  difference in resampling history is gone even though the absolute
  detail loss is worse.

  Expect overall accuracy to FALL. That is the point. If it holds, the
  model was reading the image and 0.927 was honest. If it collapses, much
  of that number was provenance. Either answer is worth publishing.

IDEA 4, family-balanced sampling.
  Real images number 8,245 and each fake family has 2,500, so pos_weight
  balances real against fake but within the fake class StyleGAN3 is one
  family in twelve and contributes about 7% of the fake gradient. The
  model has little incentive to solve the hardest family. This samples
  families evenly per epoch instead.

SELECTION RULE, fixed before the run and identical to the baseline:
highest overall validation accuracy. Idea 2 and idea 4 must beat the
baseline under the SAME rule, otherwise the comparison measures the rule.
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

OUT = Path("/kaggle/working")
OLD_PREFIX = "/kaggle/working/normalized/"
IMG_SIZE = 224
COMMON_SIZE = 128        # smallest native size in the corpus (BigGAN)
LR = 1e-4
SEEDS = [0, 1, 2]
EPOCHS = 5
BATCH = 32
VARIANTS = ["resolution_matched", "family_balanced"]


def guard_gpu():
    if not torch.cuda.is_available():
        sys.exit("no CUDA; this run exists to use a GPU")
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    print(f"GPU: {torch.cuda.get_device_name(0)}  {cap}")
    if cap not in archs:
        sys.exit(f"{cap} not in {archs}; that is the P100 trap, set machine_shape")
    torch.zeros(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    print("GPU usable.\n", flush=True)
    return torch.device("cuda")


def find_data_root():
    hits = list(Path("/kaggle/input").rglob("splits.csv"))
    if not hits:
        for p in sorted(Path("/kaggle/input").rglob("*"))[:60]:
            print("   ", p)
        raise FileNotFoundError("splits.csv missing")
    return hits[0].parent


DEVICE = guard_gpu()
DATA_ROOT = find_data_root()


def load_and_resplit():
    """Byte-identical to the baseline, split pinned to seed 0 so every
    variant and seed sees the same train/val/test images."""
    with open(DATA_ROOT / "splits.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["path"].startswith(OLD_PREFIX):
            r["path"] = str(DATA_ROOT / r["path"][len(OLD_PREFIX):])
    random.seed(0)
    by_family = defaultdict(list)
    for r in rows:
        key = r["family"] if r["label"] == "fake" else f"real/{r['source_dataset']}"
        by_family[key].append(r)
    for frows in by_family.values():
        random.shuffle(frows)
        n = len(frows)
        a, b = int(n * 0.70), int(n * 0.85)
        for i, r in enumerate(frows):
            r["split"] = "train" if i < a else ("val" if i < b else "test")
    return rows


NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def make_tf(variant, train):
    """Idea 2 inserts one extra step: squeeze through COMMON_SIZE first.

    Applied to train AND eval. If only training saw the degradation the
    model would be tested on sharper images than it ever learned from.
    """
    squeeze = [transforms.Resize((COMMON_SIZE, COMMON_SIZE))] \
        if variant == "resolution_matched" else []
    if train:
        return transforms.Compose(
            squeeze + [transforms.Resize((IMG_SIZE, IMG_SIZE)),
                       transforms.RandomHorizontalFlip(),
                       transforms.ToTensor(), NORM])
    return transforms.Compose(
        squeeze + [transforms.Resize((IMG_SIZE, IMG_SIZE)),
                   transforms.ToTensor(), NORM])


class FORGEDataset(Dataset):
    def __init__(self, rows, variant, train):
        self.rows = rows
        self.tf = make_tf(variant, train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), \
            (1.0 if r["label"] == "fake" else 0.0)


def family_balanced_sampler(rows):
    """Equal expected draws per family per epoch.

    Weight each image by 1/size-of-its-family, so a 2,500 image family and
    an 8,245 image one contribute the same total.
    """
    key = [r["family"] if r["label"] == "fake" else "real" for r in rows]
    counts = defaultdict(int)
    for k in key:
        counts[k] += 1
    weights = [1.0 / counts[k] for k in key]
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True)


def build():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    return m.to(DEVICE)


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
def eval_by_family(model, rows, variant):
    model.eval()
    loader = DataLoader(FORGEDataset(rows, variant, False), batch_size=64,
                        shuffle=False, num_workers=2)
    preds = []
    for x, _ in loader:
        preds.extend((model(x.to(DEVICE)).squeeze(1) > 0).cpu().int().tolist())
    per = defaultdict(lambda: [0, 0])
    for r, p in zip(rows, preds):
        true = 1 if r["label"] == "fake" else 0
        k = r["family"] if r["label"] == "fake" else "real"
        per[k][0] += int(p == true)
        per[k][1] += 1
    out = {k: c / n for k, (c, n) in per.items()}
    out["_overall"] = sum(c for c, _ in per.values()) / sum(n for _, n in per.values())
    return out


def save_atomic(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def main():
    rows = load_and_resplit()
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    n_real = sum(1 for r in tr if r["label"] == "real")
    pos_weight = torch.tensor([n_real / (len(tr) - n_real)], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"train={len(tr)} val={len(va)} test={len(te)}")
    print(f"variants={VARIANTS} seeds={SEEDS} epochs={EPOCHS}\n", flush=True)

    results = {"selection_rule": "highest overall validation accuracy",
               "gpu": torch.cuda.get_device_name(0), "epochs": EPOCHS,
               "seeds": SEEDS, "common_size": COMMON_SIZE, "runs": {}}

    for variant in VARIANTS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            random.seed(1000 + seed)
            model = build()
            opt = torch.optim.Adam(model.parameters(), lr=LR)

            ds = FORGEDataset(tr, variant, True)
            if variant == "family_balanced":
                loader = DataLoader(ds, batch_size=BATCH, num_workers=2,
                                    sampler=family_balanced_sampler(tr), pin_memory=True)
            else:
                loader = DataLoader(ds, batch_size=BATCH, shuffle=True,
                                    num_workers=2, pin_memory=True)
            val_loader = DataLoader(FORGEDataset(va, variant, False), batch_size=BATCH,
                                    shuffle=False, num_workers=2, pin_memory=True)

            per_epoch, best = [], None
            for ep in range(1, EPOCHS + 1):
                t0 = time.time()
                _, tr_acc = run_epoch(model, loader, loss_fn, opt)
                _, va_acc = run_epoch(model, val_loader, loss_fn)
                secs = time.time() - t0
                va_fam = eval_by_family(model, va, variant)
                te_fam = eval_by_family(model, te, variant)
                rec = {"epoch": ep, "secs": round(secs, 1),
                       "train_acc": round(tr_acc, 4), "val_acc": round(va_acc, 4),
                       "val_by_family": va_fam, "test_by_family": te_fam}
                per_epoch.append(rec)
                sg3 = te_fam.get("real-vs-fake-faces-stylegan3/Fake faces", float("nan"))
                print(f"{variant} seed {seed} ep {ep}/{EPOCHS} {secs:6.0f}s "
                      f"val={va_acc:.3f} test={te_fam['_overall']:.3f} "
                      f"real={te_fam.get('real', 0):.3f} sg3={sg3:.3f}", flush=True)
                if best is None or va_acc > best["val_acc"]:
                    best = rec
                results["runs"][f"{variant}/{seed}"] = {"per_epoch": per_epoch,
                                                        "selected": best}
                save_atomic(OUT / "ATTEMPT7_IDEAS.json", results)
            print(f"{variant} seed {seed}: selected epoch {best['epoch']}\n", flush=True)

    lines = ["# Attempt 7, run 2: ideas 2 and 4\n\n",
             f"    gpu={results['gpu']} epochs={EPOCHS} seeds={SEEDS}\n",
             f"    selection rule: {results['selection_rule']}\n",
             f"    idea 2 squeezes every image through {COMMON_SIZE}px first\n\n"]
    for variant in VARIANTS:
        sel = [results["runs"][f"{variant}/{s}"]["selected"] for s in SEEDS]
        fams = sorted(sel[0]["test_by_family"])
        lines.append(f"\n## {variant}\n\n| family | mean | min | max |\n|---|---:|---:|---:|\n")
        for f in fams:
            v = [s["test_by_family"][f] for s in sel]
            lines.append(f"| {f} | {sum(v)/len(v):.3f} | {min(v):.3f} | {max(v):.3f} |\n")
    secs = [e["secs"] for r in results["runs"].values() for e in r["per_epoch"]]
    lines.append(f"\nTiming: {sum(secs)/len(secs):.0f}s per epoch, "
                 f"{sum(secs)/3600:.2f} GPU-hours total.\n")
    (OUT / "ATTEMPT7_IDEAS.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
