"""Export the attempt-7 seed-2 checkpoint to ONNX and re-fit its temperature.

Why a new script instead of reusing calibrate_and_export.py: that one builds
mobilenet_v3_small and reads splits.csv's `split` column. The attempt-7 runs
use efficientnet_b0 and the in-memory seed-0 resplit. Calibrating on the
wrong validation set would fit a temperature to images the model trained on.

Seed 2 is the checkpoint the pre-written rule selects: highest overall
validation accuracy of the three seeds (0.954, against 0.952 and 0.949).

    cd ml/phase2 && python export_attempt7.py
"""
import csv, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = Path(__file__).parent
PHASE1_OUT = HERE.parent / "phase1" / "output"
CKPT = HERE / "attempt7_baseline" / "output" / "attempt7_baseline_seed2.pt"
OUT = HERE / "output"
OLD_PREFIX = "/kaggle/working/normalized/"
IMG_SIZE = 224


def load_and_resplit():
    """Byte-identical to attempt7_baseline.py, so val here is the val the
    model was selected on and test is genuinely unseen."""
    rows = list(csv.DictReader(open(PHASE1_OUT / "splits.csv", newline="")))
    for r in rows:
        if r["path"].startswith(OLD_PREFIX):
            r["path"] = str(PHASE1_OUT / "normalized" / r["path"][len(OLD_PREFIX):])
    random.seed(0)
    by = defaultdict(list)
    for r in rows:
        by[r["family"] if r["label"] == "fake" else f"real/{r['source_dataset']}"].append(r)
    for fr in by.values():
        random.shuffle(fr)
        n = len(fr); a, b = int(n * .70), int(n * .85)
        for i, r in enumerate(fr):
            r["split"] = "train" if i < a else ("val" if i < b else "test")
    return rows


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), \
            (1.0 if r["label"] == "fake" else 0.0)


@torch.no_grad()
def logits_for(model, rows):
    lo, la = [], []
    for x, y in DataLoader(DS(rows), batch_size=128, num_workers=2):
        lo.append(model(x).squeeze(1)); la.append(y)
    return torch.cat(lo), torch.cat(la)


def fit_temperature(logits, labels):
    """One scalar divided into the logits before the sigmoid (Guo et al. 2017).
    It cannot change any decision at threshold 0.5 - it only rescales how
    confident the number looks, so 0.9 means roughly 90% right."""
    T = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=100)
    lf = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad(); l = lf(logits / T, labels); l.backward(); return l
    opt.step(closure)
    return T.item()


def ece(probs, labels, n_bins=10):
    """Expected calibration error: average gap between how sure the model
    says it is and how often it is actually right, over confidence bins."""
    conf = np.maximum(probs, 1 - probs)
    correct = ((probs > 0.5).astype(float) == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.sum() / len(probs) * abs(correct[m].mean() - conf[m].mean())
    return e


def main():
    rows = load_and_resplit()
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]

    m = models.efficientnet_b0(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    m.eval()

    vl, vlab = logits_for(m, va)
    tl, tlab = logits_for(m, te)
    T = fit_temperature(vl, vlab)

    raw = torch.sigmoid(tl).numpy()
    cal = torch.sigmoid(tl / T).numpy()
    tn = tlab.numpy()
    e_before, e_after = ece(raw, tn), ece(cal, tn)
    acc = float(((cal > 0.5) == (tn > 0.5)).mean())

    # uncertain band: widen around 0.5 on VAL until accuracy inside is near
    # chance. Same method as the shipped model, so the two are comparable.
    cv, vn = torch.sigmoid(vl / T).numpy(), vlab.numpy()
    band = None
    for w in np.arange(0.02, 0.35, 0.02):
        mk = np.abs(cv - 0.5) <= w
        if mk.sum() < 20:
            continue
        if ((cv[mk] > 0.5).astype(float) == vn[mk]).mean() <= 0.55:
            band = float(w)
        else:
            break
    band = band if band is not None else 0.05

    onnx_path = OUT / "forge_model_attempt7.onnx"
    torch.onnx.export(m, torch.randn(1, 3, IMG_SIZE, IMG_SIZE), str(onnx_path),
                      input_names=["image"], output_names=["logit"],
                      dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
                      opset_version=17, dynamo=False)

    fb, _ = next(iter(DataLoader(DS(te[:16]), batch_size=16)))
    with torch.no_grad():
        t_out = m(fb).numpy()
    o_out = ort.InferenceSession(str(onnx_path)).run(None, {"image": fb.numpy()})[0]
    diff = float(np.abs(t_out - o_out).max())

    size_mb = onnx_path.stat().st_size / 1e6
    rep = (f"# Attempt 7 model: calibration and export\n\n"
           f"Checkpoint: `{CKPT.name}` (seed 2, selected by highest overall "
           f"validation accuracy).\n\n"
           f"| | value |\n|---|---:|\n"
           f"| temperature | {T:.4f} |\n"
           f"| uncertain band | +/-{band:.2f} |\n"
           f"| ECE before calibration (test) | {e_before:.4f} |\n"
           f"| ECE after calibration (test) | {e_after:.4f} |\n"
           f"| test accuracy at 0.5 | {acc:.4f} |\n"
           f"| ONNX size | {size_mb:.1f} MB |\n"
           f"| max abs(torch - onnx), 16 images | {diff:.6f} |\n"
           f"| parity | {'PASS' if diff < 1e-4 else 'FAIL'} |\n")
    (OUT / "ATTEMPT7_EXPORT.md").write_text(rep)
    (OUT / "calibration_attempt7.json").write_text(
        json.dumps({"temperature": T, "uncertain_band": band}))
    print(rep)
    assert diff < 1e-4, f"ONNX parity FAILED: {diff}"


if __name__ == "__main__":
    main()
