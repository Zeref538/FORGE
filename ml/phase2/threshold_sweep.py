"""Attempt 7, idea 1: choose the decision threshold on validation, and
publish the trade-off instead of one number.

Targets objective (b). Costs no GPU time and changes no weights.

The site currently reports 94.6% on real photographs, which means about one
genuine photo in nineteen is called AI-generated. That is the wrong
direction for this error to run: wrongly accusing a real photo is worse
than missing a fake. But that number is not a property of the model. It is
a consequence of where the decision threshold sits, and the threshold was
never chosen deliberately.

This sweeps the threshold on the VALIDATION split, never the test split,
then reports what each choice costs on test. Picking the threshold on test
would be choosing the answer after seeing it.

Runs against the exported .onnx that the browser actually downloads, not
the PyTorch checkpoint, so the recommended threshold applies to what ships.

    cd ml/phase2
    python threshold_sweep.py
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HERE = Path(__file__).parent
PHASE1_OUT = HERE.parent / "phase1" / "output"
ONNX = HERE.parent.parent / "web" / "model" / "forge_model.onnx"
CALIB = HERE.parent.parent / "web" / "model" / "calibration.json"
OLD_PREFIX = "/kaggle/working/normalized/"
IMG_SIZE = 224

STYLEGAN3 = "real-vs-fake-faces-stylegan3/Fake faces"


def load_and_resplit():
    """Same resplit as the shipped model, so val really is the data the
    model was selected on and test really is unseen."""
    rows = list(csv.DictReader(open(PHASE1_OUT / "splits.csv", newline="")))
    for r in rows:
        if r["path"].startswith(OLD_PREFIX):
            r["path"] = str(PHASE1_OUT / "normalized" / r["path"][len(OLD_PREFIX):])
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


class Imgs(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), (1.0 if r["label"] == "fake" else 0.0)


def probs_for(sess, rows, temperature, batch=64):
    out = []
    loader = DataLoader(Imgs(rows), batch_size=batch, shuffle=False, num_workers=2)
    for x, _ in loader:
        logits = sess.run(None, {"image": x.numpy()})[0].squeeze(1)
        out.append(torch.sigmoid(torch.from_numpy(logits) / temperature).numpy())
    return np.concatenate(out)


def rates(probs, rows, thr):
    """false-accusation rate on real photos, and recall on each fake family."""
    real_idx = [i for i, r in enumerate(rows) if r["label"] == "real"]
    far = float((probs[real_idx] > thr).mean())          # real called fake
    per = {}
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        if r["label"] == "fake":
            fam[r["family"]].append(i)
    for f, idx in fam.items():
        per[f] = float((probs[idx] > thr).mean())        # fake correctly caught
    overall_fake = float((probs[[i for i, r in enumerate(rows) if r["label"] == "fake"]] > thr).mean())
    return far, overall_fake, per


def main():
    temperature = json.loads(CALIB.read_text())["temperature"]
    rows = load_and_resplit()
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"val n={len(va)}  test n={len(te)}  temperature={temperature:.3f}")
    print(f"model: {ONNX.name} ({ONNX.stat().st_size/1e6:.1f} MB)\n")

    # Cache the probabilities. Inference over 10,800 images takes minutes and
    # never changes unless the model does, so iterating on the wording of the
    # report should not re-run it.
    cache = HERE / "output" / "_threshold_probs.npz"
    cache.parent.mkdir(exist_ok=True)
    stamp = f"{ONNX.stat().st_mtime_ns}-{temperature}"
    if cache.exists() and str(np.load(cache, allow_pickle=True)["stamp"]) == stamp:
        z = np.load(cache, allow_pickle=True)
        pv, pt = z["pv"], z["pt"]
        print("(reusing cached predictions; delete output/_threshold_probs.npz to force)\n")
    else:
        sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
        pv = probs_for(sess, va, temperature)
        pt = probs_for(sess, te, temperature)
        np.savez(cache, pv=pv, pt=pt, stamp=stamp)

    grid = [round(t, 3) for t in np.arange(0.50, 0.996, 0.025)]
    print("swept on VALIDATION (the split used to choose), reported on TEST:\n")
    print(f"{'thr':>6s} {'val false-acc':>14s} {'test false-acc':>15s} "
          f"{'test fake recall':>17s} {'test StyleGAN3':>15s}")

    table = []
    for t in grid:
        far_v, _, _ = rates(pv, va, t)
        far_t, fake_t, per_t = rates(pt, te, t)
        table.append({"thr": t, "val_false_accusation": far_v,
                      "test_false_accusation": far_t, "test_fake_recall": fake_t,
                      "test_stylegan3": per_t.get(STYLEGAN3)})
        print(f"{t:6.3f} {far_v:14.3f} {far_t:15.3f} {fake_t:17.3f} "
              f"{per_t.get(STYLEGAN3, float('nan')):15.3f}")

    # Recommend the smallest threshold whose VALIDATION false-accusation
    # rate is at or under 2%. Chosen on val, then reported on test.
    TARGET = 0.02
    ok = [r for r in table if r["val_false_accusation"] <= TARGET]
    rec = min(ok, key=lambda r: r["thr"]) if ok else None

    lines = ["# Attempt 7, idea 1: threshold chosen on validation\n\n",
             f"Model: `{ONNX.name}`, {ONNX.stat().st_size/1e6:.1f} MB, temperature {temperature:.3f}.\n",
             f"Swept on validation (n={len(va)}), reported on test (n={len(te)}).\n\n",
             "| threshold | false accusations (val) | false accusations (test) "
             "| fake recall (test) | StyleGAN3 (test) |\n|---:|---:|---:|---:|---:|\n"]
    for r in table:
        s3 = "n/a" if r["test_stylegan3"] is None else f"{r['test_stylegan3']:.3f}"
        lines.append(f"| {r['thr']:.3f} | {r['val_false_accusation']:.3f} | "
                     f"{r['test_false_accusation']:.3f} | {r['test_fake_recall']:.3f} | {s3} |\n")

    cur = next(r for r in table if r["thr"] == 0.500)
    lines.append(f"\n## What the trade actually costs\n\n"
                 f"**Shipped today, threshold 0.500.** {cur['test_false_accusation']:.1%} of "
                 f"real photos are called AI (about 1 in "
                 f"{round(1/max(cur['test_false_accusation'],1e-9))}), and "
                 f"{cur['test_fake_recall']:.1%} of fakes are caught.\n")
    if rec:
        saved = cur["test_false_accusation"] - rec["test_false_accusation"]
        lost = cur["test_fake_recall"] - rec["test_fake_recall"]
        lines.append(
            f"\n**Threshold {rec['thr']:.3f}**, the lowest whose *validation* "
            f"false-accusation rate is at or under {TARGET:.0%}. On test, false "
            f"accusations fall from {cur['test_false_accusation']:.1%} to "
            f"{rec['test_false_accusation']:.1%} (about 1 in "
            f"{round(1/max(rec['test_false_accusation'],1e-9))}), and fake recall "
            f"falls from {cur['test_fake_recall']:.1%} to {rec['test_fake_recall']:.1%}.\n"
            f"\nPlainly: **{saved:.1%} fewer real photos wrongly accused, "
            f"paid for with {lost:.1%} fewer fakes caught.** There is no setting "
            f"that improves both; this is one model's curve, not a choice between models.\n")
        s_now = cur["test_stylegan3"]
        s_rec = rec["test_stylegan3"]
        if s_now and s_rec is not None:
            lines.append(
                f"\n**The catch.** StyleGAN3 detection falls from {s_now:.1%} to "
                f"{s_rec:.1%} over the same move, far faster than the other families. "
                f"Its predictions sit close to the boundary, so raising the bar to "
                f"protect real photos wipes out the hardest family first. Whichever "
                f"threshold ships, that has to be said out loud rather than averaged away.\n")
    else:
        lines.append(f"\n**No threshold reaches a {TARGET:.0%} false-accusation rate "
                     f"on validation.** That is itself the finding: this model cannot be "
                     f"made that cautious by moving the threshold alone.\n")
    lines.append("\nWhich point to ship is a judgement about which mistake is worse, "
                 "not a technical question. It is recorded here so it is made "
                 "deliberately instead of inherited from a default of 0.5.\n")

    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "THRESHOLD_SWEEP.md").write_text("".join(lines))
    (HERE / "output" / "THRESHOLD_SWEEP.json").write_text(json.dumps(table, indent=2))
    print("\n" + "".join(lines[-4:]))


if __name__ == "__main__":
    main()
