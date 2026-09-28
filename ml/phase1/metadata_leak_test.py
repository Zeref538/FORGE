"""Can a model separate real from fake using NO pixels at all?

Trains a small decision tree on only the ORIGINAL file's width, height,
area, aspect ratio and format. It never sees an image.

If this scores near the real model, the dataset is confounded: class
correlates with where the file came from, and the headline accuracy is
partly measuring provenance rather than whether an image was generated.

Phase 0's leak audit checked sizes AFTER normalisation, where everything is
already 512 px JPEG, so it passed and missed this.

Run from ml/phase1/output (the folder holding splits.csv):

    cd ml/phase1/output
    python ../metadata_leak_test.py

Result on 2026-09-29: 0.861 from metadata alone against 0.927 for the
shipped model. Eleven of twelve fake families scored 1.000 with no pixels.
The exception is StyleGAN3, whose fakes and reals are both 256 px PNG face
crops, which is why it is the only family the metadata cannot separate and
the only one the real model finds hard.
"""
import csv
import random
from collections import defaultdict

import numpy as np
from sklearn.tree import DecisionTreeClassifier

SPLITS = "splits.csv"

# Accuracy of the shipped EfficientNet-B0, from
# ml/phase2/backbone_compare/output/BACKBONE_REPORT.md, for side-by-side.
SHIPPED = {
    "unbiased-tiny-genimage/BigGAN": 1.000,
    "unbiased-tiny-genimage/glide": 0.995,
    "sfhq-t2i-synthetic-faces-from-text-2-image-models/"
    "sfhq-t2i-synthetic-faces-from-text-2-image-models": 0.987,
    "unbiased-tiny-genimage/VQDM": 0.973,
    "unbiased-tiny-genimage/wukong": 0.973,
    "deepfake-face-images/Fake": 0.968,
    "unbiased-tiny-genimage/stable_diffusion_v_1_5": 0.965,
    "unbiased-tiny-genimage/ADM": 0.957,
    "real": 0.946,
    "unbiased-tiny-genimage/Midjourney": 0.933,
    "real-and-fake-ai-generated-art-images-dataset/aigen": 0.869,
    "ai-vs-real-images-dataset/aigen": 0.974,
    "real-vs-fake-faces-stylegan3/Fake faces": 0.515,
}
SHIPPED_OVERALL = 0.927


def load_and_resplit(path=SPLITS):
    """Reproduce phase2_backbones.load_and_resplit exactly.

    That script ignores the `split` column and re-splits every family
    70/15/15 under random.seed(0). Reproducing it here is what makes these
    numbers comparable to the shipped model's, rather than merely similar.
    """
    rows = list(csv.DictReader(open(path)))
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


def main():
    rows = load_and_resplit()
    fmt_ids = {f: i for i, f in enumerate(sorted({r["orig_format"] for r in rows}))}

    def featurise(r):
        w, h = int(r["orig_width"]), int(r["orig_height"])
        return [w, h, w * h, w / max(h, 1), fmt_ids[r["orig_format"]]]

    def xy(split):
        sub = [r for r in rows if r["split"] == split]
        X = np.array([featurise(r) for r in sub], dtype=float)
        y = np.array([1 if r["label"] == "fake" else 0 for r in sub])
        return X, y, sub

    Xtr, ytr, _ = xy("train")
    Xte, yte, te = xy("test")

    clf = DecisionTreeClassifier(max_depth=6, random_state=0).fit(Xtr, ytr)
    pred = clf.predict(Xte)

    print(f"train n={len(ytr)}   test n={len(yte)}   (same split as the shipped model)")
    print("features: original width, height, area, aspect ratio, format. NO pixels.\n")
    print(f"  metadata only, no pixels : {(pred == yte).mean():.3f}")
    print(f"  always guess majority    : {max(yte.mean(), 1 - yte.mean()):.3f}")
    print(f"  shipped model (pixels)   : {SHIPPED_OVERALL:.3f}\n")

    per = defaultdict(lambda: [0, 0])
    for r, p, t in zip(te, pred, yte):
        key = r["family"] if r["label"] == "fake" else "real"
        per[key][0] += int(p == t)
        per[key][1] += 1

    print(f"{'family':52s} {'n':>5s} {'meta-only':>10s} {'shipped':>9s}")
    for k in sorted(per, key=lambda k: -per[k][0] / per[k][1]):
        c, n = per[k]
        s = SHIPPED.get(k)
        shown = f"{s:9.3f}" if s is not None else f"{'n/a':>9s}"
        print(f"{k[:52]:52s} {n:5d} {c / n:10.3f} {shown}")


if __name__ == "__main__":
    main()
