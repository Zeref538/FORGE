"""Attempt 7, idea 5 pre-check: can NPR separate StyleGAN3 at all?

NPR (Neighbouring Pixel Relationships), Tan et al., CVPR 2024,
arXiv 2312.10461. The idea: CNN generators build images by repeatedly
upsampling, and upsampling leaves a faint grid-locked texture. Subtract
from an image its own nearest-neighbour downsample-then-upsample and that
grid residue is what remains. Real camera photos have no such grid.

    NPR(x) = x - upsample(downsample(x))

Why pre-check instead of just training: StyleGAN3's whole published purpose
is removing exactly this artifact. It is "Alias-Free GAN" (Karras et al.,
NeurIPS 2021), redesigned so detail sticks to surfaces rather than to pixel
coordinates. So NPR may help least precisely where target (a) needs it
most, and finding that out costs minutes on a CPU rather than GPU hours.

POSITIVE CONTROL, and the reason this test can be trusted: the same
measurement runs on BigGAN, an ordinary CNN generator with conventional
upsampling. If NPR separates BigGAN but not StyleGAN3, NPR works and
StyleGAN3 is genuinely immune. If it separates neither, the implementation
is wrong and no conclusion about StyleGAN3 is available. Without the
control, a null result is unreadable.

    cd ml/phase2
    python npr_precheck.py
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

HERE = Path(__file__).parent
PHASE1_OUT = HERE.parent / "phase1" / "output"
OLD_PREFIX = "/kaggle/working/normalized/"

N_PER_CLASS = 500     # per the plan
SIZE = 224
STYLEGAN3 = "real-vs-fake-faces-stylegan3/Fake faces"
BIGGAN = "unbiased-tiny-genimage/BigGAN"


def npr(arr, stride=2):
    """x minus its own nearest-neighbour down-then-up sample.

    Nearest neighbour matters: a smooth interpolation would blur away the
    very grid structure being measured.
    """
    down = arr[::stride, ::stride]
    up = np.repeat(np.repeat(down, stride, axis=0), stride, axis=1)
    return arr - up[:arr.shape[0], :arr.shape[1]]


def features(path):
    """Summarise the NPR residual into a few scale-free numbers.

    The paper feeds the residual to a CNN. This pre-check only asks whether
    the signal is present at all, so cheap summary statistics are enough:
    if a linear model on these is at chance, there is little for a CNN to
    find either.
    """
    im = Image.open(path).convert("L").resize((SIZE, SIZE))
    a = np.asarray(im, dtype=np.float32) / 255.0
    r = npr(a)
    # variance of the residual, and how much of it sits on the grid phase
    even = r[0::2, 0::2]
    odd = r[1::2, 1::2]
    cross = r[0::2, 1::2]
    return [
        r.std(), np.abs(r).mean(),
        even.std(), odd.std(), cross.std(),
        np.abs(even).mean() - np.abs(odd).mean(),   # grid-phase asymmetry
        float(np.mean(r > 0)),
    ]


def load_rows():
    rows = list(csv.DictReader(open(PHASE1_OUT / "splits.csv", newline="")))
    for r in rows:
        if r["path"].startswith(OLD_PREFIX):
            r["path"] = str(PHASE1_OUT / "normalized" / r["path"][len(OLD_PREFIX):])
    return rows


def probe(name, fake_rows, real_rows):
    random.seed(0)
    f = random.sample(fake_rows, min(N_PER_CLASS, len(fake_rows)))
    r = random.sample(real_rows, min(N_PER_CLASS, len(real_rows)))
    X = np.array([features(x["path"]) for x in f + r])
    y = np.array([1] * len(f) + [0] * len(r))
    scores = cross_val_score(
        LogisticRegression(max_iter=2000), X, y, cv=5, scoring="accuracy")
    print(f"  {name:28s} n={len(y):4d}  acc={scores.mean():.3f} "
          f"(+/- {scores.std():.3f})")
    return {"name": name, "n": int(len(y)), "acc": float(scores.mean()),
            "std": float(scores.std())}


def main():
    rows = load_rows()
    byfam = defaultdict(list)
    for r in rows:
        byfam[r["family"] if r["label"] == "fake" else "real"].append(r)

    # StyleGAN3's own paired reals: the only resolution-and-content matched
    # comparison in this dataset, and the fair test.
    sg3_reals = [r for r in byfam["real"]
                 if r["source_dataset"] == "real-vs-fake-faces-stylegan3"]

    print("NPR pre-check. Logistic regression on NPR summary statistics,")
    print("5-fold cross-validation. 0.500 is chance.\n")

    results = []
    results.append(probe("BigGAN vs all reals (control)", byfam[BIGGAN], byfam["real"]))
    results.append(probe("StyleGAN3 vs its own reals", byfam[STYLEGAN3], sg3_reals))
    results.append(probe("StyleGAN3 vs all reals", byfam[STYLEGAN3], byfam["real"]))

    ctrl = results[0]["acc"]
    fair = results[1]["acc"]

    print()
    if ctrl < 0.65:
        verdict = ("INCONCLUSIVE. The control is near chance, so the "
                   "implementation cannot be trusted and nothing can be "
                   "concluded about StyleGAN3.")
    elif fair < 0.60:
        verdict = (f"NPR works ({ctrl:.3f} on the control) but does NOT "
                   f"separate StyleGAN3 ({fair:.3f}, near chance). That is "
                   f"consistent with StyleGAN3 being alias-free by design. "
                   f"Skip the full NPR training run.")
    else:
        verdict = (f"NPR shows signal on StyleGAN3 ({fair:.3f}) with a "
                   f"working control ({ctrl:.3f}). Worth the GPU run.")
    print("VERDICT:", verdict)

    out = {"results": results, "verdict": verdict}
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "NPR_PRECHECK.json").write_text(json.dumps(out, indent=2))
    lines = ["# Attempt 7, idea 5 pre-check: NPR on StyleGAN3\n\n",
             "Logistic regression on NPR summary statistics, 5-fold "
             "cross-validation. Chance is 0.500.\n\n",
             "| comparison | n | accuracy |\n|---|---:|---:|\n"]
    for r in results:
        lines.append(f"| {r['name']} | {r['n']} | {r['acc']:.3f} "
                     f"(+/- {r['std']:.3f}) |\n")
    lines.append(f"\n**Verdict.** {verdict}\n")
    (HERE / "output" / "NPR_PRECHECK.md").write_text("".join(lines))


if __name__ == "__main__":
    main()
