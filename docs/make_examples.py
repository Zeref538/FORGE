"""Build the side-by-side example figure: same faces, old model vs new model.

Every face used here is StyleGAN3 output, so it is a generated image and not
a photograph of anyone. That matters: the audit asked for real examples on
the page, and synthetic faces are the only ones this project can publish
without a consent question.

The old model is read straight out of git history, so this does not depend on
a file lying around:

    git show a60f0e0^:web/model/forge_model.onnx

Selection is deterministic. Images are taken in index order from the test
slice, then the first few of each category are kept, so re-running picks the
same faces rather than the most flattering ones.

    python docs/make_examples.py
"""
import csv
import json
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "ml" / "phase1" / "output"
NEW_ONNX = ROOT / "web" / "model" / "forge_model.onnx"
NEW_CAL = ROOT / "web" / "model" / "calibration.json"
OLD_REF = "a60f0e0^:web/model/forge_model.onnx"
OLD_CAL_REF = "a60f0e0^:web/model/calibration.json"
OUT = ROOT / "web" / "img"
STYLEGAN3 = "real-vs-fake-faces-stylegan3/Fake faces"
OLD_PREFIX = "/kaggle/working/normalized/"

PROJ = "#a1123c"
OK = "#2f6f4f"
INK = "#1c1917"


def git_show(ref, suffix):
    out = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
    if out.returncode != 0:
        sys.exit(f"git show {ref} failed: {out.stderr.decode()[:200]}")
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.write(out.stdout)
    f.close()
    return Path(f.name)


def load_and_resplit():
    rows = list(csv.DictReader(open(PHASE1 / "splits.csv", newline="")))
    for r in rows:
        if r["path"].startswith(OLD_PREFIX):
            r["path"] = str(PHASE1 / "normalized" / r["path"][len(OLD_PREFIX):])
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


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tensor(path):
    im = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)[None]


def probs(sess, paths, temp, batch=32):
    out = []
    for i in range(0, len(paths), batch):
        x = np.concatenate([tensor(p) for p in paths[i:i + batch]])
        lg = sess.run(None, {"image": x})[0].squeeze(1)
        out.append(1.0 / (1.0 + np.exp(-lg / temp)))
    return np.concatenate(out)


def main():
    rows = [r for r in load_and_resplit()
            if r["split"] == "test" and r["family"] == STYLEGAN3]
    rows.sort(key=lambda r: r["path"])
    paths = [r["path"] for r in rows]
    print(f"{len(paths)} StyleGAN3 test images")

    old_onnx = git_show(OLD_REF, ".onnx")
    old_cal = json.loads(git_show(OLD_CAL_REF, ".json").read_text())
    new_cal = json.loads(NEW_CAL.read_text())

    p_old = probs(ort.InferenceSession(str(old_onnx)), paths, old_cal["temperature"])
    p_new = probs(ort.InferenceSession(str(NEW_ONNX)), paths, new_cal["temperature"])
    print(f"caught by old model: {(p_old > .5).mean():.3f}   "
          f"by new model: {(p_new > .5).mean():.3f}")

    fixed = [i for i in range(len(paths)) if p_old[i] <= .5 < p_new[i]][:4]
    still = [i for i in range(len(paths)) if p_old[i] <= .5 and p_new[i] <= .5][:2]
    picks = [(i, "fixed") for i in fixed] + [(i, "still wrong") for i in still]

    fig, axes = plt.subplots(2, len(picks), figsize=(2.05 * len(picks), 3.5),
                             gridspec_kw={"height_ratios": [3.1, 1.35]})
    fig.patch.set_facecolor("#ffffff")
    for col, (i, kind) in enumerate(picks):
        ax = axes[0][col]
        ax.imshow(Image.open(paths[i]).convert("RGB").resize((224, 224)))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(PROJ if kind == "still wrong" else "#d6d3d1")
            s.set_linewidth(2.4 if kind == "still wrong" else 1)
        tx = axes[1][col]
        tx.axis("off")
        tx.text(.5, .95, "shipped before", ha="center", fontsize=8, color="#6b645f")
        tx.text(.5, .70, f"{p_old[i]:.2f}", ha="center", fontsize=13,
                color=OK if p_old[i] > .5 else PROJ, weight="bold")
        tx.text(.5, .40, "shipped now", ha="center", fontsize=8, color="#6b645f")
        tx.text(.5, .13, f"{p_new[i]:.2f}", ha="center", fontsize=13,
                color=OK if p_new[i] > .5 else PROJ, weight="bold")
    fig.suptitle("The same generated faces, judged by both models",
                 fontsize=13, x=0.02, ha="left", weight="bold", y=1.17)
    fig.text(0.02, 1.045,
             "Probability each model gives that the image is generated. Above 0.50 is a "
             "correct call. Every face here is StyleGAN3 output, not a photograph of anyone. "
             "The last two, outlined, are ones the current model still gets wrong.",
             fontsize=8.6, color="#57534e", ha="left")
    fig.tight_layout(rect=[0, 0, 1, 1.0])
    p = OUT / "fig-examples.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))

    # The examples are picked in index order, not chosen by looks, so the
    # ones that land in "still wrong" are whatever comes first. Readers will
    # still read a pattern into faces, so check for one rather than leave the
    # implication hanging. Central-box luminance is a crude stand-in for skin
    # tone, but it is measurable, and a crude check beats none.
    def face_lum(fp):
        a = np.asarray(Image.open(fp).convert("L").resize((224, 224)), dtype=float)
        return a[70:170, 70:154].mean()

    lum = np.array([face_lum(fp) for fp in paths])
    right = p_new > .5
    q = np.quantile(lum, [0, .25, .5, .75, 1.0])
    by_q = []
    for i in range(4):
        m = (lum >= q[i]) & (lum <= q[i + 1]) if i == 3 else (lum >= q[i]) & (lum < q[i + 1])
        by_q.append({"quartile": i + 1, "lum_lo": float(q[i]), "lum_hi": float(q[i + 1]),
                     "n": int(m.sum()), "recall": float(right[m].mean())})
        print(f"  luminance Q{i+1}: n={m.sum():3d} caught={right[m].mean():.3f}")

    (ROOT / "ml" / "phase2" / "output" / "EXAMPLES.json").write_text(json.dumps({
        "recall_by_face_luminance_quartile": by_q,
        "mean_luminance_caught": float(lum[right].mean()),
        "mean_luminance_missed": float(lum[~right].mean()),
        "stylegan3_test_n": len(paths),
        "recall_old": float((p_old > .5).mean()),
        "recall_new": float((p_new > .5).mean()),
        "picks": [{"file": Path(paths[i]).name, "kind": k,
                   "p_old": float(p_old[i]), "p_new": float(p_new[i])}
                  for i, k in picks],
    }, indent=2))


if __name__ == "__main__":
    main()
