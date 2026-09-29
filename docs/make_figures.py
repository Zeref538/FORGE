"""Draw the case-study figures from committed result files.

Nothing here is typed in by hand. Every number is read from a file under
`ml/`, so re-running this rebuilds the images and a stale chart is a bug
rather than an oversight:

    python docs/make_figures.py

Writes PNGs into web/img/. Drawn on white so they sit on either theme.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT / "ml" / "phase2"
OUT = ROOT / "web" / "img"

PROJ = "#a1123c"      # the project colour, same as the page
GREY = "#808080"      # the grey control
INK = "#1c1917"
RULE = "#d6d3d1"
FACE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": FACE,
    "axes.facecolor": FACE,
    "savefig.facecolor": FACE,
    "axes.edgecolor": RULE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})

# Short, readable names for families whose folder names are unwieldy.
PRETTY = {
    "unbiased-tiny-genimage/BigGAN": "BigGAN",
    "unbiased-tiny-genimage/glide": "GLIDE",
    "unbiased-tiny-genimage/ADM": "ADM",
    "unbiased-tiny-genimage/VQDM": "VQ-Diffusion",
    "unbiased-tiny-genimage/wukong": "Wukong",
    "unbiased-tiny-genimage/Midjourney": "Midjourney",
    "unbiased-tiny-genimage/stable_diffusion_v_1_5": "Stable Diffusion 1.5",
    "deepfake-face-images/Fake": "StyleGAN / StyleGAN2",
    "real-vs-fake-faces-stylegan3/Fake faces": "StyleGAN3",
    "sfhq-t2i-synthetic-faces-from-text-2-image-models/"
    "sfhq-t2i-synthetic-faces-from-text-2-image-models": "SFHQ-T2I",
    "real-and-fake-ai-generated-art-images-dataset/aigen": "AI artwork",
    "ai-vs-real-images-dataset/aigen": "Mixed AI set",
    "real": "Real photographs",
}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p.relative_to(ROOT)}")


def fig_families():
    """Per generator, never pooled. The point of the chart is the spread."""
    d = json.loads((ML / "output" / "ATTEMPT7_DEPLOY_STATS.json").read_text())
    rows = [(PRETTY.get(k, k), v) for k, v in d.items() if not k.startswith("_")]
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    worst = min(vals)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    colors = [PROJ if v == worst else GREY for v in vals]
    ax.barh(names, vals, color=colors, height=0.62)
    for y, v in enumerate(vals):
        # white pad so a label never sits on top of the pooled-average line
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9.5, color=INK,
                bbox=dict(facecolor=FACE, edgecolor="none", pad=1.2))
    pooled = d["_overall"]
    ax.axvline(pooled, color=INK, lw=1, ls="--")
    ax.text(pooled, len(vals) - 0.3, f"  pooled {pooled:.3f}",
            fontsize=9, color=INK, va="center")
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("accuracy on the test slice for that generator")
    ax.set_title("What it scores, one generator at a time",
                 fontsize=13, loc="left", pad=32, weight="bold")
    ax.text(0, 1.02, "Each bar is one generator family. The dashed line is the "
                      "single pooled number, which hides the worst bar.",
            transform=ax.transAxes, fontsize=9.5, color="#57534e")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=RULE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig-families.png")


HELDOUT_RE = re.compile(
    r"^\|\s*real-vs-fake-faces-stylegan3/Fake faces\s*\|\s*\d+\s*\|\s*([0-9.]+)\s*\|",
    re.M)


def read_heldout(folder):
    """StyleGAN3 accuracy from the held-out section of one ablation report.

    Reads the held-out block only. The same family name also appears in the
    seen-in-training table of later runs, and taking the first match there
    would silently report the wrong number.
    """
    hits = list((ML / folder / "output").glob("*.md"))
    if not hits:
        return None
    text = hits[0].read_text(encoding="utf-8", errors="replace")
    i = text.find("Held-out accuracy (generators never trained on)")
    if i == -1:
        return None
    m = HELDOUT_RE.search(text[i:])
    return float(m.group(1)) if m else None


def fig_unseen():
    """The actual subject of the project: what happens on a generator that
    was never in training."""
    attempts = [
        ("Blur + JPEG\naugmentation", "aug_ablation"),
        ("Frequency (FFT)\ninput channel", "freq_ablation"),
        ("CLIP frozen\nfeatures", "clip_probe"),
        ("Longer\ntraining", "epoch_ablation"),
        ("Higher input\nresolution", "scale_ablation"),
        ("Adding a related\nGAN family", "diversity_ablation"),
    ]
    names, vals = [], []
    for label, folder in attempts:
        v = read_heldout(folder)
        if v is None:
            raise SystemExit(f"no held-out StyleGAN3 number in {folder}")
        names.append(label)
        vals.append(v)

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.bar(names, vals, color=GREY, width=0.6)
    ax.axhline(0.5, color=INK, lw=1, ls="--")
    ax.text(len(names) - 0.4, 0.515, "a coin flip", fontsize=9, color=INK,
            ha="right")
    for x, v in enumerate(vals):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=10, color=INK)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("accuracy on StyleGAN3, never trained on")
    ax.set_title("Six ways to fix an unseen generator, and what each scored",
                 fontsize=13, loc="left", pad=32, weight="bold")
    ax.text(0, 1.02, "One bar per attempt. Every one is worse than guessing, "
                     "and four are close to never getting it right.",
            transform=ax.transAxes, fontsize=9.5, color="#57534e")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig-unseen.png")


CONF_RE = {
    "right": r"Correctly called fake \(confident, right\): \d+ \(([0-9.]+)%\)",
    "unsure": r"Called uncertain \(honest 'not sure'\): \d+ \(([0-9.]+)%\)",
    "wrong": r"Confidently called real \(confident, WRONG\): \d+ \(([0-9.]+)%\)",
    "r_right": r"Correctly called real \(confident, right\): \d+ \(([0-9.]+)%\)",
    "r_unsure": r"Called uncertain: \d+ \(([0-9.]+)%\)",
    "r_wrong": r"Confidently called fake \(confident, WRONG\): \d+ \(([0-9.]+)%\)",
}


def fig_confident():
    """Failing is one thing. Failing confidently is the finding."""
    t = (ML / "stability_check" / "output" / "CONFIDENCE_REPORT.md").read_text()
    g = {k: float(re.search(v, t).group(1)) for k, v in CONF_RE.items()}

    rows = [
        ("An unseen generator\n(StyleGAN3, 2,500 images)",
         g["right"], g["unsure"], g["wrong"]),
        ("Real photographs\n(750 images)",
         g["r_right"], g["r_unsure"], g["r_wrong"]),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    for y, (label, right, unsure, wrong) in enumerate(rows):
        ax.barh(y, right, color="#c9c9c9", height=0.5)
        ax.barh(y, unsure, left=right, color="#8a8a8a", height=0.5)
        ax.barh(y, wrong, left=right + unsure, color=PROJ, height=0.5)
        for x0, w, txt in ((0, right, f"{right:.1f}% right"),
                           (right, unsure, f"{unsure:.1f}% unsure"),
                           (right + unsure, wrong, f"{wrong:.1f}% confidently wrong")):
            if w > 9:
                ax.text(x0 + w / 2, y, txt, ha="center", va="center",
                        fontsize=9.5, color="#ffffff" if txt.endswith("wrong") else INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of images, %")
    ax.set_title("It does not fail quietly", fontsize=13, loc="left",
                 pad=46, weight="bold")
    ax.text(0, 1.12, "On a generator it never trained on, the most common "
                     "outcome is a confident wrong answer, not an unsure one.",
            transform=ax.transAxes, fontsize=9.5, color="#57534e")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.invert_yaxis()
    save(fig, "fig-confident.png")


def fig_threshold():
    """There is no setting that improves both. That is the whole chart."""
    rows = json.loads((ML / "output" / "THRESHOLD_SWEEP.json").read_text())
    thr = [r["thr"] for r in rows]
    far = [r["test_false_accusation"] * 100 for r in rows]
    rec = [r["test_fake_recall"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.plot(thr, far, color=PROJ, lw=2.2, label="real photos wrongly called AI")
    ax.plot(thr, rec, color=GREY, lw=2.2, ls="--", label="fakes correctly caught")
    ax.axvline(0.5, color=INK, lw=1, ls=":")
    ax.text(0.505, 30, " shipped setting", fontsize=9, color=INK)
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("share of images, %")
    ax.set_title("Protecting real photos costs caught fakes, always",
                 fontsize=13, loc="left", pad=32, weight="bold")
    ax.text(0, 1.02, "Moving the threshold right accuses fewer real photos "
                     "and catches fewer fakes. No setting improves both.",
            transform=ax.transAxes, fontsize=9.5, color="#57534e")
    ax.legend(frameon=False, fontsize=9.5, loc="center right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=RULE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig-threshold.png")


if __name__ == "__main__":
    fig_families()
    fig_unseen()
    fig_confident()
    fig_threshold()
