"""Attempt 7, idea 3: pick the checkpoint with leave-one-family-out validation.

Costs no GPU. It re-reads the per-epoch logs the baseline already wrote and
asks a counterfactual: if a different rule had chosen the checkpoint, would
a better one have been kept?

The problem, already named in the README. Checkpoints are chosen by overall
validation accuracy, and validation contains only families the model
trained on. So selection is blind to the unseen-generator case the whole
project is about. Attempt 6 shipped a number that came from one lucky
epoch for exactly this reason.

The alternative rule tested here. For each family F in turn, score each
epoch by its validation accuracy averaged over every family EXCEPT F, then
keep the epoch that scores highest. F stands in for a generator the
selector cannot see. Whether that produces a checkpoint which is better on
F is the question.

This is an honest counterfactual and not a new result: it reuses epochs
that were already trained, so it can only choose among five checkpoints per
seed. If the rule helps it should show up as consistently better test
accuracy on the excluded family, across all three seeds.

    cd ml/phase2
    python lofo_selection.py
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
BASELINE = HERE / "attempt7_baseline" / "output" / "ATTEMPT7_BASELINE.json"
STYLEGAN3 = "real-vs-fake-faces-stylegan3/Fake faces"


def families(epoch_rec):
    return [k for k in epoch_rec["val_by_family"] if not k.startswith("_")]


def pick_overall(epochs):
    """The rule in use today: highest overall validation accuracy."""
    return max(epochs, key=lambda e: e["val_acc"])


def pick_lofo(epochs, excluded):
    """Highest MEAN validation accuracy across families, excluding one.

    Mean over families rather than over images, so a large family cannot
    dominate the score the way it does in the overall number.
    """
    def score(e):
        vals = [v for k, v in e["val_by_family"].items()
                if not k.startswith("_") and k != excluded]
        return sum(vals) / len(vals)
    return max(epochs, key=score)


def main():
    if not BASELINE.exists():
        raise SystemExit(f"{BASELINE} not found. Run the baseline kernel first "
                         f"and pull its output.")
    data = json.loads(BASELINE.read_text())
    seeds = [str(s) for s in data["seeds"]]
    fams = families(data["runs"][seeds[0]]["per_epoch"][0])

    rows = []
    for fam in fams:
        base_vals, lofo_vals = [], []
        for s in seeds:
            eps = data["runs"][s]["per_epoch"]
            base_vals.append(pick_overall(eps)["test_by_family"][fam])
            lofo_vals.append(pick_lofo(eps, fam)["test_by_family"][fam])
        rows.append({
            "family": fam,
            "baseline_mean": st.mean(base_vals), "baseline_min": min(base_vals),
            "baseline_max": max(base_vals),
            "lofo_mean": st.mean(lofo_vals), "lofo_min": min(lofo_vals),
            "lofo_max": max(lofo_vals),
            "delta": st.mean(lofo_vals) - st.mean(base_vals),
            "wins_all_seeds": all(l >= b for l, b in zip(lofo_vals, base_vals)),
        })

    rows.sort(key=lambda r: r["delta"])
    print(f"{'family':50s} {'baseline':>9s} {'LOFO':>9s} {'delta':>8s} {'all seeds':>10s}")
    for r in rows:
        print(f"{r['family'][:50]:50s} {r['baseline_mean']:9.3f} {r['lofo_mean']:9.3f} "
              f"{r['delta']:+8.3f} {'yes' if r['wins_all_seeds'] else 'no':>10s}")

    improved = [r for r in rows if r["delta"] > 0]
    consistent = [r for r in rows if r["wins_all_seeds"] and r["delta"] > 0]
    mean_delta = st.mean(r["delta"] for r in rows)
    sg3 = next((r for r in rows if r["family"] == STYLEGAN3), None)

    if consistent and mean_delta > 0.005:
        verdict = (f"Leave-one-family-out selection helps: mean {mean_delta:+.3f} "
                   f"across families, and {len(consistent)} of {len(rows)} improve "
                   f"on every seed. Worth adopting as the selection rule.")
    elif mean_delta > 0:
        verdict = (f"Leave-one-family-out selection is marginally positive "
                   f"({mean_delta:+.3f} mean) but only {len(consistent)} of "
                   f"{len(rows)} families improve on every seed. Too weak to "
                   f"adopt on this evidence.")
    else:
        verdict = (f"Leave-one-family-out selection does not help: mean "
                   f"{mean_delta:+.3f} across families. With only "
                   f"{data['epochs']} epochs per seed the rule is choosing "
                   f"between very similar checkpoints, so there may be little "
                   f"for any rule to find.")
    print("\nVERDICT:", verdict)

    lines = ["# Attempt 7, idea 3: leave-one-family-out checkpoint selection\n\n",
             "No GPU. Re-reads the baseline's per-epoch logs and asks which "
             "checkpoint a different selection rule would have kept.\n\n",
             "Today's rule is highest overall validation accuracy, where "
             "validation holds only families the model trained on. The "
             "alternative scores each epoch on every family except one, so the "
             "excluded family stands in for a generator the selector cannot "
             "see.\n\n",
             f"Three seeds, {data['epochs']} epochs each. Test accuracy on the "
             f"excluded family, mean across seeds:\n\n",
             "| family | current rule | leave-one-out | change | better on every seed |\n",
             "|---|---:|---:|---:|:--|\n"]
    for r in rows:
        lines.append(f"| {r['family']} | {r['baseline_mean']:.3f} | {r['lofo_mean']:.3f} "
                     f"| {r['delta']:+.3f} | {'yes' if r['wins_all_seeds'] else 'no'} |\n")
    if sg3:
        lines.append(f"\nStyleGAN3 specifically: {sg3['baseline_mean']:.3f} to "
                     f"{sg3['lofo_mean']:.3f} ({sg3['delta']:+.3f}), "
                     f"range {sg3['lofo_min']:.3f} to {sg3['lofo_max']:.3f} "
                     f"across seeds.\n")
    lines.append(f"\n**Verdict.** {verdict}\n")
    lines.append("\nLimit of this test: it can only choose among checkpoints that "
                 "were already trained, so it measures whether a better epoch "
                 "existed and was missed, not whether a different rule would "
                 "have produced better epochs.\n")

    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "LOFO_SELECTION.md").write_text("".join(lines))
    (HERE / "output" / "LOFO_SELECTION.json").write_text(
        json.dumps({"rows": rows, "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()
