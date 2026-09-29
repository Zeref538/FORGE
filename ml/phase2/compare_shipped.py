"""Shipped ONNX vs attempt-7 baseline on the SAME test split.

Reuses the probability cache threshold_sweep.py already wrote, so this costs
no inference. Both sides are the identical seed-0 resplit of the current
splits.csv, so the comparison is like-for-like on the test side. It is NOT
like-for-like on training: the shipped model was trained on an older, smaller
dataset snapshot (10 fake families, 5,000 reals).
"""
import csv, json, random, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(HERE / "phase1/output/splits.csv", newline="")))
random.seed(0)
by = defaultdict(list)
for r in rows:
    by[r["family"] if r["label"] == "fake" else f"real/{r['source_dataset']}"].append(r)
for fr in by.values():
    random.shuffle(fr)
    n = len(fr); a, b = int(n*.70), int(n*.85)
    for i, r in enumerate(fr):
        r["split"] = "train" if i < a else ("val" if i < b else "test")
te = [r for r in rows if r["split"] == "test"]

pt = np.load(HERE / "phase2/output/_threshold_probs.npz", allow_pickle=True)["pt"]
assert len(pt) == len(te), f"cache {len(pt)} != test {len(te)}"

ship = defaultdict(lambda: [0, 0])
for r, p in zip(te, pt):
    fake = r["label"] == "fake"
    k = r["family"] if fake else "real"
    ship[k][0] += int((p > 0.5) == fake); ship[k][1] += 1

base = json.load(open(HERE / "phase2/attempt7_baseline/output/ATTEMPT7_BASELINE.json"))
sel = [base["runs"][str(s)]["selected"]["test_by_family"] for s in base["seeds"]]

print(f"{'family':52s} {'shipped':>8s} {'baseline (mean, min-max)':>26s} {'delta':>7s}")
worse, rowsout = [], []
for k in sorted(ship):
    s = ship[k][0] / ship[k][1]
    v = [x[k] for x in sel]
    d = st.mean(v) - s
    if d < -0.02: worse.append(k)
    rowsout.append((k, s, st.mean(v), min(v), max(v), d))
    print(f"{k[:52]:52s} {s:8.3f} {st.mean(v):11.3f} ({min(v):.3f}-{max(v):.3f}) {d:+7.3f}")
so = sum(c for c, _ in ship.values()) / sum(n for _, n in ship.values())
bo = st.mean(x["_overall"] for x in sel)
print(f"\n{'OVERALL':52s} {so:8.3f} {bo:11.3f} {'':13s} {bo-so:+7.3f}")
print("\nfamilies worse by more than 2 points:", worse or "none")
print("wins on every seed (overall):",
      all(x["_overall"] > so for x in sel))
json.dump({"shipped_overall": so, "baseline_overall": bo, "rows": rowsout,
           "worse_by_2pts": worse},
          open(HERE / "phase2/output/SHIPPED_VS_BASELINE.json", "w"), indent=2)
