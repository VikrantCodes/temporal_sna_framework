import csv
import sys
from collections import defaultdict

path = "mitigation_results.csv"
with open(path) as f:
    rows = list(csv.DictReader(f))

print("=" * 100)
print("CHECK 1 — Baseline scores")
print("=" * 100)
nz = sum(1 for r in rows if float(r["baseline_score"]) > 0.0)
print(f"baseline_score > 0 : {nz}/{len(rows)}")

print()
print("Sample rows (first 5 + rows 15-20):")
header = f"{'action':32s} | {'base':>6s} | {'cf':>6s} | {'red':>8s} | {'cost':>5s} | {'ms':>8s} | {'acc':>5s} | {'cf_ev':>5s} | {'rem':>4s} | {'rew':>4s}"
print(header)
print("-" * len(header))
for r in rows[:5] + rows[15:20]:
    print(
        f"{r['action']:32s} | "
        f"{float(r['baseline_score']):>6.3f} | "
        f"{float(r['counterfactual_score']):>6.3f} | "
        f"{float(r['reduction']):>+8.4f} | "
        f"{float(r['intervention_cost']):>5.3f} | "
        f"{float(r['mitigation_score']):>+8.4f} | "
        f"{r['accepted']:>5s} | "
        f"{r['cf_evaluated']:>5s} | "
        f"{r['edges_removed']:>4s} | "
        f"{r['edges_reweighted']:>4s}"
    )

print()
print("=" * 100)
print("CHECK 2 — Action x acceptance breakdown")
print("=" * 100)
agg = defaultdict(lambda: {"n": 0, "acc": 0, "rej": 0})
for r in rows:
    a = r["action"]
    agg[a]["n"] += 1
    if r["accepted"] == "True":
        agg[a]["acc"] += 1
    else:
        agg[a]["rej"] += 1

h2 = f"{'action':32s} | {'n':>4s} | {'acc':>5s} | {'rej':>5s}"
print(h2)
print("-" * len(h2))
for a, d in sorted(agg.items()):
    print(f"{a:32s} | {d['n']:>4d} | {d['acc']:>5d} | {d['rej']:>5d}")

print()
print("=" * 100)
print("CHECK 3 — Non-NO_ACTION rows with cf_evaluated=False")
print("=" * 100)
sus = [r for r in rows if r["action"] != "NO_ACTION" and r["cf_evaluated"] == "False"]
print(f"count: {len(sus)}")
for r in sus[:10]:
    print(f"  {r['run_id']} / {r['action']} / base={r['baseline_score']} / accepted={r['accepted']}")

print()
print("=" * 100)
print("CHECK 4 — Baseline saturation summary")
print("=" * 100)
sat_base = sum(1 for r in rows if r["baseline_saturated"] == "True")
sat_cf = sum(1 for r in rows if r["counterfactual_saturated"] == "True")
print(f"baseline_saturated=True     : {sat_base}/{len(rows)}")
print(f"counterfactual_saturated=True: {sat_cf}/{len(rows)}")
