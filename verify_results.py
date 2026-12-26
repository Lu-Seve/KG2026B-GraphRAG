"""Recompute public aggregates without third-party packages or clinical files."""
import csv, json, math, statistics
from pathlib import Path

base = Path(__file__).resolve().parent / "results"
with (base / "seed_metrics.csv").open() as f:
    rows = list(csv.DictReader(f))
groups = {}
for r in rows:
    g = groups.setdefault((r["cohort"], r["arm"]), {})
    seed = int(r["seed"])
    if seed in g:
        raise ValueError("Duplicate seed")
    g[seed] = r
with (base / "six_arms.csv").open() as f:
    reference = list(csv.reader(f))[3:]
assert len(reference) == len(groups) == 24
for cohort, arm, *numbers in reference:
    group = groups[cohort, arm]
    assert set(group) == {11, 23, 37, 51, 67}
    for i, metric in enumerate(["macro_f1", "accuracy", "precision", "auc"]):
        values = [float(r[metric]) for r in group.values()]
        for j, fn in enumerate([statistics.mean, statistics.stdev]):
            assert math.isclose(fn(values), float(numbers[2*i+j]), abs_tol=1e-12)
stats = json.loads((base / "paired.json").read_text())
assert len(stats) == 4
for contrast, entries in stats.items():
    control = contrast.split("_vs_")[1].replace("DemRKGL", "B")
    assert len(entries) == 4
    for entry in entries:
        c = entry["cohort"]
        a, b = groups[c, "C"], groups[c, control]
        diff = statistics.mean(float(a[s]["macro_f1"]) - float(b[s]["macro_f1"]) for s in a)
        assert math.isclose(diff, entry["delta_macro_f1_point"], abs_tol=1e-12)
        print(f"{contrast:16} {c:5} {diff*100:+.3f} pp")
print("Verified 120 runs, 24 means and sample SDs for four metrics, 16 point contrasts.")
