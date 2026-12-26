"""Strict formal-run audit, fixed-label metrics, paired patient bootstrap and curves.

Reads saved predictions only; never loads a model or evaluates the test loader.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
COHORTS = ("NACC", "ADNI", "AIBL", "PPMI")
METHODS = ("PrimeKGL", "DemRKGL")
SEEDS = (11, 23, 37, 51, 67)
FIELDS = ("cohort", "method", "seed", "status", "epochs_completed", "test_accuracy", "test_macro_f1", "test_precision", "test_auc", "run_dir")

def prediction_metrics(frame, labels):
    columns = [f"prob_{i}" for i in labels]
    if not {"patient_id", "record_id", "y_true", "y_pred", *columns}.issubset(frame.columns):
        raise ValueError("Prediction columns missing, including fixed-order class probabilities")
    if frame.empty or frame["record_id"].duplicated().any():
        raise ValueError("Empty or duplicated prediction records")
    y = frame["y_true"].to_numpy(dtype=int)
    pred = frame["y_pred"].to_numpy(dtype=int)
    if not np.array_equal(frame["y_true"].to_numpy(dtype=float), y) or not np.array_equal(frame["y_pred"].to_numpy(dtype=float), pred):
        raise ValueError("Labels must be integral class IDs")
    probabilities = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Class probabilities do not sum to one")
    if not np.array_equal(pred, probabilities.argmax(axis=1)) or not set(y).issubset(labels):
        raise ValueError("Prediction/label class order invalid")
    if set(y) != set(labels):
        raise ValueError("AUC requires each fixed class in the held-out set")
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "precision": float(precision_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "auc": float(roc_auc_score(y, probabilities, labels=labels, multi_class="ovr", average="macro"))}

def read_predictions(path):
    return pd.read_csv(path, dtype={"patient_id": str, "record_id": str})

def audit_run(root, cohort, method, seed):
    folder = root / "runs" / cohort / method / f"seed_{seed}"
    if not (folder / "config.json").exists():
        if any(folder.glob("*")):
            raise ValueError(f"Unattributed run artifacts without config: {folder}")
        return None
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    expected = {"cohort": cohort, "method": method, "seed": seed, "epochs": 200}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Run config violates fixed design: {folder}")
    row = dict(zip(FIELDS, (cohort, method, seed, "INCOMPLETE", 0, "", "", "", "", folder.relative_to(root).as_posix())))
    required = ("metrics_epoch.csv", "predictions_val.csv", "predictions_test.csv", "model_last.pt", "metrics_final.json", "stdout.log")
    missing = [f for f in required if not (folder / f).is_file() or (folder / f).stat().st_size == 0]
    if missing:
        row["missing_artifacts"] = missing
        return row
    graph_folder = root / "graphs" / ("full_primekg" if method == "PrimeKGL" else f"refined/{cohort}")
    expected_assets = {"ENTITY_EMB_NPY": graph_folder / "PrimeKG-Embeddings.npy", "ENTITY2ID_FILE": graph_folder / "PrimeKG-Entity2ID.json", "PATIENT_QUERY_DICT": root / f"data/queries/{cohort}.json"}
    for name, expected_path in expected_assets.items():
        asset = config.get("assets", {}).get(name, {})
        if not asset.get("path") or Path(asset["path"]).resolve() != expected_path.resolve():
            raise ValueError(f"Arm/query asset source differs: {folder}: {name}")
        if hashlib.sha256(expected_path.read_bytes()).hexdigest() != asset.get("sha256"):
            raise ValueError(f"Graph/query asset changed since training: {folder}: {name}")
    curves = pd.read_csv(folder / "metrics_epoch.csv")
    curve_columns = ["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "val_macro_f1", "val_auc"]
    if not set(curve_columns).issubset(curves.columns) or not np.array_equal(curves["epoch"], np.arange(1, 201)):
        raise ValueError(f"Epoch history must contain exactly 1..200: {folder}")
    if not np.isfinite(curves[curve_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite validation history: {folder}")
    split_path = root / "data/splits" / f"{cohort}_split.json"
    if config.get("split_sha256") != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError(f"Frozen split checksum changed: {folder}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("split_unit") != "patient":
        raise ValueError("Split unit must be patient")
    sets = [set(split[f"{s}_patients"]) for s in ("train", "val", "test")]
    if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Patient overlap in frozen manifest")
    labels = list(range(4 if cohort == "PPMI" else 3))
    final = json.loads((folder / "metrics_final.json").read_text(encoding="utf-8"))
    for name in ("val", "test"):
        predictions = read_predictions(folder / f"predictions_{name}.csv")
        expected_records = [r for r in split["records"] if r["split"] == name.title()]
        identities = [(str(r["patient_id"]), str(r["record_id"]), int(r["label"])) for r in expected_records]
        actual = list(zip(predictions.patient_id, predictions.record_id, predictions.y_true.astype(int)))
        if actual != identities:
            raise ValueError(f"Prediction order/identity differs from frozen {name} manifest: {folder}")
        metrics = prediction_metrics(predictions, labels)
        if any(not np.isclose(metrics[k], final[name][k], atol=1e-10, rtol=1e-10) for k in metrics):
            raise ValueError(f"Saved {name} metrics differ from predictions: {folder}")
        if name == "test":
            row.update({f"test_{k}": v for k, v in metrics.items()})
    row.update(status="OK", epochs_completed=200)
    return row

def collect_runs(root):
    return [row for c in COHORTS for m in METHODS for s in SEEDS if (row := audit_run(root, c, m, s)) is not None]

def write_manifest(root, rows):
    with (root / "run_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    issues = [{k: row[k] for k in ("cohort", "method", "seed", "status", "missing_artifacts") if k in row} for row in rows if row["status"] != "OK"]
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs/manifest_audit.json").write_text(json.dumps({"attempted": len(rows), "complete": sum(r["status"] == "OK" for r in rows), "issues": issues}, indent=2) + "\n", encoding="utf-8")

def fixed_macro_f1(confusion):
    """Vectorized sklearn-compatible fixed-label macro F1 over final two axes."""
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-2) + confusion.sum(axis=-1)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0)
    return f1.mean(axis=-1)

def paired_patient_bootstrap(frames, labels, replicates=10000, random_seed=20261213):
    """Resample patients once per replicate, sharing draws across arms and seeds."""
    base = frames[(METHODS[0], SEEDS[0])]
    identity = base[["patient_id", "record_id", "y_true"]].to_records(index=False).tolist()
    patients = sorted(base.patient_id.unique())
    patient_index = {p: i for i, p in enumerate(patients)}
    counts = np.zeros((len(patients), len(METHODS), len(SEEDS), len(labels), len(labels)), dtype=np.int64)
    for a, method in enumerate(METHODS):
        for s, seed in enumerate(SEEDS):
            frame = frames[(method, seed)]
            if frame[["patient_id", "record_id", "y_true"]].to_records(index=False).tolist() != identity:
                raise ValueError("Paired prediction identity/order mismatch")
            indices = np.array([patient_index[p] for p in frame.patient_id])
            np.add.at(counts[:, a, s], (indices, frame.y_true.to_numpy(dtype=int), frame.y_pred.to_numpy(dtype=int)), 1)
    original = fixed_macro_f1(counts.sum(axis=0))
    seed_deltas = original[1] - original[0]
    rng = np.random.default_rng(random_seed)
    deltas = np.empty(replicates, dtype=float)
    probability = np.full(len(patients), 1 / len(patients))
    flattened = counts.reshape(len(patients), -1)
    for start in range(0, replicates, 256):
        stop = min(start + 256, replicates)
        weights = rng.multinomial(len(patients), probability, size=stop - start)
        sampled = (weights @ flattened).reshape(stop - start, len(METHODS), len(SEEDS), len(labels), len(labels))
        means = fixed_macro_f1(sampled).mean(axis=-1)
        deltas[start:stop] = means[:, 1] - means[:, 0]
    low, high = np.percentile(deltas, (2.5, 97.5))
    return {"delta_macro_f1_point": float(seed_deltas.mean()), "ci95_low": float(low), "ci95_high": float(high),
            "includes_zero": int(low <= 0 <= high), "seed_level_mean": float(seed_deltas.mean()), "seed_level_sd": float(seed_deltas.std(ddof=1))}

def curves_figure(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(4, 2, figsize=(12, 15), constrained_layout=True)
    colors = {"PrimeKGL": "#235789", "DemRKGL": "#d1495b"}
    x = np.arange(1, 201)
    for i, cohort in enumerate(COHORTS):
        for j, metric in enumerate(("loss", "accuracy")):
            ax = axes[i, j]
            for method in METHODS:
                histories = [pd.read_csv(root / f"runs/{cohort}/{method}/seed_{seed}/metrics_epoch.csv") for seed in SEEDS]
                for split, style in (("train", "--"), ("val", "-")):
                    values = np.array([h[f"{split}_{metric}"].to_numpy() for h in histories])
                    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                    ax.plot(x, mean, color=colors[method], linestyle=style, label=f"{method} {split}")
                    ax.fill_between(x, mean - sd, mean + sd, color=colors[method], alpha=.10)
            ax.set(title=f"{cohort} {metric.title()}", xlabel="Epoch", ylabel=metric.title())
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / "training_curves_4cohorts.png", dpi=180)
    plt.close(figure)
    (folder / "training_curves_4cohorts.caption.txt").write_text("Curves show validation behavior; test is evaluated only at epoch 200. Lines show five-seed mean; bands show sample SD; solid validation, dashed train.\n", encoding="utf-8")

def coverage_ci_figure(root, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    refinement = pd.read_csv(root / "analysis/refinement_stats.csv").set_index("cohort")
    if set(refinement.index) != set(COHORTS) or len(refinement) != 4:
        raise ValueError("Four unique real refinement audit rows are required")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    retention = refinement.loc[list(COHORTS), "edge_retention_pct"].to_numpy(dtype=float)
    coverage = refinement.loc[list(COHORTS), "query_coverage_pct"].to_numpy(dtype=float)
    if not np.isfinite(retention).all() or not np.isfinite(coverage).all():
        raise ValueError("Graph retention and aggregate requested-entity coverage must be finite")
    axes[0].bar(np.arange(4), retention, color="#235789")
    axes[0].set(xticks=np.arange(4), xticklabels=COHORTS, ylabel="Edge retention (%)", title="Graph refinement")
    axes[0].set_ylim(0, max(float(retention.max()) * 1.4, .01))
    for i, (r, c) in enumerate(zip(retention, coverage)):
        axes[0].text(i, r, f"{r:.4g}%\ncoverage {c:.4g}%", ha="center", va="bottom", fontsize=8)
    points = np.array([r["delta_macro_f1_point"] for r in paired]) * 100
    low = np.array([r["ci95_low"] for r in paired]) * 100
    high = np.array([r["ci95_high"] for r in paired]) * 100
    # Draw endpoints directly: percentile CIs need not contain the point estimate.
    for i, (p, lo, hi) in enumerate(zip(points, low, high)):
        axes[1].plot([lo, hi], [i, i], color="#d1495b", linewidth=2)
        axes[1].plot(p, i, "o", color="#d1495b")
    axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
    axes[1].set(yticks=np.arange(4), yticklabels=COHORTS, xlabel="DemRKGL - PrimeKGL Macro-F1 (percentage points)", title="Patient-paired 95% percentile CI")
    axes[1].invert_yaxis()
    figure.savefig(root / "figures/coverage_ci_plot.png", dpi=180)
    plt.close(figure)

def analyze(root, rows):
    if len(rows) != 40 or any(r["status"] != "OK" for r in rows):
        raise ValueError("Analysis requires exactly 40 complete OK runs; incomplete seeds cannot be averaged")
    summary = []
    paired = []
    for cohort in COHORTS:
        config_keys = ("learning_rate", "weight_decay", "cnn_seed", "class_labels", "classifier_path")
        configurations = [json.loads((root / f"runs/{cohort}/{method}/seed_{seed}/config.json").read_text(encoding="utf-8")) for method in METHODS for seed in SEEDS]
        baseline = configurations[0]
        if any(key not in baseline for key in config_keys):
            raise ValueError(f"Incomplete controlled-comparison configuration: {cohort}")
        if baseline["cnn_seed"] != 2026 or baseline["class_labels"] != list(range(4 if cohort == "PPMI" else 3)):
            raise ValueError(f"Fixed encoder seed or label order changed: {cohort}")
        if any(any(config.get(key) != baseline[key] for key in config_keys) for config in configurations):
            raise ValueError(f"Non-graph experimental settings differ across arms/seeds: {cohort}")
        frames = {(method, seed): read_predictions(root / f"runs/{cohort}/{method}/seed_{seed}/predictions_test.csv") for method in METHODS for seed in SEEDS}
        for method in METHODS:
            group = [r for r in rows if r["cohort"] == cohort and r["method"] == method]
            row = {"cohort": cohort, "method": method}
            for metric in ("accuracy", "macro_f1", "precision", "auc"):
                values = np.array([r[f"test_{metric}"] for r in group])
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_sd"] = float(values.std(ddof=1))
            row["n_seeds"] = 5
            summary.append(row)
        paired.append({"cohort": cohort, **paired_patient_bootstrap(frames, list(range(4 if cohort == "PPMI" else 3)))})
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "metrics_test_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_stats.csv", index=False)
    (output / "statistics_config.json").write_text(json.dumps({"bootstrap_unit": "patient", "replicates": 10000, "ci": "percentile 2.5/97.5", "rng_seed": 20261213, "seed_aggregation": "mean of fixed-label per-seed Macro-F1, then DemRKGL minus PrimeKGL", "ppmi": "all records of each resampled patient included", "sd_ddof": 1, "model_evaluation": "none; saved predictions only"}, indent=2) + "\n", encoding="utf-8")
    curves_figure(root)
    coverage_ci_figure(root, paired)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Only with --manifest-only; preserve incomplete attempted runs")
    args = parser.parse_args()
    if args.allow_incomplete and not args.manifest_only:
        parser.error("--allow-incomplete is only valid with --manifest-only")
    rows = collect_runs(args.root)
    write_manifest(args.root, rows)
    complete = len(rows) == 40 and all(r["status"] == "OK" for r in rows)
    if not complete and not args.allow_incomplete:
        raise SystemExit(f"BLOCKED: {sum(r['status'] == 'OK' for r in rows)}/40 complete; see logs/manifest_audit.json")
    if not args.manifest_only:
        analyze(args.root, rows)
    print(json.dumps({"complete_runs": sum(r["status"] == "OK" for r in rows), "attempted_runs": len(rows), "analysis_written": not args.manifest_only}))

if __name__ == "__main__":
    main()
