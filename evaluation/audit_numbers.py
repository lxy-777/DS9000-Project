# quick audit script: recompute every number we published from the raw
# prediction files and print them next to what the saved tables say.
# if a number in RESULTS.md or the report came from anywhere else, this
# is where we find out.

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
FILES = {
    "LR": "lr_predictions.csv",
    "SVM": "svm_predictions.csv",
    "MLP": "mlp_predictions.csv",
}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def score_block(d):
    # same five metrics, same order, everywhere in the project
    return {
        "accuracy": accuracy_score(d["y_true"], d["y_pred"]),
        "precision": precision_score(d["y_true"], d["y_pred"], zero_division=0),
        "recall": recall_score(d["y_true"], d["y_pred"], zero_division=0),
        "f1": f1_score(d["y_true"], d["y_pred"], zero_division=0),
        "roc_auc": roc_auc_score(d["y_true"], d["y_score"]),
    }


def fmt(x):
    return f"{x:.3f}"


def main():
    problems = []

    # first, are the prediction files even shaped the way we claimed?
    frames = {}
    for model, name in FILES.items():
        df = pd.read_csv(HERE / name)
        frames[model] = df
        print(f"{model}: {len(df)} rows, columns {list(df.columns)}")
        if list(df.columns) != [
            "model",
            "fold",
            "polarity",
            "y_true",
            "y_pred",
            "y_score",
        ]:
            problems.append(f"{model}: unexpected columns {list(df.columns)}")
        if len(df) != 1600:
            problems.append(f"{model}: {len(df)} rows, expected 1600")
        per_fold = df.groupby("fold").size().to_dict()
        print(f"   rows per fold: {per_fold}")
        if any(v != 320 for v in per_fold.values()) or len(per_fold) != 5:
            problems.append(f"{model}: fold sizes are {per_fold}, expected 5 x 320")
        if set(df["model"]) != {model}:
            problems.append(f"{model}: model column holds {set(df['model'])}")
        pol = df.groupby("polarity").size().to_dict()
        print(f"   rows per polarity: {pol}")
        if pol != {"negative": 800, "positive": 800}:
            problems.append(f"{model}: polarity counts are {pol}")
        lab = df.groupby("y_true").size().to_dict()
        print(f"   rows per label: {lab}")

    # pooled metrics, one row per model
    pooled = pd.DataFrame({m: score_block(d) for m, d in frames.items()}).T
    print("\npooled, full precision:")
    print(pooled.to_string())
    print("\npooled, as printed (3 decimals):")
    for model in FILES:
        row = pooled.loc[model]
        print(f"{model}: " + " | ".join(fmt(row[m]) for m in METRICS))

    # per fold metrics, then mean and sd across folds
    fold_rows = []
    for model, d in frames.items():
        for fold, g in d.groupby("fold"):
            r = score_block(g)
            r["model"] = model
            r["fold"] = fold
            fold_rows.append(r)
    by_fold = pd.DataFrame(fold_rows)
    print("\nper fold means and sds, as printed (3 decimals):")
    for model in FILES:
        sub = by_fold[by_fold["model"] == model]
        cells = []
        for m in METRICS:
            cells.append(f"{m} {fmt(sub[m].mean())} ({fmt(sub[m].std())})")
        print(f"{model}: " + " | ".join(cells))

    # check the per fold numbers against the saved csv, full precision
    saved_fold = pd.read_csv(HERE / "metrics_by_fold.csv")
    merged = by_fold.merge(
        saved_fold, on=["model", "fold"], suffixes=("_mine", "_saved")
    )
    if len(merged) != 15:
        problems.append(f"metrics_by_fold merge gave {len(merged)} rows, expected 15")
    for m in METRICS:
        diff = (merged[f"{m}_mine"] - merged[f"{m}_saved"]).abs().max()
        print(f"metrics_by_fold {m}: max abs diff vs saved csv = {diff:.3e}")
        if diff > 1e-9:
            problems.append(f"metrics_by_fold {m} differs from saved csv by {diff}")

    # per polarity metrics
    pol_rows = []
    for model, d in frames.items():
        for polarity, g in d.groupby("polarity"):
            r = score_block(g)
            r["model"] = model
            r["polarity"] = polarity
            r["n"] = len(g)
            pol_rows.append(r)
    by_pol = pd.DataFrame(pol_rows)
    print("\nper polarity, as printed (3 decimals), accuracy precision recall f1:")
    for _, r in by_pol.iterrows():
        print(
            f"{r['model']} {r['polarity']} n={int(r['n'])}: "
            + " | ".join(fmt(r[m]) for m in ["accuracy", "precision", "recall", "f1"])
            + f" | roc_auc {fmt(r['roc_auc'])}"
        )

    saved_pol = pd.read_csv(HERE / "metrics_by_polarity.csv")
    merged_pol = by_pol.merge(
        saved_pol, on=["model", "polarity"], suffixes=("_mine", "_saved")
    )
    if len(merged_pol) != 6:
        problems.append(f"metrics_by_polarity merge gave {len(merged_pol)} rows")
    for m in METRICS + ["n"]:
        diff = (merged_pol[f"{m}_mine"] - merged_pol[f"{m}_saved"]).abs().max()
        print(f"metrics_by_polarity {m}: max abs diff vs saved csv = {diff:.3e}")
        if diff > 1e-9:
            problems.append(f"metrics_by_polarity {m} differs from saved csv by {diff}")

    # confusion counts, because the report quotes these in plain words
    print("\nconfusion counts (rows are true 0 then 1, cols are pred 0 then 1):")
    for model, d in frames.items():
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1])
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        print(
            f"{model}: truthful correct {tn}, deceptive correct {tp}, "
            f"false positives {fp}, false negatives {fn}"
        )

    # is all_predictions.csv just the three files stacked?
    allp = pd.read_csv(HERE / "all_predictions.csv")
    stacked = pd.concat(frames.values(), ignore_index=True)
    same = len(allp) == len(stacked) and allp.reset_index(drop=True).equals(
        stacked.reset_index(drop=True)
    )
    print(f"\nall_predictions.csv matches the three files stacked: {same}")
    if not same:
        problems.append("all_predictions.csv does not match the stacked files")

    print("\nproblems found:", problems if problems else "none")


if __name__ == "__main__":
    main()
