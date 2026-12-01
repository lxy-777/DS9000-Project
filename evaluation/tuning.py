# a quick tuning check. Aurora's toolkit has a heatmap function for
# exactly this and the group timeline mentioned a tuning step, but the
# main evaluation ran everything untuned. this script checks whether
# that actually cost us anything, on the exact same folds and features
# as evaluation.py. it changes nothing about the headline results, it
# just answers the question

import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "deceptive-opinion.csv"
OUT = HERE

RANDOM_STATE = 9000
N_SPLITS = 5

C_VALUES = [0.01, 0.1, 1, 10, 100]
PENALTIES = ["l1", "l2"]


# ---------------------------------------------------------------------------
# data prep, same copies as the other scripts so the folds match
# ---------------------------------------------------------------------------


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "deceptive", "hotel"]).copy()
    df["review_text"] = df["text"].apply(clean_text)
    df = df[df["review_text"].str.len() > 0].copy()
    df["label"] = df["deceptive"].map({"truthful": 0, "deceptive": 1}).astype(int)
    return df.reset_index(drop=True)


def get_folds(df):
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    return list(cv.split(df["review_text"], df["label"], groups=df["hotel"]))


def fold_features(df, train_idx, val_idx):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(df.iloc[train_idx]["review_text"])
    X_val = vectorizer.transform(df.iloc[val_idx]["review_text"])
    y_train = df.iloc[train_idx]["label"].to_numpy()
    y_val = df.iloc[val_idx]["label"].to_numpy()
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# the grid itself. plain loops on purpose, a GridSearchCV would hide
# which folds each score came from and I want the per fold numbers
# ---------------------------------------------------------------------------


def score_setting(make_model, df, folds):
    # one F1 per fold, then mean and SD across the five
    scores = []
    for train_idx, val_idx in folds:
        X_train, X_val, y_train, y_val = fold_features(df, train_idx, val_idx)
        model = make_model()
        model.fit(X_train, y_train)
        scores.append(f1_score(y_val, model.predict(X_val), zero_division=0))
    return float(np.mean(scores)), float(np.std(scores, ddof=1))


def run_grid(df, folds):
    rows = []

    for penalty in PENALTIES:
        for c in C_VALUES:
            # saga because it is the solver that handles both l1 and l2,
            # so the two penalties get a fair comparison
            mean_f1, sd_f1 = score_setting(
                lambda c=c, penalty=penalty: LogisticRegression(
                    C=c,
                    penalty=penalty,
                    solver="saga",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
                df,
                folds,
            )
            rows.append(
                {
                    "model": "LR",
                    "hyperparameters": f"C={c}, penalty={penalty}",
                    "C": c,
                    "penalty": penalty,
                    "mean_f1": mean_f1,
                    "sd_f1": sd_f1,
                }
            )
            print(f"LR C={c} penalty={penalty}: mean F1 {mean_f1:.4f}")

    for c in C_VALUES:
        mean_f1, sd_f1 = score_setting(
            lambda c=c: LinearSVC(C=c, max_iter=5000, random_state=RANDOM_STATE),
            df,
            folds,
        )
        rows.append(
            {
                "model": "SVM",
                "hyperparameters": f"C={c}",
                "C": c,
                "penalty": "",
                "mean_f1": mean_f1,
                "sd_f1": sd_f1,
            }
        )
        print(f"SVM C={c}: mean F1 {mean_f1:.4f}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# heatmaps in the same spirit as Aurora's toolkit one: grid of cells,
# the actual score written inside each cell so it reads at a glance
# ---------------------------------------------------------------------------


def draw_heatmap(grid, row_labels, col_labels, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(grid, cmap="Blues")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.3f}",
                ha="center",
                va="center",
                color="white" if grid[i, j] > grid.max() - 0.05 else "black",
            )
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel("C")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Mean F1")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def chart_heatmaps(results):
    lr = results[results["model"] == "LR"]
    lr_grid = np.array(
        [
            [
                lr[(lr["penalty"] == p) & (lr["C"] == c)]["mean_f1"].iloc[0]
                for c in C_VALUES
            ]
            for p in PENALTIES
        ]
    )
    draw_heatmap(
        lr_grid,
        PENALTIES,
        [str(c) for c in C_VALUES],
        "Logistic Regression: Mean F1 by C and Penalty",
        OUT / "tuning_heatmap_lr.png",
    )

    svm = results[results["model"] == "SVM"].sort_values("C")
    svm_grid = svm["mean_f1"].to_numpy().reshape(1, -1)
    draw_heatmap(
        svm_grid,
        ["LinearSVC"],
        [str(c) for c in C_VALUES],
        "Linear SVM: Mean F1 by C",
        OUT / "tuning_heatmap_svm.png",
    )


def main():
    df = load_data()
    print(f"loaded {len(df)} reviews from {df['hotel'].nunique()} hotels")

    folds = get_folds(df)
    results = run_grid(df, folds)

    results[["model", "hyperparameters", "mean_f1", "sd_f1"]].to_csv(
        OUT / "tuning_results.csv", index=False
    )
    chart_heatmaps(results)

    print("\nbest setting per model:")
    for model in ["LR", "SVM"]:
        best = results[results["model"] == model].loc[
            results[results["model"] == model]["mean_f1"].idxmax()
        ]
        print(f"{model}: {best['hyperparameters']} at mean F1 {best['mean_f1']:.4f}")
    print("\nsaved tuning_results.csv and both heatmaps to", OUT)


if __name__ == "__main__":
    main()
