# the proposal promised training and validation curves for the MLP and
# the main evaluation never actually produced them, so this script
# fills that gap. same folds, same features, same MLP settings as
# evaluation.py, I just keep the per-epoch history this time

import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # charts go to files, same as the main script
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

# data sits one level up in the repo's data folder, outputs land here
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "deceptive-opinion.csv"
OUT = HERE

RANDOM_STATE = 9000  # Carissa's seed, so these folds match everyone's
N_SPLITS = 5


# ---------------------------------------------------------------------------
# data prep, copied from evaluation.py so this runs on its own and the
# folds and features come out identical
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
    # TF-IDF fit on the training reviews only, no leaking from the test side
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(df.iloc[train_idx]["review_text"])
    X_val = vectorizer.transform(df.iloc[val_idx]["review_text"])
    y_train = df.iloc[train_idx]["label"].to_numpy()
    y_val = df.iloc[val_idx]["label"].to_numpy()
    return X_train, X_val, y_train, y_val


def make_mlp():
    # copied from evaluation.py on purpose. this has to be the exact
    # model Shachi configured or the curves would not mean much
    return MLPClassifier(
        hidden_layer_sizes=(150,),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# run the MLP once per fold and hold on to the training history
# ---------------------------------------------------------------------------


def run_folds(df, folds):
    histories = []
    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train, _, y_train, _ = fold_features(df, train_idx, val_idx)
        model = make_mlp()
        model.fit(X_train, y_train)
        histories.append(
            {
                "fold": fold_id,
                "loss": list(model.loss_curve_),
                # sklearn only fills this in because early stopping is on,
                # it is the score on the little internal validation slice
                "val": list(model.validation_scores_),
            }
        )
        print(f"fold {fold_id} done, stopped after {len(model.loss_curve_)} epochs")
    return histories


def mean_over_epochs(curves, min_folds=3):
    # folds stop at different epochs because early stopping kicks in at
    # different times, so I only average an epoch if at least 3 folds
    # actually got that far. padding the short ones would invent data
    longest = max(len(c) for c in curves)
    means = []
    for epoch in range(longest):
        still_running = [c[epoch] for c in curves if len(c) > epoch]
        if len(still_running) < min_folds:
            break
        means.append(float(np.mean(still_running)))
    return np.array(means)


def chart_curves(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    panels = [
        ("loss", "Training Loss per Epoch", "Loss"),
        ("val", "Validation Score per Epoch", "Validation score"),
    ]
    for ax, (key, title, ylabel) in zip(axes, panels):
        curves = [h[key] for h in histories]
        for h in histories:
            epochs = range(1, len(h[key]) + 1)  # epoch counting starts at 1
            ax.plot(epochs, h[key], alpha=0.55, linewidth=1, label=f"Fold {h['fold']}")
        mean = mean_over_epochs(curves)
        ax.plot(
            range(1, len(mean) + 1),
            mean,
            color="black",
            linewidth=2.5,
            label="Mean (epochs with 3+ folds)",
        )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def summary_table(histories):
    rows = []
    for h in histories:
        val = np.array(h["val"])
        rows.append(
            {
                "fold": h["fold"],
                "epochs_run": len(h["loss"]),
                "final_training_loss": h["loss"][-1],
                "best_validation_score": val.max(),
                "epoch_of_best_validation": int(val.argmax()) + 1,
            }
        )
    return pd.DataFrame(rows)


def main():
    df = load_data()
    print(f"loaded {len(df)} reviews from {df['hotel'].nunique()} hotels")

    histories = run_folds(df, get_folds(df))

    chart_curves(histories, OUT / "mlp_learning_curves.png")
    table = summary_table(histories)
    table.to_csv(OUT / "mlp_learning_curves.csv", index=False)

    print("\nper fold summary:")
    print(table.round(4))
    print("\nsaved mlp_learning_curves.png and mlp_learning_curves.csv to", OUT)


if __name__ == "__main__":
    main()
