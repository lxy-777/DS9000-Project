# my part of the project: the model evaluation and comparison
# basically I take the three models (LR, SVM, MLP), run them all on the
# exact same folds Carissa set up, and line the results up side by side
# so we can actually compare them fairly

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # so the charts save to files instead of popping up
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix)

# where things live. the data sits in the repo's data folder, one level up
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "deceptive-opinion.csv"
OUT = HERE  # all my outputs land next to this script

RANDOM_STATE = 9000  # same seed Carissa used, so my folds match hers
N_SPLITS = 5


# ---------------------------------------------------------------------------
# getting the data ready, same cleaning Carissa did in her preprocessing
# ---------------------------------------------------------------------------

def clean_text(text):
    # her cleaning is simple: lowercase everything and tidy up the spacing
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "deceptive", "hotel"]).copy()
    df["review_text"] = df["text"].apply(clean_text)
    df = df[df["review_text"].str.len() > 0].copy()
    # 0 means truthful, 1 means deceptive, same encoding as the rest of the group
    df["label"] = df["deceptive"].map({"truthful": 0, "deceptive": 1}).astype(int)
    return df.reset_index(drop=True)


def get_folds(df):
    # hotel-grouped folds, so a hotel never shows up in both train and test.
    # this is the split from the proposal and from Carissa's code, seed included
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                              random_state=RANDOM_STATE)
    return list(cv.split(df["review_text"], df["label"], groups=df["hotel"]))


def fold_features(df, train_idx, val_idx):
    # TF-IDF gets fit on the training reviews only, otherwise the test
    # reviews would leak into the features and inflate our scores
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                 sublinear_tf=True)
    X_train = vectorizer.fit_transform(df.iloc[train_idx]["review_text"])
    X_val = vectorizer.transform(df.iloc[val_idx]["review_text"])
    y_train = df.iloc[train_idx]["label"].to_numpy()
    y_val = df.iloc[val_idx]["label"].to_numpy()
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# the three models. one function each so the loop below stays readable
# ---------------------------------------------------------------------------

def make_lr():
    # plain logistic regression, nothing fancy, it is our baseline really
    return LogisticRegression(max_iter=1000)


def make_svm():
    # linear SVM. it has no predict_proba, so later I use decision_function
    # for the score column, which Aurora's toolkit is fine with
    return LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE)


def make_mlp():
    # same setup Shachi used in her notebook, so this run is comparable to hers
    return MLPClassifier(hidden_layer_sizes=(150,), activation="relu",
                         solver="adam", alpha=0.0001, batch_size=32,
                         learning_rate_init=0.001, max_iter=300,
                         early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=15, random_state=RANDOM_STATE)


MODELS = {"LR": make_lr, "SVM": make_svm, "MLP": make_mlp}


def run_all_models(df, folds):
    # this is the big loop. every model sees the same folds and the same
    # TF-IDF features, and I save one row per test review, in the exact
    # format Aurora's evaluation toolkit expects
    rows = {name: [] for name in MODELS}

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train, X_val, y_train, y_val = fold_features(df, train_idx, val_idx)
        polarity = df.iloc[val_idx]["polarity"].to_numpy()

        for name, make in MODELS.items():
            model = make()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            if name == "SVM":
                y_score = model.decision_function(X_val)
            else:
                y_score = model.predict_proba(X_val)[:, 1]

            rows[name].append(pd.DataFrame({
                "model": name,
                "fold": fold_id,
                "polarity": polarity,
                "y_true": y_val,
                "y_pred": y_pred,
                "y_score": y_score,
            }))
        print(f"fold {fold_id} done")

    return {name: pd.concat(parts, ignore_index=True)
            for name, parts in rows.items()}


# ---------------------------------------------------------------------------
# scoring. per fold first, then pooled together, then split by polarity
# ---------------------------------------------------------------------------

def score_block(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def metrics_by_fold(predictions):
    out = []
    for (model, fold), d in predictions.groupby(["model", "fold"], sort=False):
        s = score_block(d["y_true"], d["y_pred"], d["y_score"])
        s.update({"model": model, "fold": fold})
        out.append(s)
    return pd.DataFrame(out)


def metrics_pooled(predictions):
    out = {}
    for model, d in predictions.groupby("model", sort=False):
        out[model] = score_block(d["y_true"], d["y_pred"], d["y_score"])
    return pd.DataFrame(out).T


def metrics_by_polarity(predictions):
    out = []
    for (model, polarity), d in predictions.groupby(["model", "polarity"],
                                                    sort=False):
        s = score_block(d["y_true"], d["y_pred"], d["y_score"])
        s.update({"model": model, "polarity": polarity, "n": len(d)})
        out.append(s)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# charts. these mirror the ones in Aurora's toolkit, I just save them to
# files instead of showing them, so we can drop them into the report
# ---------------------------------------------------------------------------

def chart_roc(predictions, path):
    plt.figure(figsize=(7, 6))
    for model, d in predictions.groupby("model", sort=False):
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"])
        auc = roc_auc_score(d["y_true"], d["y_score"])
        plt.plot(fpr, tpr, label=f"{model} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
             label="Random classifier")
    plt.title("Receiver Operating Characteristic")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def chart_confusion_matrices(predictions, out_dir):
    # one per model, pooled across all five folds
    for model, d in predictions.groupby("model", sort=False):
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Truthful", "Deceptive"])
        ax.set_yticks([0, 1], ["Truthful", "Deceptive"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{model} Confusion Matrix")
        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_matrix_{model.lower()}.png", dpi=300)
        plt.close(fig)


def chart_cv_performance(by_fold, path):
    # dots are the individual folds, the diamond is the mean, bar is one SD.
    # same idea as the toolkit's cross-validation chart
    metrics = ["accuracy", "precision", "recall", "f1"]
    titles = ["Accuracy", "Precision", "Recall", "F1-score"]
    models = list(by_fold["model"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, model in enumerate(models):
            values = by_fold.loc[by_fold["model"] == model, metric]
            mean, sd = values.mean(), values.std()
            ax.scatter(values, np.full(len(values), i))
            ax.errorbar(mean, i, xerr=sd, fmt="D", color="black")
            ax.text(1.02, i, f"{mean:.3f} +/- {sd:.3f}", va="center")
        ax.set_title(title)
        ax.set_xlim(0, 1.35)
        ax.set_yticks(range(len(models)), models)
        ax.set_xlabel("Classification Score")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def chart_f1_by_polarity(predictions, path):
    # F1 for positive vs negative reviews, averaged over folds.
    # Aurora's toolkit has a chart like this and I wanted the same view
    per_fold = []
    for (model, fold, polarity), d in predictions.groupby(
            ["model", "fold", "polarity"], sort=False):
        per_fold.append({"model": model, "polarity": polarity,
                         "f1": f1_score(d["y_true"], d["y_pred"],
                                        zero_division=0)})
    per_fold = pd.DataFrame(per_fold)
    summary = per_fold.groupby(["model", "polarity"])["f1"].agg(
        ["mean", "std"]).reset_index()

    models = list(summary["model"].unique())
    polarities = list(summary["polarity"].unique())
    x = np.arange(len(models))
    width = 0.8 / len(polarities)
    fig, ax = plt.subplots(figsize=(7, 6))
    for k, polarity in enumerate(polarities):
        sub = summary[summary["polarity"] == polarity].set_index("model")
        means = [sub.loc[m, "mean"] for m in models]
        sds = [sub.loc[m, "std"] for m in models]
        bars = ax.bar(x + k * width, means, width, yerr=sds,
                      label=polarity, capsize=3)
        ax.bar_label(bars, fmt="%.3f")
    ax.set_xticks(x + width * (len(polarities) - 1) / 2, models)
    ax.set_title("Classification Performance by Sentiment")
    ax.set_xlabel("Model")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# writing up the summary file with the real numbers filled in
# ---------------------------------------------------------------------------

def fmt(x):
    return f"{x:.3f}"


def write_results(pooled, by_fold, by_polarity, path):
    means = by_fold.groupby("model")[["accuracy", "precision", "recall",
                                      "f1", "roc_auc"]].mean()
    sds = by_fold.groupby("model")[["accuracy", "precision", "recall",
                                    "f1", "roc_auc"]].std()

    lines = []
    lines.append("# DS9000 model evaluation and comparison")
    lines.append("")
    lines.append("My job on this project was the evaluation side: run all "
                 "three models on the same folds, score them the same way, "
                 "and compare. Everything below comes out of evaluation.py, "
                 "which reruns the whole thing end to end.")
    lines.append("")
    lines.append("## How the comparison was set up")
    lines.append("")
    lines.append("- Same data prep for everyone: lowercase, tidy spacing, "
                 "labels set to 0 for truthful and 1 for deceptive. This "
                 "matches Carissa's preprocessing.")
    lines.append("- Same folds for everyone: 5-fold cross-validation grouped "
                 "by hotel (StratifiedGroupKFold, seed 9000), so a hotel "
                 "never appears in both the training and test parts of a "
                 "fold. These are Carissa's fold settings, seed included.")
    lines.append("- Same features for everyone: TF-IDF with unigrams and "
                 "bigrams, min_df 2, max_df 0.95, sublinear_tf, refit on "
                 "the training reviews of each fold only. Negation words "
                 "stay in, since dropping words like not and never would "
                 "change what a review means.")
    lines.append("- Models: Logistic Regression (max_iter 1000), Linear SVM "
                 "(LinearSVC, C 1.0, scores from decision_function), and "
                 "an MLP with one hidden layer of 150 units, relu, adam, "
                 "alpha 0.0001, batch size 32, up to 300 iterations with "
                 "early stopping. The MLP settings are the ones from "
                 "Shachi's notebook.")
    lines.append("- Every test review gets one prediction row per model "
                 "(model, fold, polarity, y_true, y_pred, y_score), which "
                 "is the format Aurora's evaluation toolkit takes.")
    lines.append("")
    lines.append("## Headline numbers")
    lines.append("")
    lines.append("Pooled across all five folds (each of the 1600 reviews is "
                 "predicted exactly once):")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Recall | F1 | ROC AUC |")
    lines.append("|---|---|---|---|---|---|")
    for model in ["LR", "SVM", "MLP"]:
        r = pooled.loc[model]
        lines.append(f"| {model} | {fmt(r['accuracy'])} | "
                     f"{fmt(r['precision'])} | {fmt(r['recall'])} | "
                     f"{fmt(r['f1'])} | {fmt(r['roc_auc'])} |")
    lines.append("")
    lines.append("Mean across folds, with the standard deviation in "
                 "brackets:")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Recall | F1 | ROC AUC |")
    lines.append("|---|---|---|---|---|---|")
    for model in ["LR", "SVM", "MLP"]:
        m, s = means.loc[model], sds.loc[model]
        lines.append(f"| {model} | {fmt(m['accuracy'])} ({fmt(s['accuracy'])})"
                     f" | {fmt(m['precision'])} ({fmt(s['precision'])})"
                     f" | {fmt(m['recall'])} ({fmt(s['recall'])})"
                     f" | {fmt(m['f1'])} ({fmt(s['f1'])})"
                     f" | {fmt(m['roc_auc'])} ({fmt(s['roc_auc'])}) |")
    lines.append("")

    # who won what, straight from the pooled table
    lines.append("## Who did best on what")
    lines.append("")
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        best = pooled[metric].idxmax()
        lines.append(f"- {metric}: {best} at {fmt(pooled.loc[best, metric])}")
    lines.append("")

    # the MLP question, answered with the actual gaps
    mlp = pooled.loc["MLP"]
    best_linear_name = max(["LR", "SVM"], key=lambda m: pooled.loc[m, "f1"])
    best_linear = pooled.loc[best_linear_name]
    f1_gap = mlp["f1"] - best_linear["f1"]
    acc_gap = mlp["accuracy"] - best_linear["accuracy"]
    lines.append("## Did the MLP's extra complexity pay off?")
    lines.append("")
    if f1_gap > 0.005:
        verdict = (f"yes, a bit. The MLP has the higher pooled F1, "
                   f"{fmt(mlp['f1'])} against {fmt(best_linear['f1'])} for "
                   f"{best_linear_name}, a gap of about {f1_gap:.3f}, and "
                   f"its accuracy is {fmt(mlp['accuracy'])} against "
                   f"{fmt(best_linear['accuracy'])}.")
    elif f1_gap < -0.005:
        verdict = (f"not in this run. The MLP's pooled F1 is "
                   f"{fmt(mlp['f1'])}, below {best_linear_name} at "
                   f"{fmt(best_linear['f1'])}, and its accuracy is "
                   f"{fmt(mlp['accuracy'])} against "
                   f"{fmt(best_linear['accuracy'])}. The simpler model did "
                   f"the same job or better here.")
    else:
        verdict = (f"basically no. The MLP's pooled F1 is {fmt(mlp['f1'])} "
                   f"and {best_linear_name} sits at "
                   f"{fmt(best_linear['f1'])}, so they are within half a "
                   f"point of each other, and accuracy tells the same story "
                   f"({fmt(mlp['accuracy'])} vs "
                   f"{fmt(best_linear['accuracy'])}). On TF-IDF features the "
                   f"classes look close to linearly separable, so the "
                   f"nonlinear model has little extra structure to find, "
                   f"while costing much longer training time.")
    lines.append(verdict)
    lines.append("")

    # polarity split
    lines.append("## Positive vs negative reviews")
    lines.append("")
    lines.append("| Model | Polarity | n | Accuracy | Precision | Recall "
                 "| F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in by_polarity.iterrows():
        lines.append(f"| {r['model']} | {r['polarity']} | {int(r['n'])} | "
                     f"{fmt(r['accuracy'])} | {fmt(r['precision'])} | "
                     f"{fmt(r['recall'])} | {fmt(r['f1'])} |")
    lines.append("")
    pol = by_polarity.set_index(["model", "polarity"])["f1"]
    gaps = {m: pol[(m, "positive")] - pol[(m, "negative")]
            for m in ["LR", "SVM", "MLP"]}
    biggest = max(gaps, key=lambda m: abs(gaps[m]))
    if abs(gaps[biggest]) >= 0.02:
        direction = "positive" if gaps[biggest] > 0 else "negative"
        lines.append(f"The clearest split is {biggest}: its F1 on "
                     f"{direction} reviews is higher by about "
                     f"{abs(gaps[biggest]):.3f}. The full table above has "
                     f"the rest of the detail.")
    else:
        lines.append("No model shows a big positive versus negative gap. "
                     "Every model's F1 stays within about 0.02 between the "
                     "two polarities, so detection looks fairly even across "
                     "sentiment in this corpus.")
    lines.append("")

    lines.append("## Charts")
    lines.append("")
    lines.append("- roc_curves.png: ROC curves for the three models")
    lines.append("- cv_performance.png: per fold scores with means, one "
                 "panel per metric")
    lines.append("- confusion_matrix_lr.png, confusion_matrix_svm.png, "
                 "confusion_matrix_mlp.png: one confusion matrix per model")
    lines.append("- f1_by_polarity.png: F1 on positive vs negative reviews")
    lines.append("")

    lines.append("## Limitations, being honest about them")
    lines.append("")
    lines.append("- The big one: the two classes were collected in "
                 "completely different ways. The deceptive reviews were "
                 "written by crowdsourced workers, and the truthful ones "
                 "were scraped from real review sites. So the models may "
                 "partly be learning the style of the source, not deception "
                 "itself, and these scores probably flatter what we would "
                 "get on reviews in the wild.")
    lines.append("- The corpus is balanced on purpose, 50 percent "
                 "deceptive. Real review streams are nowhere near that, "
                 "so precision in particular would drop in practice.")
    lines.append("- Only 20 hotels, all in Chicago, and the hotel-grouped "
                 "folds mean each test fold is a fresh set of hotels. That "
                 "is the honest way to do it, but scores vary more between "
                 "folds than they would with a random split.")
    lines.append("- Hyperparameters are sensible defaults plus Shachi's "
                 "MLP settings. Nobody tuned anything here, so this "
                 "compares the models as configured, not at their best.")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# main bit: run everything and save everything
# ---------------------------------------------------------------------------

def main():
    df = load_data()
    print(f"loaded {len(df)} reviews from {df['hotel'].nunique()} hotels")

    folds = get_folds(df)
    preds = run_all_models(df, folds)

    # one file per model, toolkit format, plus one combined file
    file_names = {"LR": "lr_predictions.csv", "SVM": "svm_predictions.csv",
                  "MLP": "mlp_predictions.csv"}
    for name, pred in preds.items():
        pred.to_csv(OUT / file_names[name], index=False)
    all_preds = pd.concat(preds.values(), ignore_index=True)
    all_preds.to_csv(OUT / "all_predictions.csv", index=False)

    by_fold = metrics_by_fold(all_preds)
    pooled = metrics_pooled(all_preds)
    by_polarity = metrics_by_polarity(all_preds)
    by_fold.to_csv(OUT / "metrics_by_fold.csv", index=False)
    by_polarity.to_csv(OUT / "metrics_by_polarity.csv", index=False)

    print("\npooled metrics:")
    print(pooled.round(3))

    chart_roc(all_preds, OUT / "roc_curves.png")
    chart_confusion_matrices(all_preds, OUT)
    chart_cv_performance(by_fold, OUT / "cv_performance.png")
    chart_f1_by_polarity(all_preds, OUT / "f1_by_polarity.png")

    write_results(pooled, by_fold, by_polarity, OUT / "RESULTS.md")
    print("\nsaved everything to", OUT)


if __name__ == "__main__":
    main()
