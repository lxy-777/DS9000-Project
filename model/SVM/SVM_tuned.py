
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

# Get the DS9000-Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Allow imports from other project folders
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "code"))

# Carissa's preprocessing functions
from ds9000_project_update import (
    load_clean_data,
    get_folds,
    get_fold_features
)


# 1. Train and evaluate SVM for one fold
def evaluate_svm_fold(X_train, X_val, y_train, y_val, C):

    model = LinearSVC(
        C=C,
        random_state=9000,
        max_iter=10000
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    return f1_score(y_val, y_pred)


# 2. Test different C values across the same five folds
def tune_svm(clean_df, folds):

    C_values = [0.01, 0.1, 1.0, 10.0, 100.0]

    all_results = []

    # Prepare Carissa's TF-IDF features once per fold
    fold_features = []

    for train_idx, val_idx in folds:
        features = get_fold_features(
            clean_df, train_idx, val_idx
        )
        fold_features.append(features)

    # Test each C on all five folds
    for C in C_values:

        fold_scores = []

        for X_train, X_val, y_train, y_val, vectorizer in fold_features:

            f1 = evaluate_svm_fold(
                X_train, X_val, y_train, y_val, C
            )

            fold_scores.append(f1)

        mean_f1 = np.mean(fold_scores)
        std_f1 = np.std(fold_scores, ddof=1)

        all_results.append({
            "C": C,
            "mean_f1": mean_f1,
            "std_f1": std_f1
        })

        print(
            f"C = {C:<6} | "
            f"Mean F1 = {mean_f1:.4f} | "
            f"Std = {std_f1:.4f}"
        )

    return pd.DataFrame(all_results)


# 3. Main program
if __name__ == "__main__":

    DATA_PATH = PROJECT_ROOT / "data" / "deceptive-opinion.csv"

    clean_df = load_clean_data(data_path=DATA_PATH)

    # Same five folds used by the other models
    folds = get_folds(clean_df)

    print("\n========== SVM HYPERPARAMETER TUNING ==========")

    results_df = tune_svm(clean_df, folds)

    # Find C with the highest mean F1-score
    best_row = results_df.loc[results_df["mean_f1"].idxmax()]

    print("\n========== BEST PARAMETERS ==========")
    print(f"Best C: {best_row['C']}")
    print(f"Best Mean F1: {best_row['mean_f1']:.4f}")

    # Save tuning results
    OUTPUT_DIR = PROJECT_ROOT / "evaluation"
    OUTPUT_DIR.mkdir(exist_ok=True)

    results_df.to_csv(
        OUTPUT_DIR / "svm_tuning_results.csv",
        index=False
    )

    print("\nResults saved to evaluation/svm_tuning_results.csv")
