from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix

# Get the DS9000-Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# Allow imports from other project folders
sys.path.insert(0, str(PROJECT_ROOT))

# Add Carissa's code folder to Python's import path
sys.path.insert(0, str(PROJECT_ROOT / "code"))

# Import Carissa's preprocessing functions
from ds9000_project_update import (
    load_clean_data,
    get_folds,
    get_fold_features
)

# Aurora's evaluation function (src folder)
from src.evaluation_toolkit.evaluation_toolkit import evaluate_model


# 1. Train and evaluate an SVM on one fold
def evaluate_svm_fold(X_train, X_val, y_train, y_val):

    model = LinearSVC(C=1.0, random_state=9000)

    # Train the SVM
    model.fit(X_train, y_train)

    # Predict truthful (0) or deceptive (1)
    y_pred = model.predict(X_val)

    # Decision scores for ROC AUC
    y_score = model.decision_function(X_val)

    # Aurora's shared evaluation function
    results = evaluate_model(y_val, y_pred, y_score)

    return results, y_pred, y_score


# 2. Run the SVM on all five folds
def evaluate_all_folds(clean_df, folds):

    all_results = []
    all_predictions = []
    validation_indices = []

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):

        # Carissa's TF-IDF features
        X_train, X_val, y_train, y_val, vectorizer = get_fold_features(
            clean_df, train_idx, val_idx
        )

        # Train and evaluate this fold
        results, y_pred, y_score = evaluate_svm_fold(
            X_train, X_val, y_train, y_val
        )

        all_results.append(results)
        validation_indices.extend(val_idx)

        # Store predictions in Aurora's format
        fold_predictions = pd.DataFrame({
            "model": "SVM",
            "fold": fold_num,
            "polarity": clean_df.iloc[val_idx]["polarity"].to_numpy(),
            "y_true": y_val,
            "y_pred": y_pred,
            "y_score": y_score
        })

        all_predictions.append(fold_predictions)

        print(f"\nFold {fold_num}")
        for metric, score in results.items():
            print(f"{metric}: {score:.4f}")

    # Check that every review was validated exactly once
    assert len(validation_indices) == len(clean_df)
    assert len(set(validation_indices)) == len(clean_df)

    predictions_df = pd.concat(all_predictions, ignore_index=True)

    return all_results, predictions_df


# 3. Print final results
def summarize_results(all_results, predictions_df):

    print("\n========== SVM RESULTS ==========")

    print("\nMean scores across five folds:")

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:

        scores = [result[metric] for result in all_results]

        print(
            f"{metric}: {np.mean(scores):.4f} "
            f"+/- {np.std(scores, ddof=1):.4f}"
        )

    # Overall metrics across all validation predictions
    overall = evaluate_model(
        predictions_df["y_true"],
        predictions_df["y_pred"],
        predictions_df["y_score"]
    )

    print("\nOverall pooled results:")
    for metric, score in overall.items():
        print(f"{metric}: {score:.4f}")

    # Overall confusion matrix
    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            predictions_df["y_true"],
            predictions_df["y_pred"],
            labels=[0, 1]
        )
    )


# 4. Main program
if __name__ == "__main__":

    # Load the dataset using Carissa's function
    DATA_PATH = PROJECT_ROOT / "data" / "deceptive-opinion.csv"
    clean_df = load_clean_data(data_path=DATA_PATH)

    # Get Carissa's hotel-grouped five folds
    folds = get_folds(clean_df)

    # Train and evaluate SVM across all folds
    all_results, predictions_df = evaluate_all_folds(
        clean_df, folds
    )

    # Print evaluation summary
    summarize_results(all_results, predictions_df)

    # Save predictions for Karen's comparison
    OUTPUT_DIR = PROJECT_ROOT / "evaluation"
    OUTPUT_DIR.mkdir(exist_ok=True)

    predictions_df.to_csv(
        OUTPUT_DIR / "svm_predictions.csv",
        index=False
    )

    print("\nSVM predictions saved to evaluation/svm_predictions.csv")
