#https://colab.research.google.com/drive/1edf2YZkUoXYbuIisHV8hPyU8ucl_yGxz?usp=sharing
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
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
    get_fold_features,
    RANDOM_STATE
)

# Aurora's evaluation toolkit (src folder)
from src.evaluation_toolkit.evaluation_toolkit import *


# 1. Build the MLP 
def make_mlp(hidden_layer_sizes=(150,), alpha=0.0001):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,  # One hidden layer with 150 neurons
        activation="relu",
        solver="adam",
        alpha=alpha,                            # L2 regularization
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE
    )


# 2. Train and evaluate an MLP on one fold
def evaluate_mlp_fold(X_train, X_val, y_train, y_val):

    model = make_mlp()

    # Train the neural network
    model.fit(X_train, y_train)

    # Predict truthful (0) or deceptive (1)
    y_pred = model.predict(X_val)

    # Probability of being deceptive (class 1), for ROC AUC
    y_score = model.predict_proba(X_val)[:, 1]

    # Aurora's shared evaluation function
    results = evaluate_model(y_val, y_pred, y_score)

    return results, y_pred, y_score


# 3. Run the MLP on all five folds
def evaluate_all_folds(clean_df, folds):

    all_results = []
    rows = []
    validation_indices = []

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):

        # Carissa's TF-IDF features
        X_train, X_val, y_train, y_val, vectorizer = get_fold_features(
            clean_df, train_idx, val_idx
        )

        # Train and evaluate this fold
        results, y_pred, y_score = evaluate_mlp_fold(
            X_train, X_val, y_train, y_val
        )

        all_results.append(results)
        validation_indices.extend(val_idx)

        # Store predictions in Aurora's format
        fold_predictions = pd.DataFrame({
            "model": "MLP",
            "fold": fold_num,
            "polarity": clean_df.iloc[val_idx]["polarity"].to_numpy(),
            "y_true": y_val,
            "y_pred": y_pred,
            "y_score": y_score
        })

        rows.append(fold_predictions)

        print(f"\nFold {fold_num}")
        for metric, score in results.items():
            print(f"{metric}: {score:.4f}")

    # Check that every review was validated exactly once
    assert len(validation_indices) == len(clean_df)
    assert len(set(validation_indices)) == len(clean_df)

    mlp_predictions = pd.concat(rows, ignore_index=True)

    return all_results, mlp_predictions


# 4. Print final results
def summarize_results(all_results, mlp_predictions):

    print("\n========== MLP RESULTS ==========")

    print("\nMean scores across five folds:")

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:

        scores = [result[metric] for result in all_results]

        print(
            f"{metric}: {np.mean(scores):.4f} "
            f"+/- {np.std(scores, ddof=1):.4f}"
        )

    # Overall metrics across all validation predictions
    overall = evaluate_model(
        mlp_predictions["y_true"],
        mlp_predictions["y_pred"],
        mlp_predictions["y_score"]
    )

    print("\nOverall pooled results:")
    for metric, score in overall.items():
        print(f"{metric}: {score:.4f}")

    # Overall confusion matrix
    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            mlp_predictions["y_true"],
            mlp_predictions["y_pred"],
            labels=[0, 1]
        )
    )


# 5. Main program
if __name__ == "__main__":

    # Load the dataset using Carissa's function
    DATA_PATH = PROJECT_ROOT / "data" / "deceptive-opinion.csv"
    clean_df = load_clean_data(data_path=DATA_PATH)

    # Get Carissa's hotel-grouped five folds
    folds = get_folds(clean_df)

    # Train and evaluate MLP across all folds
    all_results, mlp_predictions = evaluate_all_folds(clean_df, folds)

    # Print evaluation summary
    summarize_results(all_results, mlp_predictions)

    # Save predictions for the group comparison
    OUTPUT_DIR = PROJECT_ROOT / "evaluation"
    OUTPUT_DIR.mkdir(exist_ok=True)

    mlp_predictions.to_csv(OUTPUT_DIR / "mlp_predictions.csv", index=False)

    print("\nMLP predictions saved to evaluation/mlp_predictions.csv")

    # Check the MLP with the toolkit charts
    plot_roc_curve(mlp_predictions)
    plot_cv_performance(mlp_predictions)
    plot_confusion_matrix(mlp_predictions)
    plot_sentiment_comparison(mlp_predictions)
    plot_precision_recall_curve(mlp_predictions)
