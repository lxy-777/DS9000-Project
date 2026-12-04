import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# The following code is used to import all functions packed by other group members
# Get project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Import shared functions
from src.preprocessing import (
    load_clean_data,
    get_folds,
    get_fold_features
)
from evaluation_toolkit.evaluation_toolkit import *

# Load cleaned data
# Prepare for LR training
clean_df = load_clean_data(PROJECT_ROOT / "data" / "deceptive-opinion.csv")
folds = get_folds(clean_df)

def baseline_LR(X_train, y_train, X_val, y_val, c=1, l1_ratio=0, threshold=0.5):
    """
    This function aims to use different paras to train lr model.
    """

    model = LogisticRegression(
        C=c, l1_ratio=l1_ratio, solver="liblinear", max_iter=1000
    )
    model.fit(X_train, y_train)

    y_score = model.predict_proba(X_val)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    results = evaluate_model(y_val, y_pred, y_score)

    return results, y_pred, y_score

# Apply the baseline LR into all five folds
def parameter_test(c, penalty, clean_df, folds):
    """
    Use selected c values and penalty parameters to train the model.
    """
    cv_results = []

    for value in c:
        for p in penalty:
            for train_idx, val_idx in folds:

                X_train, X_val, y_train, y_val, vectorizer = (
                    get_fold_features(clean_df, train_idx, val_idx))

                results,y_pred, y_score = baseline_LR(X_train, y_train, X_val, y_val, value, p)

                results["C"] = value
                results["penalty"] = p

                cv_results.append(results)

    return pd.DataFrame(cv_results)

# Experiment1: Test different parameters
c = [0.01, 0.1, 1, 10, 100]
penalty = [0, 1]

tuning_results = parameter_test(c, penalty, clean_df, folds)

# See which combination works best
tuning_mean = tuning_results.groupby(["C", "penalty"]).mean()

print("Mean value from different paras: \n", tuning_mean)

plot_hyperparameter_heatmap(
    tuning_results, "C", "penalty", "recall", "LR"
)
plot_hyperparameter_heatmap(
    tuning_results, "C", "penalty", "f1", "LR"
)
# Experiment 2: thresholds
# The threshold we used was 0.5. Now the question is, what threshold should we choose?
# As a traveller, we might want to max recall, so that we have fewer false negatives
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

def threshold_test(thresholds):
    """
    Test different classification thresholds.
    """
    cv_results = []

    for t in thresholds:
        for train_idx, val_idx in folds:

            X_train, X_val, y_train, y_val, vectorizer = (
                get_fold_features(clean_df, train_idx, val_idx))

            results,y_pred, y_score = baseline_LR(
                X_train, y_train, X_val, y_val, 10, 0, t)

            results["threshold"] = t

            cv_results.append(results)

    return pd.DataFrame(cv_results)

threshold_results = threshold_test(thresholds)

threshold_mean = threshold_results.groupby("threshold").mean()

print("Mean value from different threshold: \n", threshold_mean)

# Experiment 3: Coefficient Analysis

train_idx, val_idx = folds[0]

X_train, X_val, y_train, y_val, vectorizer = get_fold_features(
    clean_df, train_idx, val_idx
)

model = LogisticRegression(
    C=10, l1_ratio=0, solver="liblinear", max_iter=1000)

model.fit(X_train, y_train)

# Get top words/weights
words = vectorizer.get_feature_names_out()
weights = model.coef_[0]

word_results = pd.DataFrame({
    "word": words,
    "weight": weights
})

print("Top 20 Deceptive Words:")
print(word_results.sort_values("weight", ascending=False).head(20))

print("Top 20 Truthful Words:")
print(word_results.sort_values("weight").head(20))

# Generate prediction df for future plotting
# Generate predictions across five folds
prediction_results = []

for fold, (train_idx, val_idx) in enumerate(folds, start=1):

    X_train, X_val, y_train, y_val, vectorizer = get_fold_features(
        clean_df, train_idx, val_idx
    )

    results, y_pred, y_score = baseline_LR(
        X_train, y_train, X_val, y_val, 10, 0, 0.5
    )

    fold_results = pd.DataFrame({
        "model": "LR",
        "fold": fold,
        "polarity": clean_df.iloc[val_idx]["polarity"].values,
        "y_true": y_val,
        "y_pred": y_pred,
        "y_score": y_score
    })

    prediction_results.append(fold_results)

lr_predictions = pd.concat(prediction_results, ignore_index=True)


OUTPUT_DIR = PROJECT_ROOT / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

lr_predictions.to_csv(
    OUTPUT_DIR / "lr_tuned_predictions.csv",
    index=False
)

# Model evaluation plots
plot_roc_curve(lr_predictions)

plot_cv_performance(lr_predictions)

plot_confusion_matrix(lr_predictions)

plot_sentiment_comparison(lr_predictions)

plot_precision_recall_curve(lr_predictions)