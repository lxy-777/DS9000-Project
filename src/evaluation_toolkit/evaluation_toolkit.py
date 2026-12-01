# This is a shared evaluation toolkit for deceptive review detection
# Import this file into your own .py workbook, and you can use all functions here
# Group members can keep consistency on testing the performance of their results.
# This toolkit is Model-agnostic

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.metrics import ConfusionMatrixDisplay

from cycler import cycler

# Set a consistent academic plotting style
plt.rcParams.update({
    # font setting
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    # Figure settings
    "figure.figsize": (7, 6),
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "white",

    # Axis settings
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",

    # Line and legend settings
    "lines.linewidth": 1.5,
    "legend.frameon": False,

    # Consistent color palette
    "axes.prop_cycle": cycler(color=[
        "#253D54", "#287D78", "#99553C"
    ]),

    # Export settings
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42
})

def evaluate_model(y_true, y_pred, y_score):
    """
    Evaluate the classification performance of a model.

    Parameters:
        y_true: Actual labels (0 = truthful, 1 = deceptive).
        y_pred: Predicted labels from the model.
        y_score: Prediction scores for the deceptive class.

    Returns:
        A dictionary containing accuracy, precision,
        recall, F1-score, and ROC-AUC.
    """
    # Overall classification accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Proportion of predicted deceptive reviews that are actually deceptive
    precision = precision_score(y_true, y_pred, zero_division=0)

    # Proportion of actual deceptive reviews correctly identified
    recall = recall_score(y_true, y_pred, zero_division=0)

    # Harmonic mean of precision and recall
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Ability to distinguish truthful and deceptive reviews
    auc = roc_auc_score(y_true, y_score)

    results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    }

    return results

# 1. Plot chart against roc_aus
def plot_roc_curve(predictions):
    """
    Plot ROC curves for one or multiple models
    Shaded areas represent one standard deviation across folds

    predictions: DataFrame containing 5 cross validation predictions
    """

    plt.figure()

    # Common false positive rate values
    mean_fpr = np.linspace(0, 1, 100)

    # Loop through each model
    for model, model_data in predictions.groupby("model", sort=False):

        tprs = []
        aucs = []

        # Calculate ROC for each fold
        for fold, fold_data in model_data.groupby("fold"):

            y_true = fold_data["y_true"]
            y_score = fold_data["y_score"]

            fpr, tpr, thresholds = roc_curve(y_true, y_score)

            auc = roc_auc_score(y_true, y_score)

            # Interpolate TPR onto the common FPR grid
            interp_tpr = np.interp(mean_fpr, fpr, tpr)

            tprs.append(interp_tpr)
            aucs.append(auc)

        # Calculate mean ROC and AUC
        mean_tpr = np.mean(tprs, axis=0)
        mean_auc = np.mean(aucs)

        # Draw mean ROC curve
        line, = plt.plot(
            mean_fpr,
            mean_tpr,
            label=f"{model} (AUC = {mean_auc:.3f})"
        )

        # Show standard deviation when multiple folds exist
        if len(tprs) > 1:

            std_tpr = np.std(tprs, axis=0, ddof=1)
            std_auc = np.std(aucs, ddof=1)

            upper = np.minimum(mean_tpr + std_tpr, 1)
            lower = np.maximum(mean_tpr - std_tpr, 0)

            # Use the same color as the ROC curve
            plt.fill_between(
                mean_fpr,
                lower,
                upper,
                color=line.get_color(),
                alpha=0.15
            )

            line.set_label(
                f"{model} (AUC = {mean_auc:.3f} ± {std_auc:.3f})"
            )

    # Random classifier reference line
    plt.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        label="Random classifier"
    )

    plt.title("Receiver Operating Characteristic")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.show()

# 2. Performance on 5cross validation
def plot_cv_performance(predictions):
    """
    Compare classification performance across folds.

    predictions: DataFrame containing cross-validation predictions.
    Points: individual folds.
    Diamonds: mean.
    Error bars: mean ± 1 SD.
    """

    results = []

    # Calculate metrics for each model and fold
    for (model, fold), data in predictions.groupby(
            ["model", "fold"], sort=False):

        scores = evaluate_model(
            data["y_true"], data["y_pred"], data["y_score"]
        )

        scores["model"] = model
        scores["fold"] = fold
        results.append(scores)

    results = pd.DataFrame(results)

    metrics = ["accuracy", "precision", "recall", "f1"]
    titles = ["Accuracy", "Precision", "Recall", "F1-score"]
    models = results["model"].unique()

    # Create four subplots
    fig, axes = plt.subplots(2, 2)

    for ax, metric, title in zip(axes.flat, metrics, titles):

        for i, model in enumerate(models):

            values = results[results["model"] == model][metric]
            mean, sd = values.agg(["mean", "std"])

            # Plot individual fold scores
            ax.scatter(values, np.full(len(values), i))

            # Plot mean and standard deviation
            ax.errorbar(mean, i, xerr=sd, fmt="D", color="black")

            # Display numerical results
            ax.text(1.02, i, f"{mean:.3f} ± {sd:.3f}", va="center")

        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_yticks(range(len(models)), models)
        ax.set_xlabel("Classification Score")
        ax.invert_yaxis()

    plt.tight_layout()
    plt.show()

# 3. Plot confusion matrix
def plot_confusion_matrix(predictions):
    """
    Plot confusion matrices for one or multiple models.
    predictions: DataFrame containing cross-validation predictions.
    """
    for model, data in predictions.groupby("model", sort=False):
        # Plot confusion matrix
        ConfusionMatrixDisplay.from_predictions(
            data["y_true"],
            data["y_pred"],
            labels=[0, 1],
            display_labels=["Truthful", "Deceptive"],
            cmap="Blues"
        )

        plt.title(f"{model} Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.show()

# 4. Chart for comparison of each model's ability to identify deceptive review/true review
def plot_sentiment_comparison(predictions):
    """
    Compare F1-scores between positive and negative reviews.
    """
    results = []

    # Calculate F1-score for each model, fold and sentiment
    for (model, fold, polarity), data in predictions.groupby(
            ["model", "fold", "polarity"], sort=False):

        results.append({
            "model": model,
            "polarity": polarity,
            "f1": f1_score(data["y_true"], data["y_pred"], zero_division=0)
        })

    results = pd.DataFrame(results)

    # Plot sentiment comparison
    plt.figure(figsize=(7, 6))

    ax = sns.barplot(data=results, x="model", y="f1",
                     hue="polarity", errorbar="sd")

    # Display numerical results
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f")

    plt.title("Classification Performance by Sentiment")
    plt.xlabel("Model")
    plt.ylabel("F1-score")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.show()

# 5. precision vs recall chart
def plot_precision_recall_curve(predictions):
    """
    Compare precision and recall across different thresholds.
    predictions: DataFrame containing cross-validation predictions.
    """
    fig, ax = plt.subplots()
    # Plot precision-recall curve for each model
    for model, data in predictions.groupby("model", sort=False):
        PrecisionRecallDisplay.from_predictions(
            data["y_true"],
            data["y_score"],
            name=model,
            ax=ax
        )

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.show()

# 6. The heatmap
def plot_hyperparameter_heatmap(results, x, y, score, model):
    """
    Plot hyperparameter tuning results for a model.

    results: DataFrame containing hyperparameter tuning results.
    x: Column name of the hyperparameter on the x-axis.
    y: Column name of the hyperparameter on the y-axis.
    score: Column name of the evaluation score.
    model: Name of the model.
    note: x,y need to be exactly the same as the name in your table
    """

    # Calculate mean score for each parameter combination
    table = results.pivot_table(index=y, columns=x, values=score)

    # Plot heatmap
    plt.figure()

    sns.heatmap(table, annot=True, fmt=".3f", cmap="Blues")

    plt.title(f"{model} Hyperparameter Tuning")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.show()