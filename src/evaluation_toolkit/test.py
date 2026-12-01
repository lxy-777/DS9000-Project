from src.evaluation_toolkit.evaluation_toolkit import *

np.random.seed(42)

results = []

# Generate predictions for five folds
for fold in range(1, 6):

    y_true = np.random.randint(0, 2, 320)
    polarity = np.random.choice(["Positive", "Negative"], 320)

    # Generate predictions for three models
    for model, noise in [("LR", 0.35), ("SVM", 0.30), ("MLP", 0.40)]:

        y_score = y_true * 0.6 + 0.2 + np.random.normal(0, noise, 320)
        y_score = np.clip(y_score, 0, 1)

        y_pred = (y_score >= 0.5).astype(int)

        results.append(pd.DataFrame({
            "model": model,
            "fold": fold,
            "polarity": polarity,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_score": y_score
        }))

predictions = pd.concat(results, ignore_index=True)

print(predictions.head())

# Figure 1
plot_roc_curve(predictions)

# Figure 2
plot_cv_performance(predictions)

# Figure 3
plot_confusion_matrix(predictions)

# Figure 4
plot_sentiment_comparison(predictions)

# Figure 5
plot_precision_recall_curve(predictions)