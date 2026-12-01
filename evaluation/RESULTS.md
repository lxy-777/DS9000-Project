# DS9000 model evaluation and comparison

My job on this project was the evaluation side: run all three models on the same folds, score them the same way, and compare. Everything below comes out of evaluation.py, which reruns the whole thing end to end.

## How the comparison was set up

- Same data prep for everyone: lowercase, tidy spacing, labels set to 0 for truthful and 1 for deceptive. This matches Carissa's preprocessing.
- Same folds for everyone: 5-fold cross-validation grouped by hotel (StratifiedGroupKFold, seed 9000), so a hotel never appears in both the training and test parts of a fold. These are Carissa's fold settings, seed included.
- Same features for everyone: TF-IDF with unigrams and bigrams, min_df 2, max_df 0.95, sublinear_tf, refit on the training reviews of each fold only. Negation words stay in, since dropping words like not and never would change what a review means.
- Models: Logistic Regression (max_iter 1000), Linear SVM (LinearSVC, C 1.0, scores from decision_function), and an MLP with one hidden layer of 150 units, relu, adam, alpha 0.0001, batch size 32, up to 300 iterations with early stopping. The MLP settings are the ones from Shachi's notebook.
- Every test review gets one prediction row per model (model, fold, polarity, y_true, y_pred, y_score), which is the format Aurora's evaluation toolkit takes.

## Headline numbers

Pooled across all five folds (each of the 1600 reviews is predicted exactly once):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| LR | 0.884 | 0.899 | 0.866 | 0.882 | 0.952 |
| SVM | 0.892 | 0.904 | 0.879 | 0.891 | 0.955 |
| MLP | 0.899 | 0.908 | 0.887 | 0.898 | 0.942 |

Mean across folds, with the standard deviation in brackets:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| LR | 0.884 (0.017) | 0.899 (0.023) | 0.866 (0.033) | 0.882 (0.018) | 0.953 (0.010) |
| SVM | 0.893 (0.030) | 0.905 (0.041) | 0.879 (0.034) | 0.891 (0.029) | 0.956 (0.013) |
| MLP | 0.899 (0.027) | 0.909 (0.032) | 0.887 (0.043) | 0.897 (0.028) | 0.957 (0.013) |

## Who did best on what

- accuracy: MLP at 0.899
- precision: MLP at 0.908
- recall: MLP at 0.887
- f1: MLP at 0.898
- roc_auc: SVM at 0.955

## Did the MLP's extra complexity pay off?

yes, a bit. The MLP has the higher pooled F1, 0.898 against 0.891 for SVM, a gap of about 0.007, and its accuracy is 0.899 against 0.892.

## Positive vs negative reviews

| Model | Polarity | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| LR | positive | 800 | 0.887 | 0.910 | 0.860 | 0.884 |
| LR | negative | 800 | 0.881 | 0.888 | 0.873 | 0.880 |
| SVM | positive | 800 | 0.895 | 0.916 | 0.870 | 0.892 |
| SVM | negative | 800 | 0.890 | 0.892 | 0.887 | 0.890 |
| MLP | positive | 800 | 0.907 | 0.922 | 0.890 | 0.906 |
| MLP | negative | 800 | 0.890 | 0.894 | 0.885 | 0.889 |

No model shows a big positive versus negative gap. Every model's F1 stays within about 0.02 between the two polarities, so detection looks fairly even across sentiment in this corpus.

## Charts

- roc_curves.png: ROC curves for the three models
- cv_performance.png: per fold scores with means, one panel per metric
- confusion_matrix_lr.png, confusion_matrix_svm.png, confusion_matrix_mlp.png: one confusion matrix per model
- f1_by_polarity.png: F1 on positive vs negative reviews

## Limitations, being honest about them

- The big one: the two classes were collected in completely different ways. The deceptive reviews were written by crowdsourced workers, and the truthful ones were scraped from real review sites. So the models may partly be learning the style of the source, not deception itself, and these scores probably flatter what we would get on reviews in the wild.
- The corpus is balanced on purpose, 50 percent deceptive. Real review streams are nowhere near that, so precision in particular would drop in practice.
- Only 20 hotels, all in Chicago, and the hotel-grouped folds mean each test fold is a fresh set of hotels. That is the honest way to do it, but scores vary more between folds than they would with a random split.
- Hyperparameters are sensible defaults plus Shachi's MLP settings. Nobody tuned anything here, so this compares the models as configured, not at their best.
