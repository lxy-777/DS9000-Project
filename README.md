# Truth or Deception? Classifying Deceptive Hotel Reviews

Our DS9000 group project. The question is simple: can a model tell a fake hotel review from a real one just by reading the text?

## The data

We use the Deceptive Opinion Spam Corpus (Ott et al., 2011). It has 1,600 reviews of 20 Chicago hotels, balanced four ways: 400 truthful positive, 400 truthful negative, 400 deceptive positive, 400 deceptive negative. The truthful reviews were scraped from real review sites and the deceptive ones were written by crowdsourced workers, which is worth keeping in mind when reading the scores (see the limitations in evaluation/RESULTS.md).

The file lives in `data/deceptive-opinion.csv` with columns deceptive, hotel, polarity, source and text.

## How we set it up

- Preprocessing: lowercase, tidy up the spacing, labels set to 0 for truthful and 1 for deceptive.
- Features: TF-IDF with unigrams and bigrams (min_df 2, max_df 0.95, sublinear_tf), fit on the training reviews of each fold only. Negation words stay in, dropping words like "not" would change what a review means.
- Folds: 5-fold cross-validation grouped by hotel (StratifiedGroupKFold, random_state 9000), so the same hotel never shows up in both training and test data inside a fold.
- Models: Logistic Regression, a linear SVM, and an MLP with one hidden layer of 150 units.

## Repo layout

- `src/ds9000_project.py` and `code/ds9000_project_update.py`: dataset loading and preprocessing, plus an importable version of the preprocessing functions.
- `model/Hotel_Deceptive_reviews MLP.ipynb`: the MLP notebook.
- `src/evaluation_toolkit/`: shared helpers for scoring prediction files (ROC curves, heatmaps), plus a small test file showing the expected prediction format.
- `evaluation/`: the final comparison of all three models. `evaluation.py` reruns the whole thing end to end and writes the prediction CSVs, the metrics tables, the charts and RESULTS.md with the numbers filled in.

Prediction files use one row per test review with columns model, fold, polarity, y_true, y_pred, y_score, so any model's output can be dropped into the toolkit or the evaluation script.

## Running it

You need Python with pandas, numpy, scikit-learn and matplotlib.

```
python evaluation/evaluation.py
```

That retrains all three models on the five folds and regenerates everything in the evaluation folder.

## Headline results

Pooled across the five folds, each review predicted exactly once:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.884 | 0.899 | 0.866 | 0.882 | 0.952 |
| SVM | 0.892 | 0.904 | 0.879 | 0.891 | 0.955 |
| MLP | 0.899 | 0.908 | 0.888 | 0.898 | 0.942 |

All three models beat the 50 percent chance baseline by a wide margin. The MLP comes out on top on accuracy and F1, but only just, and the SVM has the best ROC AUC, so the extra complexity buys a small gain rather than a big one. No model struggles with one polarity over the other. The full breakdown, per fold and per polarity, is in `evaluation/RESULTS.md`.

## Who did what

- Carissa Ling: dataset and preprocessing
- Aurora Chen: Logistic Regression, and the evaluation toolkit
- Joann Joseph: SVM
- Shachi Bhavsar: MLP
- Karen Kasigila: model evaluation and comparison
