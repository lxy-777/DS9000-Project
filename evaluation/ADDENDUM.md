# Addendum: learning curves and a tuning check

Two things the main evaluation left out, added afterwards. Neither one
changes the numbers in RESULTS.md. They just fill the two gaps the
proposal and our timeline had promised: the MLP learning curves, and a
hyperparameter tuning pass.

## MLP learning curves

mlp_learning_curves.py reruns the MLP on the exact same folds and
TF-IDF features as evaluation.py, with Shachi's exact settings, and
this time keeps the training history: loss_curve_ and
validation_scores_ from each fitted fold. The chart is
mlp_learning_curves.png and the per fold numbers are in
mlp_learning_curves.csv. One honest detail about the chart: folds stop
at different epochs, so the black mean line only averages the epochs
where at least 3 folds were still running. Nothing is padded.

What the curves show:

- Every fold converges, and converges fast. Training loss drops from
  about 0.66 to under 0.04 within the first five epochs and finishes
  between 0.004 and 0.006 in all five folds.
- Every fold early stops well short of the 300 epoch cap. The folds
  ran 17, 18, 20, 23 and 30 epochs.
- The best validation score also arrives early: at epochs 1, 2, 4, 7
  and 14 across the five folds, with best scores between 0.875 and
  0.938.
- After that, the validation score plateaus in flat steps while the
  training loss keeps shrinking toward zero. The steps are chunky
  because the internal validation slice is only 128 reviews, so one
  review is worth almost a full point. Read honestly, the model does
  memorize its training data, but the validation score never slides
  backwards in a sustained way. It is a plateau, not a collapse, and
  early stopping is what ends each run. No fold looks broken, and none
  stops suspiciously early: the shortest run, fold 4 at 17 epochs, is
  just its best score landing at epoch 1 plus the 15 epoch patience
  counting down.
- Fold 3 is the weakest fold on validation (best 0.875) while the
  others sit at 0.906 or higher, which matches the main results where
  fold 3's hotels were also among the harder ones to score.

## Tuning check

tuning.py runs a small grid on the same folds and features and scores
mean F1 across the five folds: Logistic Regression over C in
{0.01, 0.1, 1, 10, 100} crossed with penalty l1 and l2 (saga solver,
since it handles both), and Linear SVM over the same five C values.
The full table is tuning_results.csv and the heatmaps are
tuning_heatmap_lr.png and tuning_heatmap_svm.png.

What came out:

- SVM: C = 1.0 is the best value in the grid, mean F1 0.891. That is
  the setting the main evaluation already used, so there was nothing
  to gain by tuning the SVM.
- LR: the best setting is C = 10 with l2, mean F1 0.893, against
  0.882 for the C = 1, l2 setting the evaluation used. So yes, a
  tuned LR beats the untuned one by more than half a point, by about
  1.1 points of mean F1. C = 100 with l2 is close behind at 0.891.
  As a sanity check, the grid's own C = 1, l2 row lands at 0.882,
  matching the LR mean in RESULTS.md, so the comparison is apples to
  apples.
- l1 never wins. At C = 0.01 it wipes the model out completely (mean
  F1 0.000, it ends up predicting a single class) and it trails l2 at
  every other C too.
- Perspective matters here: the fold to fold standard deviation on
  these F1 scores is around 0.02, bigger than the 0.011 LR gain, so
  the gain is real but modest. And tuned LR at 0.893 only pulls level
  with the SVM. It stays below the MLP's mean fold F1 of 0.897 from
  the main run.

## Do the headline results stand?

Yes. RESULTS.md stays as the record of the comparison. The tuning
check adds a footnote rather than a correction: had we tuned, LR
would have closed most of its gap to the other two models, the SVM
was already sitting on its best C, and the overall ordering, MLP
slightly ahead with the linear models close behind, would be exactly
the same. The learning curves back the MLP numbers up as well: the
model converges cleanly on every fold, and early stopping, not luck,
decides where each run ends.
