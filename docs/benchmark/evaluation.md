---
title: Evaluation protocol
description: How EyeBench splits data and scores models.
---

# Evaluation protocol

## Generalization regimes

Eye-tracking data have two sources of variation: **who** is reading and **what** they
read. A model can look good simply because it has already seen the test reader or the
test text during training. EyeBench therefore evaluates every model under three
complementary regimes:

| Regime | Test readers | Test texts | Typical use case |
|--------|:------------:|:----------:|------------------|
| **Unseen reader** | new | seen | New readers of known materials |
| **Unseen text** | seen | new | Personalized reading of new content |
| **Unseen text & reader** | new | new | The fully general setting |

Readers and texts are split into folds, and results are reported as the
**mean ± standard error across folds**. The **average** column on the task pages is the
mean over the three regimes.

## Metrics

=== "Classification"

    - **AUROC** (primary): threshold-free, robust to class imbalance.
    - **Balanced accuracy**: accuracy averaged over classes.

=== "Regression"

    - **RMSE** (primary): root mean squared error, in the units of the target.
    - **MAE**: mean absolute error.
    - **R²**: variance explained relative to predicting the mean.

## Aggregate scores

To compare models across tasks with different metrics and scales, the
[overall leaderboard](../results/index.md#overall-leaderboard) reports:

Average normalized score
:   Each task's primary metric is min–max normalized across models (RMSE is inverted, so
    higher is always better), then averaged over all task–dataset pairs.

Mean rank
:   The model's rank on each task–dataset pair, averaged. Lower is better.

## Validation and test

Hyperparameters are selected on the validation folds. The leaderboard headline numbers
are on the **test** folds. Validation results are available on each task page for
transparency.
