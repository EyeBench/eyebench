---
title: Models & baselines
description: The neural models, traditional machine-learning models and baselines evaluated in EyeBench.
---

# Models & baselines

All models are trained and evaluated in one shared framework, with the same data
splits, hyperparameter search and metrics. See how they compare on the
[leaderboard](../results/index.md).

## Neural models

| Model | Description | Reference |
|-------|-------------|-----------|
| **AhnCNN** | CNN over fixation sequences (coordinates, durations, pupil size) | Ahn et al., 2020 |
| **AhnRNN** | RNN variant of AhnCNN | Ahn et al., 2020 |
| **BEyeLSTM** | LSTM combining sequential fixations with global gaze statistics | Reich et al., 2022 |
| **PLM-AS** | LSTM over fixation-ordered word embeddings | Yang & Hollenstein, 2023 |
| **PLM-AS-RM** | RNN integrating fixation-ordered embeddings with reading measures | Haller et al., 2022 |
| **RoBERTEye-W** | Transformer integrating word embeddings with word-level gaze features | Shubi et al., 2024 |
| **RoBERTEye-F** | Fixation-level variant of RoBERTEye-W | Shubi et al., 2024 |
| **MAG-Eye** | Multimodal Adaptation Gate that injects gaze into transformer layers | Shubi et al., 2024 |
| **PostFusion-Eye** | Cross-attention fusion of RoBERTa embeddings and CNN fixation features | Shubi et al., 2024 |

## Traditional machine learning

| Model | Task type | Reference |
|-------|-----------|-----------|
| **Logistic / Linear Regression** | Classification / regression | Mézière et al., 2023 |
| **Support Vector Machine (SVM / SVR)** | Classification / regression | Hollenstein et al., 2023 |
| **Random Forest** (classifier / regressor) | Classification / regression | Makowski et al., 2024 |

## Baselines

| Baseline | What it tells you |
|----------|-------------------|
| **Majority class / chance** (classification), **mean / median** (regression) | The floor: performance without any input |
| **Reading speed** | How far a single, trivially computed gaze statistic gets you |
| **Text-only RoBERTa** | How much is predictable from the text alone, without any gaze input |

!!! tip "Which gaze features does each model use?"
    The [overall leaderboard](../results/index.md#overall-leaderboard) marks, for every
    model, whether it uses layout, saccade / fixation, word-level, trial-level,
    linguistic and text-embedding inputs.
