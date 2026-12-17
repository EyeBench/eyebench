---
title: Add a model or dataset
description: How to add a new model or dataset to EyeBench.
---

# Add a model or dataset

EyeBench is designed to grow. New models and datasets plug into the same training and
evaluation framework, so their results are directly comparable with the
[leaderboard](results/index.md).

## Add a model

1. Create `src/models/YourModel.py` with a class that inherits from `BaseModel`, and
   implement `forward()` and `shared_step()`.
2. Register it:
    - `src/configs/constants.py` → `DLModelNames` (or `MLModelNames` for ML models)
    - `src/configs/models/dl/YourModel.py` → a model config class decorated with
      `@register_model_config` (use `src/configs/models/ml/` for ML models)
3. Define its default parameters and search space in
   `src/run/multi_run/search_spaces.py`.
4. Check the integration:

    ```bash
    bash run_commands/utils/model_checker.sh
    ```

## Add a dataset

1. Store the raw or preprocessed data in `data/YOUR_DATASET/`.
2. Define its loading logic in `src/data/datasets/YOUR_DATASET.py` (inherits from
   `ETDataset`).
3. Add preprocessing under
   `src/data/preprocessing/dataset_preprocessing/YOUR_DATASET.py`.
4. Register the dataset in `src/configs/data.py` and `src/configs/constants.py`.
5. Add a task configuration class if the dataset supports several tasks.

!!! note "Selection criteria"
    Datasets must have passage-level texts, a sampling rate of at least 500 Hz,
    publicly available raw or fixation-level data, and released texts with a gaze–text
    alignment. See [Tasks & datasets](benchmark/tasks.md#dataset-selection-criteria).

## Questions

Open an issue on [GitHub](https://github.com/EyeBench/eyebench/issues).
