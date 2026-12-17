---
title: Installation & usage
description: Install EyeBench, download the data, and train and test a model.
---

# Get started

## 1. Install

```bash
git clone https://github.com/EyeBench/eyebench.git
cd eyebench
mamba env create -f environment.yml
conda activate eyebench
```

## 2. Download and preprocess the data

```bash
bash src/data/preprocessing/get_data.sh
```

This downloads every dataset, harmonizes it, and writes standardized folds to
`data/processed/`.

## 3. Log in to Weights & Biases

Training runs and sweeps are tracked with [Weights & Biases](https://wandb.ai).

```bash
wandb login
```

## Train, tune and test

=== "Train a model"

    ```bash
    python src/run/single_run/train.py +trainer=TrainerDL +model=RoberteyeWord +data=OneStop_RC
    ```

=== "Run a hyperparameter sweep"

    ```bash
    bash run_commands/utils/sweep_wrapper.sh --data_tasks CopCo_TYP --folds 0,1,2,3 --cuda 0,1
    ```

=== "Test a model"

    ```bash
    python src/run/single_run/test_dl.py +model=RoberteyeWord +data=OneStop_RC
    ```

Results are written to:

```text
results/raw/{data_model_trainer_task}/fold_index={i}/trial_level_test_results.csv
results/eyebench_benchmark_results/{metric}.csv
```

## Build this documentation locally

```bash
pip install -r docs/requirements.txt
mkdocs serve
```

Then open <http://127.0.0.1:8000>. The leaderboard pages are generated at build time
from `results/formatted_eyebench_benchmark_results/`.
