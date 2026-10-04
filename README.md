# LLM Preference Classification – Kaggle Project

Machine-learning project for Kaggle's **LLM Classification Finetuning** challenge. The task is to estimate whether users prefer response A, response B, or consider both responses tied. The competition metric is multiclass log loss.

## What this project demonstrates

- exploratory analysis of 57,477 Chatbot Arena comparisons
- robust parsing of conversation fields stored as JSON-like strings
- word- and character-level TF-IDF features
- explicit prompt, response and response-pair representations
- numeric response-length features
- A/B swap augmentation to reduce positional bias
- multinomial logistic regression as an explainable local baseline
- DeBERTa-v3 fine-tuning for a GPU-based second approach
- symmetric inference by evaluating both A/B orders
- reproducible submission generation and automated helper tests

## Approaches

### 1. Local sparse baseline

`src/tfidf_baseline.py` combines word and character TF-IDF matrices for the prompt, both answers and an explicit answer-pair feature. Four length features are added before fitting multinomial logistic regression. The script validates on a stratified split, reports accuracy and log loss, retrains on all rows and writes a Kaggle-compatible submission.

### 2. Transformer fine-tuning

`src/deberta_finetune.py` contains the Kaggle GPU pipeline based on `microsoft/deberta-v3-base`. It uses swap augmentation during training and averages predictions from the original and reversed response orders.

### 3. Exploratory analysis

`src/eda.py` calculates model frequencies, observed win/tie rates and pairwise head-to-head statistics. It writes the tables and plots to `artifacts/eda/`.

The repository includes two reproducible outputs generated from the competition training set:

![Observed win rates of the ten most frequent models](docs/win_rate.png)

![Head-to-head win-rate matrix](docs/head_to_head.png)

```mermaid
flowchart LR
    D[Chatbot Arena comparisons] --> P[Parse prompt and responses]
    P --> A[A/B swap augmentation]
    A --> B1[TF-IDF and numeric features]
    A --> B2[DeBERTa tokenization]
    B1 --> M1[Logistic regression]
    B2 --> M2[Sequence classifier]
    M1 --> E[Validation: accuracy and log loss]
    M2 --> E
    E --> S[Symmetric probabilities and submission.csv]
```

## Dataset

The original competition files are deliberately not committed. `train.csv` is about 184 MB and the data is distributed by Kaggle under **CC BY-NC 4.0**.

1. Join the [LLM Classification Finetuning competition](https://www.kaggle.com/competitions/llm-classification-finetuning).
2. Download `train.csv`, `test.csv`, and `sample_submission.csv`.
3. Put the files into `data/`.

Kaggle replaces the three-row public test preview with a hidden test set when scoring a code submission. Therefore, the CSV in `examples/` demonstrates only the required output schema and is not presented as a leaderboard result.

## Local baseline

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/tfidf_baseline.py --data-dir data --output submission.csv --quiet
```

Use `--full` for the larger feature space. The default configuration is intended for quicker local iteration.

## EDA

```powershell
python src/eda.py --train data/train.csv --output-dir artifacts/eda
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic records and require no Kaggle data.

## Repository scope

This repository is a curated version of the project. Virtual environments, notebook checkpoints, downloaded competition data, trained model weights and redundant experiment snapshots are excluded. No official leaderboard rank or score is claimed because none was preserved with the local project files.

## Competition reference

Wei-lin Chiang, Lianmin Zheng, Lisa Dunlap, Joseph E. Gonzalez, Ion Stoica, Paul Mooney, Sohier Dane, Addison Howard, and Nate Keating. *LLM Classification Finetuning*. Kaggle, 2024.
