"""Kaggle GPU pipeline: DeBERTa-v3, swap augmentation and symmetric inference.

This script is intended for the Kaggle competition environment. Attach the
competition dataset and a locally available ``microsoft/deberta-v3-base`` model
before running with internet access disabled.
"""

import os
import json
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score

# ----------------------------
# Settings
# ----------------------------
TRAIN_PATH     = "/kaggle/input/llm-classification-finetuning/train.csv"
TEST_PATH      = "/kaggle/input/llm-classification-finetuning/test.csv"
OUT_SUBMISSION = "/kaggle/working/submission.csv"

MODEL_NAME = "microsoft/deberta-v3-base"  # strong starter, fits P100 well
NUM_LABELS = 3  # 0=A win, 1=B win, 2=Tie

SEED = 42
VAL_SIZE = 0.10

MAX_LENGTH = 512

# Training hyperparams (good starting point)
LR = 2e-5
EPOCHS = 1.0           # start with 1; bump to 2-3 after it runs
TRAIN_BS = 8           # P100 usually OK with 8 @ 512; adjust if OOM
EVAL_BS  = 16
GRAD_ACC = 2           # effective batch = TRAIN_BS * GRAD_ACC
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01

FP16 = True            # works well on P100/T4

set_seed(SEED)

# ----------------------------
# Helper parsing
# ----------------------------
def parse_text_cell(x):
    if pd.isna(x):
        return ""
    s = str(x)
    try:
        val = json.loads(s)
        if isinstance(val, list):
            return " ".join(str(t) for t in val)
        return str(val)
    except Exception:
        return s

def build_target(df: pd.DataFrame) -> np.ndarray:
    cols = ["winner_model_a", "winner_model_b", "winner_tie"]
    return df[cols].values.argmax(axis=1).astype(int)

# ----------------------------
# Load data
# ----------------------------
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)

for df in (train, test):
    for c in ["prompt", "response_a", "response_b"]:
        df[c] = df[c].apply(parse_text_cell).fillna("").astype(str)

y = build_target(train)

# Stratified split
idx = np.arange(len(train))
tr_idx, va_idx = train_test_split(
    idx, test_size=VAL_SIZE, random_state=SEED, stratify=y
)
train_df = train.iloc[tr_idx].reset_index(drop=True)
val_df   = train.iloc[va_idx].reset_index(drop=True)

# ----------------------------
# Swap augmentation
# ----------------------------
# Create swapped copy of train:
# label flip: A<->B, Tie stays Tie
label_map = {0: 1, 1: 0, 2: 2}

swap_df = train_df.copy()
swap_df["response_a"], swap_df["response_b"] = train_df["response_b"], train_df["response_a"]
swap_df["label"] = train_df.apply(lambda r: label_map[int(r[["winner_model_a","winner_model_b","winner_tie"]].values.argmax())], axis=1)

# Add label column to original train_df
train_df["label"] = build_target(train_df)
val_df["label"]   = build_target(val_df)

# Combine original + swapped
train_aug = pd.concat([train_df, swap_df], axis=0).reset_index(drop=True)

print("Train original:", len(train_df))
print("Train augmented:", len(train_aug))
print("Val:", len(val_df))

# ----------------------------
# Text formatting
# ----------------------------
def make_text(prompt: str, a: str, b: str) -> str:
    # DeBERTa uses sentencepiece; plain text works well
    # Keep clear separators
    return (
        "### Prompt:\n" + prompt.strip() + "\n\n"
        "### Response A:\n" + a.strip() + "\n\n"
        "### Response B:\n" + b.strip()
    )

# ----------------------------
# Dataset
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ABTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, has_labels: bool):
        self.df = df
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        text = make_text(row["prompt"], row["response_a"], row["response_b"])
        enc = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        if self.has_labels:
            enc["labels"] = int(row["label"])
        return enc

train_ds = ABTextDataset(train_aug, has_labels=True)
val_ds   = ABTextDataset(val_df, has_labels=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ----------------------------
# Model
# ----------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=NUM_LABELS
)

# ----------------------------
# Metrics (LogLoss + Acc)
# ----------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    ll = log_loss(labels, probs, labels=[0,1,2])
    pred = probs.argmax(axis=1)
    acc = accuracy_score(labels, pred)
    return {"logloss": ll, "accuracy": acc}

# ----------------------------
# Trainer
# ----------------------------
args = TrainingArguments(
    output_dir="/kaggle/working/deberta_out",
    overwrite_output_dir=True,

    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    save_total_limit=2,

    learning_rate=LR,
    per_device_train_batch_size=TRAIN_BS,
    per_device_eval_batch_size=EVAL_BS,
    gradient_accumulation_steps=GRAD_ACC,

    num_train_epochs=EPOCHS,
    warmup_ratio=WARMUP_RATIO,
    weight_decay=WEIGHT_DECAY,

    logging_steps=50,
    fp16=FP16,
    report_to="none",

    load_best_model_at_end=True,
    metric_for_best_model="logloss",
    greater_is_better=False,

    dataloader_num_workers=2,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
print("Best metrics:", trainer.evaluate())

# ----------------------------
# Symmetric Inference for test
# ----------------------------
test_df = test.copy()

def predict_proba_for_df(df: pd.DataFrame, swap_ab: bool) -> np.ndarray:
    df2 = df.copy()
    if swap_ab:
        df2["response_a"], df2["response_b"] = df["response_b"], df["response_a"]

    class TestDataset(Dataset):
        def __init__(self, df_):
            self.df = df_
        def __len__(self):
            return len(self.df)
        def __getitem__(self, i):
            r = self.df.iloc[i]
            text = make_text(r["prompt"], r["response_a"], r["response_b"])
            enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH)
            return enc

    ds = TestDataset(df2)
    pred = trainer.predict(ds)
    probs = torch.softmax(torch.tensor(pred.predictions), dim=-1).numpy()
    return probs

# p1: (A,B)
p1 = predict_proba_for_df(test_df, swap_ab=False)

# p2: (B,A) -> need swap probabilities back (A<->B columns)
p2 = predict_proba_for_df(test_df, swap_ab=True)
p2_swapped = p2.copy()
p2_swapped[:, 0] = p2[:, 1]  # A prob <- original B prob
p2_swapped[:, 1] = p2[:, 0]  # B prob <- original A prob
p2_swapped[:, 2] = p2[:, 2]  # tie unchanged

proba_test = (p1 + p2_swapped) / 2.0

submission = pd.DataFrame({
    "id": test_df["id"],
    "winner_model_a": proba_test[:, 0],
    "winner_model_b": proba_test[:, 1],
    "winner_tie":     proba_test[:, 2],
})

submission.to_csv(OUT_SUBMISSION, index=False)
print("Saved:", OUT_SUBMISSION)
print(submission.head())
