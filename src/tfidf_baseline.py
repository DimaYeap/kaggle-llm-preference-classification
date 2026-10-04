# ============================================================
# LLM Preference - reproducible local baseline
# + A/B-Swap Augmentation
# + Word TF-IDF + Char TF-IDF
# + Pair-Feature: response_a <VS> response_b
# + Numeric length features
# ============================================================

import argparse
import os
import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score

from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore", category=SyntaxWarning)

# ----------------------------
# 0) SETTINGS
# ----------------------------
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = Path(os.environ.get("KAGGLE_DATA_DIR", REPOSITORY_ROOT / "data"))
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"
OUT_SUBMISSION = REPOSITORY_ROOT / "submission.csv"

RANDOM_STATE = 42
VALID_SIZE = 0.10

# Lokales Debug/Speed
FAST_MODE = True          # True = schneller / weniger Features; False = "finaler" lokal
TRAIN_VERBOSE = 1         # 0 = still, 1 = zeigt Progress von saga (kann viel ausgeben)

# TF-IDF Größen
WORD_MAX_FEATURES = 20_000 if FAST_MODE else 40_000
CHAR_MAX_FEATURES = 25_000 if FAST_MODE else 80_000
CHAR_NGRAM_RANGE  = (3, 5)   if FAST_MODE else (3, 6)

# Logistic Regression
MAX_ITER = 800 if FAST_MODE else 4000
C_VALUE  = 2.0
TOL      = 1e-4

# Tie leicht runtergewichten
CLASS_WEIGHT = {0: 1.0, 1: 1.0, 2: 0.7}


# ----------------------------
# Logging Helpers
# ----------------------------
def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def fmt_seconds(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{s/60:.1f}min"
    return f"{s/3600:.2f}h"

def get_mem_mb():
    try:
        import psutil  # type: ignore
        p = psutil.Process(os.getpid())
        return p.memory_info().rss / (1024 * 1024)
    except Exception:
        return None

@contextmanager
def stage(name: str):
    start = time.time()
    mem0 = get_mem_mb()
    print(f"\n[{now_str()}] ▶ START: {name}")
    if mem0 is not None:
        print(f"   RAM: {mem0:.0f} MB")
    try:
        yield
    finally:
        dt = time.time() - start
        mem1 = get_mem_mb()
        print(f"[{now_str()}] ✅ END: {name}  | Dauer: {fmt_seconds(dt)}")
        if mem1 is not None:
            d = mem1 - (mem0 if mem0 is not None else mem1)
            print(f"   RAM: {mem1:.0f} MB (Δ {d:+.0f} MB)")

def sparse_info(name, X):
    nnz = X.nnz if hasattr(X, "nnz") else None
    if nnz is not None:
        dens = nnz / (X.shape[0] * X.shape[1])
        print(f"   {name}: shape={X.shape}, nnz={nnz:,}, density={dens:.8f}")
    else:
        print(f"   {name}: shape={X.shape}")


# ----------------------------
# Core Helpers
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

def text_len_words(s: str) -> int:
    return len(str(s).split())

def build_target(df: pd.DataFrame) -> np.ndarray:
    target_cols = ["winner_model_a", "winner_model_b", "winner_tie"]
    missing = [c for c in target_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Target-Spalten in train.csv: {missing}")
    return df[target_cols].values.argmax(axis=1)

def check_files():
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"train.csv nicht gefunden: {TRAIN_PATH}")
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"test.csv nicht gefunden: {TEST_PATH}")
    train_size_mb = os.path.getsize(TRAIN_PATH) / (1024 * 1024)
    test_size_mb  = os.path.getsize(TEST_PATH) / (1024 * 1024)
    print(f"train.csv Größe: {train_size_mb:.2f} MB")
    print(f"test.csv  Größe: {test_size_mb:.2f} MB")


def configure_from_cli():
    """Configure paths and resource limits without machine-specific constants."""
    global BASE_DIR, TRAIN_PATH, TEST_PATH, OUT_SUBMISSION
    global FAST_MODE, TRAIN_VERBOSE, WORD_MAX_FEATURES, CHAR_MAX_FEATURES
    global CHAR_NGRAM_RANGE, MAX_ITER

    parser = argparse.ArgumentParser(
        description="Train the TF-IDF baseline and create a Kaggle submission."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE_DIR,
        help="Directory containing train.csv and test.csv (default: ./data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_SUBMISSION,
        help="Submission CSV path (default: ./submission.csv).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the larger feature space and longer optimization run.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable LogisticRegression progress output.",
    )
    args = parser.parse_args()

    BASE_DIR = args.data_dir.resolve()
    TRAIN_PATH = BASE_DIR / "train.csv"
    TEST_PATH = BASE_DIR / "test.csv"
    OUT_SUBMISSION = args.output.resolve()
    FAST_MODE = not args.full
    TRAIN_VERBOSE = 0 if args.quiet else 1
    WORD_MAX_FEATURES = 20_000 if FAST_MODE else 40_000
    CHAR_MAX_FEATURES = 25_000 if FAST_MODE else 80_000
    CHAR_NGRAM_RANGE = (3, 5) if FAST_MODE else (3, 6)
    MAX_ITER = 800 if FAST_MODE else 4000


def main():
    print("=== Local LLM Preference V6 (logged + pair feature) ===")
    print(
        f"FAST_MODE={FAST_MODE} | WORD_MAX_FEATURES={WORD_MAX_FEATURES} | "
        f"CHAR_MAX_FEATURES={CHAR_MAX_FEATURES} | CHAR_NGRAM={CHAR_NGRAM_RANGE} | "
        f"MAX_ITER={MAX_ITER}"
    )
    check_files()

    with stage("Load CSV"):
        train = pd.read_csv(TRAIN_PATH)
        test  = pd.read_csv(TEST_PATH)
        print("Train shape:", train.shape)
        print("Test shape :", test.shape)

    required_text_cols = ["prompt", "response_a", "response_b"]
    for c in required_text_cols:
        if c not in train.columns:
            raise ValueError(f"Spalte '{c}' fehlt in train.csv")
        if c not in test.columns:
            raise ValueError(f"Spalte '{c}' fehlt in test.csv")
    if "id" not in test.columns:
        raise ValueError("Spalte 'id' fehlt in test.csv")

    with stage("Build target y"):
        y = build_target(train)
        unique, counts = np.unique(y, return_counts=True)
        for cls, cnt in zip(unique, counts):
            print(f"  Klasse {cls}: {cnt} ({cnt/len(y):.2%})")

    with stage("Parse text columns"):
        for df in (train, test):
            for col in required_text_cols:
                df[col] = df[col].apply(parse_text_cell).fillna("").astype(str)

    with stage("A/B Swap augmentation"):
        train_swapped = train.copy()
        train_swapped["response_a"], train_swapped["response_b"] = train["response_b"], train["response_a"]
        y_swapped = np.where(y == 0, 1, np.where(y == 1, 0, 2))

        train = pd.concat([train, train_swapped], axis=0).reset_index(drop=True)
        y = np.concatenate([y, y_swapped], axis=0)
        print("After augmentation Train shape:", train.shape)

    # ----------------------------
    # Pair feature (A <VS> B)
    # ----------------------------
    with stage("Build pair feature ab_pair"):
        train["ab_pair"] = train["response_a"] + " <VS> " + train["response_b"]
        test["ab_pair"]  = test["response_a"]  + " <VS> " + test["response_b"]
        print("Example ab_pair:", train["ab_pair"].iloc[0][:120].replace("\n", " ") + "...")

    # ----------------------------
    # TF-IDF
    # ----------------------------
    with stage("Fit WORD TF-IDF"):
        all_text_train = pd.concat(
            [train["prompt"], train["response_a"], train["response_b"], train["ab_pair"]],
            axis=0
        )
        word_vec = TfidfVectorizer(
            max_features=WORD_MAX_FEATURES,
            ngram_range=(1, 2),
            min_df=2
        )
        word_vec.fit(all_text_train)

    with stage("Fit CHAR TF-IDF"):
        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=CHAR_NGRAM_RANGE,
            min_df=3,
            max_features=CHAR_MAX_FEATURES
        )
        char_vec.fit(all_text_train)

    def transform_all(df: pd.DataFrame):
        # Word
        wp    = word_vec.transform(df["prompt"])
        wa    = word_vec.transform(df["response_a"])
        wb    = word_vec.transform(df["response_b"])
        wpair = word_vec.transform(df["ab_pair"])

        # Char
        cp    = char_vec.transform(df["prompt"])
        ca    = char_vec.transform(df["response_a"])
        cb    = char_vec.transform(df["response_b"])
        cpair = char_vec.transform(df["ab_pair"])

        return hstack([wp, wa, wb, wpair, cp, ca, cb, cpair]).tocsr()

    with stage("Transform texts (prompt/A/B/pair)"):
        X_text_train = transform_all(train)
        X_text_test  = transform_all(test)
        sparse_info("X_text_train", X_text_train)
        sparse_info("X_text_test ", X_text_test)

    with stage("Build numeric length features"):
        for df in (train, test):
            df["len_prompt"]  = df["prompt"].apply(text_len_words)
            df["len_a"]       = df["response_a"].apply(text_len_words)
            df["len_b"]       = df["response_b"].apply(text_len_words)
            df["len_diff_ab"] = df["len_a"] - df["len_b"]

        num_features = ["len_prompt", "len_a", "len_b", "len_diff_ab"]
        X_num_train = csr_matrix(train[num_features].values.astype(np.float32))
        X_num_test  = csr_matrix(test[num_features].values.astype(np.float32))
        sparse_info("X_num_train", X_num_train)
        sparse_info("X_num_test ", X_num_test)

    with stage("Stack all features"):
        X      = hstack([X_text_train, X_num_train]).tocsr()
        X_test = hstack([X_text_test,  X_num_test]).tocsr()
        sparse_info("X", X)
        sparse_info("X_test", X_test)

    with stage("Train/Val split"):
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y,
            test_size=VALID_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )
        print(f"Train size: {X_tr.shape[0]}, Val size: {X_val.shape[0]}")

    with stage("Fit LogisticRegression (validation model)"):
        clf = LogisticRegression(
            solver="saga",
            max_iter=MAX_ITER,
            tol=TOL,
            C=C_VALUE,
            class_weight=CLASS_WEIGHT,
            verbose=TRAIN_VERBOSE
        )
        clf.fit(X_tr, y_tr)

    with stage("Evaluate"):
        val_proba = clf.predict_proba(X_val)
        val_pred  = val_proba.argmax(axis=1)
        print(f"Validation Accuracy : {accuracy_score(y_val, val_pred):.4f}")
        print(f"Validation LogLoss  : {log_loss(y_val, val_proba):.4f}")

    with stage("Fit LogisticRegression (full model for submission)"):
        clf_full = LogisticRegression(
            solver="saga",
            max_iter=MAX_ITER,
            tol=TOL,
            C=C_VALUE,
            class_weight=CLASS_WEIGHT,
            verbose=TRAIN_VERBOSE
        )
        clf_full.fit(X, y)

    with stage("Predict + write submission"):
        proba_test = clf_full.predict_proba(X_test)
        submission = pd.DataFrame({
            "id": test["id"],
            "winner_model_a": proba_test[:, 0],
            "winner_model_b": proba_test[:, 1],
            "winner_tie":     proba_test[:, 2],
        })
        OUT_SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(OUT_SUBMISSION, index=False)
        print("Wrote:", OUT_SUBMISSION)
        print(submission.head())

    print("\nDONE.")


if __name__ == "__main__":
    configure_from_cli()
    main()
