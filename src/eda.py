"""Exploratory analysis for the LLM preference training set."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def model_statistics(train: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """Return match, win and tie statistics for the most frequent models."""
    combined = pd.concat([train["model_a"], train["model_b"]])
    models = combined.value_counts().head(top_n).index
    rows = []
    for model in models:
        matches = train[(train["model_a"] == model) | (train["model_b"] == model)]
        wins = (
            ((matches["model_a"] == model) & (matches["winner_model_a"] == 1)).sum()
            + ((matches["model_b"] == model) & (matches["winner_model_b"] == 1)).sum()
        )
        ties = (matches["winner_tie"] == 1).sum()
        rows.append(
            {
                "model": model,
                "matches": len(matches),
                "wins": int(wins),
                "ties": int(ties),
                "win_rate": wins / len(matches),
                "tie_rate": ties / len(matches),
            }
        )
    return pd.DataFrame(rows).sort_values("matches", ascending=False)


def head_to_head(train: pd.DataFrame, models: list[str]) -> np.ndarray:
    """Build a pairwise win-rate matrix; ties and unseen matchups remain NaN."""
    index = {model: i for i, model in enumerate(models)}
    wins = np.zeros((len(models), len(models)), dtype=int)
    for row in train.itertuples(index=False):
        if row.model_a not in index or row.model_b not in index or row.winner_tie == 1:
            continue
        winner, loser = (
            (row.model_a, row.model_b)
            if row.winner_model_a == 1
            else (row.model_b, row.model_a)
        )
        wins[index[winner], index[loser]] += 1

    rates = np.full(wins.shape, np.nan)
    for i in range(len(models)):
        for j in range(len(models)):
            total = wins[i, j] + wins[j, i]
            if i != j and total:
                rates[i, j] = wins[i, j] / total
    return rates


def save_plots(train: pd.DataFrame, stats: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    models = stats["model"].tolist()

    for column, title, ylabel in (
        ("matches", "Matches of the most frequent LLMs", "Matches"),
        ("win_rate", "Observed win rate", "Win rate"),
        ("tie_rate", "Observed tie rate", "Tie rate"),
    ):
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(models, stats[column])
        ax.set(title=title, ylabel=ylabel)
        ax.tick_params(axis="x", rotation=75)
        fig.tight_layout()
        fig.savefig(output_dir / f"{column}.png", dpi=160)
        plt.close(fig)

    matrix = head_to_head(train, models)
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, interpolation="nearest", aspect="auto")
    fig.colorbar(image, ax=ax, label="Row model win rate")
    ax.set_xticks(np.arange(len(models)), models, rotation=90)
    ax.set_yticks(np.arange(len(models)), models)
    ax.set_title("Head-to-head win rate")
    fig.tight_layout()
    fig.savefig(output_dir / "head_to_head.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eda"))
    parser.add_argument("--top-n", type=int, default=30)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    stats = model_statistics(train, args.top_n)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output_dir / "model_statistics.csv", index=False)
    save_plots(train, stats, args.output_dir)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
