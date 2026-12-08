"""
Étape 1 — Analyse exploratoire du dataset.

Production des statistiques demandées par la consigne :
- Nombre d'échantillons et distribution des classes
- Distribution de la longueur des textes (caractères, mots)
- Richesse du vocabulaire (taille du vocab, ratio type/token TTR)
- Mots les plus fréquents par classe
- Détection d'anomalies (doublons, textes trop courts)
"""
from __future__ import annotations

import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import OUTPUTS_DIR, load_dataset_csv, save_fig, save_json

sns.set_theme(style="whitegrid", palette="muted")
WORD_RE = re.compile(r"[A-Za-z']+")


def basic_stats(df: pd.DataFrame) -> dict:
    stats = {
        "n_samples": int(len(df)),
        "n_human": int((df["label"] == 0).sum()),
        "n_ai": int((df["label"] == 1).sum()),
        "n_duplicates": int(df["text"].duplicated().sum()),
        "class_balance_ratio": float((df["label"] == 1).mean()),
    }
    return stats


def length_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["n_chars"] = df["text"].str.len()
    df["n_words"] = df["text"].apply(lambda t: len(WORD_RE.findall(t)))
    return df


def vocab_stats(df: pd.DataFrame) -> dict:
    out = {}
    for label, name in [(0, "human"), (1, "ai")]:
        tokens = []
        for t in df.loc[df["label"] == label, "text"]:
            tokens.extend(WORD_RE.findall(t.lower()))
        n_tokens = len(tokens)
        n_types = len(set(tokens))
        ttr = n_types / n_tokens if n_tokens else 0.0
        most_common = Counter(tokens).most_common(20)
        out[name] = {
            "n_tokens": int(n_tokens),
            "n_types": int(n_types),
            "type_token_ratio": float(ttr),
            "top20": most_common,
        }
    return out


def plot_class_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["label"].map({0: "Humain", 1: "IA"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title("Distribution des classes")
    ax.set_ylabel("Nombre d'échantillons")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.01 * counts.max(), str(v), ha="center")
    save_fig(fig, "01_class_distribution.png")
    plt.close(fig)


def plot_length_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="n_chars", hue=df["label"].map({0: "Humain", 1: "IA"}),
                 bins=50, ax=axes[0], element="step", stat="density", common_norm=False)
    axes[0].set_title("Distribution du nombre de caractères")
    axes[0].set_xlim(0, df["n_chars"].quantile(0.99))

    sns.histplot(data=df, x="n_words", hue=df["label"].map({0: "Humain", 1: "IA"}),
                 bins=50, ax=axes[1], element="step", stat="density", common_norm=False)
    axes[1].set_title("Distribution du nombre de mots")
    axes[1].set_xlim(0, df["n_words"].quantile(0.99))

    save_fig(fig, "01_length_distributions.png")
    plt.close(fig)


def plot_top_words(vocab: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (name, label) in zip(axes, [("human", "Humain"), ("ai", "IA")]):
        top = vocab[name]["top20"][:15]
        words = [w for w, _ in top]
        counts = [c for _, c in top]
        sns.barplot(x=counts, y=words, ax=ax)
        ax.set_title(f"Top 15 mots — {label}")
        ax.set_xlabel("Fréquence")
    save_fig(fig, "01_top_words_by_class.png")
    plt.close(fig)


def main():
    df = load_dataset_csv()
    print(f"Dataset : {len(df)} lignes")

    stats = basic_stats(df)
    df_len = length_stats(df)

    stats["length_global"] = {
        "chars_mean": float(df_len["n_chars"].mean()),
        "chars_median": float(df_len["n_chars"].median()),
        "words_mean": float(df_len["n_words"].mean()),
        "words_median": float(df_len["n_words"].median()),
    }
    length_per_class = (df_len.groupby("label")[["n_chars", "n_words"]]
                        .agg(["mean", "median", "std"]).round(2))
    # Aplatit le MultiIndex de colonnes (("n_chars","mean") → "n_chars_mean") pour JSON
    length_per_class.columns = [f"{a}_{b}" for a, b in length_per_class.columns]
    length_per_class.index = length_per_class.index.map({0: "human", 1: "ai"})
    stats["length_per_class"] = length_per_class.to_dict(orient="index")

    vocab = vocab_stats(df)
    stats["vocab"] = {k: {kk: vv for kk, vv in v.items() if kk != "top20"}
                      for k, v in vocab.items()}

    save_json(stats, "01_dataset_stats.json")
    print("Statistiques de base :", {k: v for k, v in stats.items() if not isinstance(v, dict)})

    plot_class_distribution(df)
    plot_length_distributions(df_len)
    plot_top_words(vocab)
    print(f"[OK] Figures et stats sauvegardées dans {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
