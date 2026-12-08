"""
Étape 5 — Analyse des résultats et visualisation.

Produit :
  - Tableau comparatif accuracy/precision/recall/F1 par (embedding, modèle)
  - Heatmap des F1
  - Matrices de confusion pour la meilleure combinaison
  - Projections 2D (PCA et t-SNE) du meilleur embedding
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils import DATA_DIR, OUTPUTS_DIR, save_fig

EMBED_DIR = DATA_DIR / "embeddings"
sns.set_theme(style="whitegrid", context="paper")


def load_results() -> pd.DataFrame:
    return pd.read_csv(OUTPUTS_DIR / "04_classification_results.csv")


def plot_heatmap_f1(df: pd.DataFrame):
    pivot = df.pivot_table(index="embedding", columns="model", values="f1")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax,
                cbar_kws={"label": "F1-score"})
    ax.set_title("F1 par (embedding × modèle)")
    save_fig(fig, "05_heatmap_f1.png")
    plt.close(fig)


def plot_metric_bars(df: pd.DataFrame):
    top = df.sort_values("f1", ascending=False).head(10).copy()
    top["combo"] = top["embedding"] + " + " + top["model"]
    melt = top.melt(id_vars="combo",
                    value_vars=["accuracy", "precision", "recall", "f1"],
                    var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=melt, y="combo", x="score", hue="metric", ax=ax)
    ax.set_title("Top 10 combinaisons embedding × modèle")
    ax.set_xlim(0, 1.0)
    save_fig(fig, "05_top10_metrics.png")
    plt.close(fig)


def plot_confusion_matrices(df: pd.DataFrame):
    with open(OUTPUTS_DIR / "04_classification_full.json", encoding="utf-8") as f:
        full = json.load(f)
    cms = full["confusion_matrices"]

    # Meilleure combo par embedding
    best_per_emb = (df.sort_values("f1", ascending=False)
                    .groupby("embedding").head(1))
    n = len(best_per_emb)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax, (_, row) in zip(axes.flat, best_per_emb.iterrows()):
        key = f"{row['embedding']}__{row['model']}"
        if key not in cms:
            continue
        cm = np.array(cms[key])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Humain", "IA"], yticklabels=["Humain", "IA"])
        ax.set_title(f"{row['embedding']} + {row['model']}\nF1={row['f1']:.3f}")
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    # Cache les axes inutilisés
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, "05_confusion_matrices.png")
    plt.close(fig)


def load_embedding_dense(name: str):
    """Charge un embedding en dense (pour la viz)."""
    sparse_path = EMBED_DIR / f"{name}_Xtrain.npz"
    if sparse_path.exists():
        from scipy.sparse import load_npz
        Xtr = load_npz(EMBED_DIR / f"{name}_Xtrain.npz")
        Xte = load_npz(EMBED_DIR / f"{name}_Xtest.npz")
        labels = np.load(EMBED_DIR / f"{name}_labels.npz")
        # Pour la viz on densifie un échantillon (PCA/t-SNE supportent mal le très haute dim)
        return Xtr.toarray(), Xte.toarray(), labels["y_train"], labels["y_test"]

    dense = np.load(EMBED_DIR / f"{name}.npz")
    return dense["X_train"], dense["X_test"], dense["y_train"], dense["y_test"]


def projections(best_embedding: str, max_points: int = 1500):
    Xtr, Xte, ytr, yte = load_embedding_dense(best_embedding)
    X = np.vstack([Xtr, Xte])
    y = np.concatenate([ytr, yte])
    if len(X) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), max_points, replace=False)
        X, y = X[idx], y[idx]

    # PCA en premier (réduit avant t-SNE quand la dim est grande)
    if X.shape[1] > 50:
        X = PCA(n_components=50, random_state=42).fit_transform(X)

    pca2 = PCA(n_components=2, random_state=42).fit_transform(X)
    tsne2 = TSNE(n_components=2, random_state=42, perplexity=30,
                 init="pca", max_iter=1000).fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, proj, name in zip(axes, [pca2, tsne2], ["PCA", "t-SNE"]):
        for label, color, marker in [(0, "tab:blue", "o"), (1, "tab:red", "^")]:
            m = y == label
            ax.scatter(proj[m, 0], proj[m, 1], s=10, alpha=0.5,
                       label=("Humain" if label == 0 else "IA"),
                       color=color, marker=marker)
        ax.set_title(f"{name} — {best_embedding}")
        ax.legend()
    save_fig(fig, "05_projections_2D.png")
    plt.close(fig)


def main():
    df = load_results()
    plot_heatmap_f1(df)
    plot_metric_bars(df)
    plot_confusion_matrices(df)

    best = df.sort_values("f1", ascending=False).iloc[0]
    print(f"Meilleure combinaison : {best['embedding']} + {best['model']} "
          f"(F1 = {best['f1']:.3f})")
    projections(best["embedding"])
    print(f"[OK] Visualisations sauvegardées dans {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
