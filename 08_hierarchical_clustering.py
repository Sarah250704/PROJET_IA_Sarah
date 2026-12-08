"""
Étape 8 — Clustering hiérarchique (AgglomerativeClustering, n_clusters=2)
sur les embeddings denses, comparé aux vraies étiquettes.

Sorties :
  - outputs/08_hierarchical_results.csv
  - outputs/08_dendrogram.png
"""
from __future__ import annotations

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

from utils import DATA_DIR, OUTPUTS_DIR, RANDOM_STATE, save_fig

warnings.filterwarnings("ignore")
EMBED_DIR = DATA_DIR / "embeddings"

DENSE_EMBEDDINGS = ["word2vec", "doc2vec", "glove", "sbert"]
LINKAGES = ["ward", "average"]


def load_dense(name: str):
    arr = np.load(EMBED_DIR / f"{name}.npz")
    return arr["X_train"], arr["X_test"], arr["y_train"], arr["y_test"]


def cluster_metrics(y_true, y_pred):
    """Aligne les clusters sur les labels (flip si meilleur), puis métriques."""
    acc_a = accuracy_score(y_true, y_pred)
    acc_b = accuracy_score(y_true, 1 - y_pred)
    if acc_b > acc_a:
        y_pred = 1 - y_pred
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_agglomerative(name: str, linkage_str: str):
    Xtr, Xte, ytr, yte = load_dense(name)
    print(f"[{name} | linkage={linkage_str}] X_test shape = {Xte.shape}")
    model = AgglomerativeClustering(n_clusters=2, linkage=linkage_str)
    t0 = time.time()
    clusters = model.fit_predict(Xte)
    elapsed = time.time() - t0
    metrics = cluster_metrics(yte, clusters)
    metrics.update({
        "embedding": name,
        "linkage": linkage_str,
        "fit_time_s": float(elapsed),
        "n_samples": int(Xte.shape[0]),
    })
    print(f"  acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}  ({elapsed:.1f}s)")
    return metrics


def plot_dendrogram(name: str = "sbert", n_samples: int = 80):
    """Dendrogramme sur un sous-échantillon équilibré (lisibilité)."""
    Xtr, Xte, ytr, yte = load_dense(name)
    rng = np.random.RandomState(RANDOM_STATE)
    idx_h = rng.choice(np.where(yte == 0)[0], size=n_samples // 2, replace=False)
    idx_a = rng.choice(np.where(yte == 1)[0], size=n_samples // 2, replace=False)
    idx = np.concatenate([idx_h, idx_a])
    X_sub = Xte[idx]
    y_sub = yte[idx]

    Z = linkage(X_sub, method="ward")
    fig, ax = plt.subplots(figsize=(14, 6))
    labels = [f"H{i}" if y == 0 else f"A{i}" for i, y in enumerate(y_sub)]
    dendrogram(Z, labels=labels, leaf_font_size=7,
               color_threshold=0.7 * np.max(Z[:, 2]))
    ax.set_title(f"Dendrogramme — {name.upper()} (ward, n={n_samples} échantillons équilibrés)")
    ax.set_xlabel("Échantillons (H = humain, A = IA)")
    ax.set_ylabel("Distance (ward)")
    plt.tight_layout()
    save_fig(fig, "08_dendrogram.png")
    plt.close(fig)
    print(f"[OK] Dendrogramme sauvegardé : outputs/08_dendrogram.png ({n_samples} échantillons {name})")


def main():
    results = []
    for emb in DENSE_EMBEDDINGS:
        for link in LINKAGES:
            try:
                results.append(run_agglomerative(emb, link))
            except FileNotFoundError:
                print(f"[skip] embedding {emb} absent dans {EMBED_DIR}")
            except Exception as exc:
                print(f"[error] {emb} / {link} : {exc}")

    df = pd.DataFrame(results).sort_values(["f1", "accuracy"], ascending=False)
    out_csv = OUTPUTS_DIR / "08_hierarchical_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Résultats sauvegardés : {out_csv}")
    print(df.to_string(index=False))

    print("\n=== Dendrogramme illustratif ===")
    plot_dendrogram("sbert", n_samples=80)


if __name__ == "__main__":
    main()
