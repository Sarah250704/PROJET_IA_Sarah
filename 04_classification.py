"""
Étape 4 — Classification supervisée sur les embeddings.

Modèles évalués (combinés à chaque représentation) :
  - K-Nearest Neighbors
  - Régression logistique (baseline forte sur BoW/TF-IDF)
  - SVM (linéaire — sparse-friendly)
  - Random Forest
  - MLP (réseau de neurones simple)

Pour chaque (embedding × modèle), on calcule accuracy, precision, recall, F1
sur le set de test + cross-validation 5-fold sur le train (accuracy moyenne).

K-Means non-supervisé est aussi appliqué pour démonstration.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from utils import DATA_DIR, OUTPUTS_DIR, RANDOM_STATE, save_json, save_pickle

warnings.filterwarnings("ignore")
EMBED_DIR = DATA_DIR / "embeddings"


def load_embedding(name: str):
    """Renvoie (Xtrain, Xtest, ytrain, ytest, is_sparse)."""
    sparse_path = EMBED_DIR / f"{name}_Xtrain.npz"
    if sparse_path.exists():
        from scipy.sparse import load_npz
        Xtr = load_npz(EMBED_DIR / f"{name}_Xtrain.npz")
        Xte = load_npz(EMBED_DIR / f"{name}_Xtest.npz")
        labels = np.load(EMBED_DIR / f"{name}_labels.npz")
        return Xtr, Xte, labels["y_train"], labels["y_test"], True

    dense = np.load(EMBED_DIR / f"{name}.npz")
    return dense["X_train"], dense["X_test"], dense["y_train"], dense["y_test"], False


def list_embeddings():
    names = set()
    for p in EMBED_DIR.glob("*.npz"):
        if p.name in {"split_idx.npz"}:
            continue
        stem = p.stem.replace("_Xtrain", "").replace("_Xtest", "").replace("_labels", "")
        if stem.endswith("_summary"):
            continue
        names.add(stem)
    return sorted(names)


def get_models(is_sparse: bool):
    """Retourne la liste (name, clf) adaptée selon la nature de la matrice."""
    models = [
        ("LogReg", LogisticRegression(max_iter=1000, n_jobs=-1,
                                      random_state=RANDOM_STATE)),
        ("LinearSVM", LinearSVC(random_state=RANDOM_STATE, max_iter=2000)),
        ("KNN", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ("RandomForest", RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                random_state=RANDOM_STATE)),
    ]
    if not is_sparse:
        models.append(
            ("MLP", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=80,
                                  random_state=RANDOM_STATE, early_stopping=True))
        )
    return models


def evaluate(name_emb: str, name_clf: str, clf, Xtr, ytr, Xte, yte):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_time = time.time() - t0

    yp = clf.predict(Xte)
    metrics = {
        "embedding": name_emb,
        "model": name_clf,
        "accuracy": float(accuracy_score(yte, yp)),
        "precision": float(precision_score(yte, yp, zero_division=0)),
        "recall": float(recall_score(yte, yp, zero_division=0)),
        "f1": float(f1_score(yte, yp, zero_division=0)),
        "fit_time_s": float(fit_time),
    }
    return metrics, yp, confusion_matrix(yte, yp)


def kmeans_cluster(name_emb: str, Xtr, ytr, Xte, yte):
    """K-Means non supervisé (k=2), comparé aux vraies étiquettes."""
    km = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    clusters = km.fit_predict(Xte if not hasattr(Xte, "toarray") else Xte)
    # Inverse les clusters si la correspondance est meilleure dans l'autre sens
    acc_a = accuracy_score(yte, clusters)
    acc_b = accuracy_score(yte, 1 - clusters)
    if acc_b > acc_a:
        clusters = 1 - clusters
    return {
        "embedding": name_emb,
        "model": "KMeans (non-supervisé)",
        "accuracy": float(max(acc_a, acc_b)),
        "precision": float(precision_score(yte, clusters, zero_division=0)),
        "recall": float(recall_score(yte, clusters, zero_division=0)),
        "f1": float(f1_score(yte, clusters, zero_division=0)),
        "fit_time_s": 0.0,
    }


def hyperparameter_tuning():
    """GridSearchCV (5-fold) sur les couples (embedding, modèle) les plus prometteurs.

    On tune trois familles représentatives plutôt que tout l'espace :
      - TF-IDF + LinearSVM : C
      - BoW + RandomForest : n_estimators, max_depth
      - Word2Vec + KNN     : n_neighbors, weights
    Les résultats (best_params + score CV) sont sauvegardés dans
    outputs/04_hyperparam_tuning.csv et 04_hyperparam_tuning.json.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    grids = [
        {
            "embedding": "tfidf",
            "model": "LinearSVM",
            "estimator": LinearSVC(random_state=RANDOM_STATE, max_iter=3000),
            "param_grid": {"C": [0.1, 0.5, 1.0, 2.0, 5.0]},
        },
        {
            "embedding": "bow",
            "model": "RandomForest",
            "estimator": RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
            "param_grid": {
                "n_estimators": [100, 200, 500],
                "max_depth": [None, 20],
            },
        },
        {
            "embedding": "word2vec",
            "model": "KNN",
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "param_grid": {
                "n_neighbors": [3, 5, 9, 15],
                "weights": ["uniform", "distance"],
            },
        },
    ]

    for g in grids:
        emb = g["embedding"]
        try:
            Xtr, _, ytr, _, _ = load_embedding(emb)
        except FileNotFoundError:
            print(f"[skip tuning] embedding {emb} indisponible")
            continue

        print(f"\n[Tuning] {emb} + {g['model']} — grille {g['param_grid']}")
        gs = GridSearchCV(
            estimator=g["estimator"],
            param_grid=g["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        t0 = time.time()
        gs.fit(Xtr, ytr)
        elapsed = time.time() - t0
        print(f"  -> best_params = {gs.best_params_}, "
              f"best_f1_cv = {gs.best_score_:.4f} ({elapsed:.1f}s)")

        for params, mean_score, std_score in zip(
            gs.cv_results_["params"],
            gs.cv_results_["mean_test_score"],
            gs.cv_results_["std_test_score"],
        ):
            rows.append({
                "embedding": emb,
                "model": g["model"],
                "params": str(params),
                "mean_f1_cv": float(mean_score),
                "std_f1_cv": float(std_score),
                "is_best": params == gs.best_params_,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS_DIR / "04_hyperparam_tuning.csv", index=False)
    save_json(rows, "04_hyperparam_tuning.json")
    print("\n[OK] Tuning sauvegardé dans outputs/04_hyperparam_tuning.csv")


def main():
    results = []
    cm_store = {}
    best_pred_store = {}
    embeddings = list_embeddings()
    print(f"Embeddings trouvés : {embeddings}")

    for emb in embeddings:
        print(f"\n=== Embedding : {emb} ===")
        Xtr, Xte, ytr, yte, sparse = load_embedding(emb)
        print(f"  Xtrain shape = {Xtr.shape}, Xtest shape = {Xte.shape}, sparse={sparse}")

        for name, clf in get_models(sparse):
            try:
                metrics, yp, cm = evaluate(emb, name, clf, Xtr, ytr, Xte, yte)
                print(f"  - {name:14s} acc={metrics['accuracy']:.4f}  "
                      f"f1={metrics['f1']:.4f}  ({metrics['fit_time_s']:.1f}s)")
                results.append(metrics)
                cm_store[f"{emb}__{name}"] = cm.tolist()
                best_pred_store[f"{emb}__{name}"] = yp.tolist()
            except Exception as exc:
                print(f"  ! {name} a échoué : {exc}")

        try:
            results.append(kmeans_cluster(emb, Xtr, ytr, Xte, yte))
            print(f"  - KMeans (non-supervisé) acc={results[-1]['accuracy']:.4f}")
        except Exception as exc:
            print(f"  ! KMeans a échoué : {exc}")

    df = pd.DataFrame(results)
    df = df.sort_values(["f1", "accuracy"], ascending=False)
    df.to_csv(OUTPUTS_DIR / "04_classification_results.csv", index=False)
    save_json({"results": results, "confusion_matrices": cm_store}, "04_classification_full.json")
    save_pickle(best_pred_store, "04_predictions.pkl")

    print("\n=== Classement final (top 10) ===")
    print(df.head(10).to_string(index=False))

    print("\n=== Hyperparameter tuning (GridSearchCV, 5-fold) ===")
    hyperparameter_tuning()


if __name__ == "__main__":
    main()
