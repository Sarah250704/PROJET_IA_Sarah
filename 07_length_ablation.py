"""
Étape 7 — Ablation : impact du biais de longueur.

Hypothèse : les très hauts scores (>99 %) du pipeline principal s'expliquent en
grande partie par l'écart de longueur entre textes humains (≈ 2342 caractères /
434 mots en moyenne) et textes IA (≈ 1251 caractères / 203 mots). Pour le tester,
on tronque chaque texte à N mots (N ∈ {100, 200, 300}) avant tout traitement,
puis on réévalue les meilleurs couples (embedding × modèle) du pipeline principal.

Sorties :
  - outputs/07_length_ablation.csv  : accuracy / F1 par (N, embedding, modèle)
  - outputs/07_length_ablation.png  : courbes F1 vs longueur tronquée
"""
from __future__ import annotations

import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from utils import DATA_DIR, OUTPUTS_DIR, RANDOM_STATE, load_dataset_csv

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper")

WORD_RE = re.compile(r"\S+")
TRUNCATION_LENGTHS = [100, 200, 300]


def truncate_to_words(text: str, n_words: int) -> str:
    """Garde les `n_words` premiers mots du texte (split sur espaces)."""
    words = WORD_RE.findall(str(text))
    return " ".join(words[:n_words])


def evaluate_combo(name_emb: str, name_clf: str, clf, Xtr, ytr, Xte, yte) -> dict:
    t0 = time.time()
    clf.fit(Xtr, ytr)
    yp = clf.predict(Xte)
    return {
        "embedding": name_emb,
        "model": name_clf,
        "accuracy": float(accuracy_score(yte, yp)),
        "precision": float(precision_score(yte, yp, zero_division=0)),
        "recall": float(recall_score(yte, yp, zero_division=0)),
        "f1": float(f1_score(yte, yp, zero_division=0)),
        "fit_time_s": float(time.time() - t0),
    }


def build_word2vec(tokens_train, tokens_test, size: int = 100):
    from gensim.models import Word2Vec

    model = Word2Vec(sentences=tokens_train, vector_size=size, window=5,
                     min_count=2, workers=4, epochs=10, sg=1, seed=RANDOM_STATE)

    def doc_vec(toks):
        vecs = [model.wv[t] for t in toks if t in model.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(size)

    Xtr = np.vstack([doc_vec(t) for t in tokens_train])
    Xte = np.vstack([doc_vec(t) for t in tokens_test])
    return Xtr, Xte


def build_sbert(texts_train, texts_test):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    Xtr = model.encode(list(texts_train), show_progress_bar=False,
                       batch_size=32, convert_to_numpy=True)
    Xte = model.encode(list(texts_test), show_progress_bar=False,
                       batch_size=32, convert_to_numpy=True)
    return Xtr, Xte


def run_for_length(n_words: int, df: pd.DataFrame) -> list[dict]:
    """Pipeline minimal sur des textes tronqués à `n_words` mots."""
    print(f"\n{'=' * 60}\n>>> Truncation à {n_words} mots\n{'=' * 60}")

    # 1. Tronque chaque texte
    df = df.copy()
    df["text_trunc"] = df["text"].map(lambda t: truncate_to_words(t, n_words))

    # Statistiques de contrôle : longueurs après troncature (doivent être ~égales)
    lens = df["text_trunc"].str.split().map(len)
    print(f"  Longueur mots après troncature : "
          f"min={lens.min()} med={int(lens.median())} max={lens.max()}")

    # 2. Split train/test stratifié (même seed que pipeline principal)
    idx = np.arange(len(df))
    y = df["label"].values
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, stratify=y,
                                       random_state=RANDOM_STATE)
    texts_train, texts_test = df["text_trunc"].values[idx_tr], df["text_trunc"].values[idx_te]
    y_train, y_test = y[idx_tr], y[idx_te]

    rows = []

    # 3a. BoW + LinearSVM / LogReg
    bow = CountVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    Xtr = bow.fit_transform(texts_train)
    Xte = bow.transform(texts_test)
    print(f"  BoW shape = {Xtr.shape}")
    for name, clf in [("LinearSVM", LinearSVC(random_state=RANDOM_STATE, max_iter=2000)),
                       ("LogReg", LogisticRegression(max_iter=1000, n_jobs=-1,
                                                     random_state=RANDOM_STATE))]:
        m = evaluate_combo("bow", name, clf, Xtr, y_train, Xte, y_test)
        m["n_words"] = n_words
        rows.append(m)
        print(f"    BoW + {name:9s}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

    # 3b. TF-IDF + LinearSVM / LogReg
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2,
                            sublinear_tf=True)
    Xtr = tfidf.fit_transform(texts_train)
    Xte = tfidf.transform(texts_test)
    print(f"  TF-IDF shape = {Xtr.shape}")
    for name, clf in [("LinearSVM", LinearSVC(random_state=RANDOM_STATE, max_iter=2000)),
                       ("LogReg", LogisticRegression(max_iter=1000, n_jobs=-1,
                                                     random_state=RANDOM_STATE))]:
        m = evaluate_combo("tfidf", name, clf, Xtr, y_train, Xte, y_test)
        m["n_words"] = n_words
        rows.append(m)
        print(f"    TF-IDF + {name:9s}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

    # 3c. Word2Vec (entraîné sur le corpus tronqué)
    # On tokenise simplement (split sur mots), pas de lemmatization ici pour rester
    # comparable au pipeline principal où Word2Vec utilisait les tokens lemmatisés.
    tokens_train = [WORD_RE.findall(t.lower()) for t in texts_train]
    tokens_test = [WORD_RE.findall(t.lower()) for t in texts_test]
    Xtr_w2v, Xte_w2v = build_word2vec(tokens_train, tokens_test)
    print(f"  Word2Vec shape = {Xtr_w2v.shape}")
    for name, clf in [("LinearSVM", LinearSVC(random_state=RANDOM_STATE, max_iter=2000)),
                       ("LogReg", LogisticRegression(max_iter=1000, n_jobs=-1,
                                                     random_state=RANDOM_STATE))]:
        m = evaluate_combo("word2vec", name, clf, Xtr_w2v, y_train, Xte_w2v, y_test)
        m["n_words"] = n_words
        rows.append(m)
        print(f"    Word2Vec + {name:9s}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

    # 3d. Sentence-BERT
    Xtr_s, Xte_s = build_sbert(texts_train, texts_test)
    print(f"  SBERT shape = {Xtr_s.shape}")
    for name, clf in [("LinearSVM", LinearSVC(random_state=RANDOM_STATE, max_iter=2000)),
                       ("LogReg", LogisticRegression(max_iter=1000, n_jobs=-1,
                                                     random_state=RANDOM_STATE))]:
        m = evaluate_combo("sbert", name, clf, Xtr_s, y_train, Xte_s, y_test)
        m["n_words"] = n_words
        rows.append(m)
        print(f"    SBERT + {name:9s}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

    return rows


def plot_ablation(df: pd.DataFrame):
    df = df.copy()
    df["combo"] = df["embedding"] + " + " + df["model"]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=df, x="n_words", y="f1", hue="combo",
                 marker="o", ax=ax)
    ax.set_xlabel("Nombre de mots conservés par texte")
    ax.set_ylabel("F1-score")
    ax.set_title("Impact du biais de longueur : F1 vs longueur tronquée")
    ax.set_ylim(0.5, 1.01)
    ax.legend(title="Embedding + Modèle", loc="lower right", fontsize=8)
    fig.savefig(OUTPUTS_DIR / "07_length_ablation.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_dataset_csv()
    print(f"Dataset chargé : {len(df)} textes (3000 humain / 3000 IA)")

    all_results = []
    for n in TRUNCATION_LENGTHS:
        all_results.extend(run_for_length(n, df))

    # Ajoute aussi la ligne "full" (pipeline principal) pour la comparaison
    full = pd.read_csv(OUTPUTS_DIR / "04_classification_results.csv")
    keep = full[full["model"].isin(["LinearSVM", "LogReg"]) &
                full["embedding"].isin(["bow", "tfidf", "word2vec", "sbert"])].copy()
    keep["n_words"] = -1  # sentinelle pour "full"
    keep = keep[["embedding", "model", "accuracy", "precision", "recall", "f1",
                 "fit_time_s", "n_words"]]
    full_results = pd.concat([keep, pd.DataFrame(all_results)], ignore_index=True)
    full_results["regime"] = full_results["n_words"].map(
        lambda n: "full" if n == -1 else f"{n} mots"
    )
    full_results = full_results.sort_values(["embedding", "model", "n_words"])

    out_csv = OUTPUTS_DIR / "07_length_ablation.csv"
    full_results.to_csv(out_csv, index=False)
    print(f"\n[OK] Résultats sauvegardés : {out_csv}")

    # Tableau pivot lisible (F1 par combo × longueur)
    pivot = (full_results.assign(combo=full_results["embedding"] + " + " + full_results["model"])
             .pivot_table(index="combo", columns="regime", values="f1"))
    cols_order = [c for c in ["100 mots", "200 mots", "300 mots", "full"] if c in pivot.columns]
    pivot = pivot[cols_order]
    print("\n=== F1 par combinaison × longueur ===")
    print(pivot.round(4).to_string())

    plot_ablation(pd.DataFrame(all_results))


if __name__ == "__main__":
    main()
