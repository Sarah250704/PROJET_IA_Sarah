"""
Étape 3 — Génération de plusieurs représentations vectorielles des textes.

Embeddings comparés :
  1. Bag-of-Words (BoW)        — Scikit-learn CountVectorizer
  2. TF-IDF                    — Scikit-learn TfidfVectorizer
  3. Word2Vec (moyenne)        — Gensim, entraîné sur le corpus
  4. Doc2Vec                   — Gensim, vecteur par document
  5. GloVe (moyenne)           — vecteurs pré-entraînés glove-wiki-gigaword-100
  6. Sentence-BERT (MiniLM)    — sentence-transformers, vecteurs contextuels
  7. RoBERTa (distil)          — sentence-transformers/all-distilroberta-v1

Chaque représentation est sauvegardée sous data/embeddings/<nom>.npz avec
les labels alignés. Le split train/test est figé pour permettre la comparaison.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

from utils import DATA_DIR, RANDOM_STATE

EMBED_DIR = DATA_DIR / "embeddings"
EMBED_DIR.mkdir(exist_ok=True)


def load_clean() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "dataset_clean.csv")


def save_npz(name: str, X_train, X_test, y_train, y_test, sparse: bool = False):
    path = EMBED_DIR / f"{name}.npz"
    if sparse:
        from scipy.sparse import save_npz as _save_sparse
        _save_sparse(EMBED_DIR / f"{name}_Xtrain.npz", X_train)
        _save_sparse(EMBED_DIR / f"{name}_Xtest.npz", X_test)
        np.savez(EMBED_DIR / f"{name}_labels.npz", y_train=y_train, y_test=y_test)
    else:
        np.savez(path, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print(f"  [save] {name} : Xtrain {X_train.shape}, Xtest {X_test.shape}")


def run_bow(texts_train, texts_test, y_train, y_test):
    t0 = time.time()
    vec = CountVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    Xtr = vec.fit_transform(texts_train)
    Xte = vec.transform(texts_test)
    elapsed = time.time() - t0
    save_npz("bow", Xtr, Xte, y_train, y_test, sparse=True)
    return {"name": "BoW", "dim": Xtr.shape[1], "time_s": elapsed}


def run_tfidf(texts_train, texts_test, y_train, y_test):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True)
    Xtr = vec.fit_transform(texts_train)
    Xte = vec.transform(texts_test)
    elapsed = time.time() - t0
    save_npz("tfidf", Xtr, Xte, y_train, y_test, sparse=True)
    return {"name": "TF-IDF", "dim": Xtr.shape[1], "time_s": elapsed}


def run_word2vec(tokens_train, tokens_test, y_train, y_test, size: int = 100):
    from gensim.models import Word2Vec

    t0 = time.time()
    model = Word2Vec(sentences=tokens_train, vector_size=size, window=5,
                     min_count=2, workers=4, epochs=10, sg=1, seed=RANDOM_STATE)

    def doc_vec(tokens):
        vecs = [model.wv[t] for t in tokens if t in model.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(size)

    Xtr = np.vstack([doc_vec(toks) for toks in tokens_train])
    Xte = np.vstack([doc_vec(toks) for toks in tokens_test])
    elapsed = time.time() - t0
    save_npz("word2vec", Xtr, Xte, y_train, y_test)
    return {"name": "Word2Vec", "dim": size, "time_s": elapsed}


def run_doc2vec(tokens_train, tokens_test, y_train, y_test, size: int = 100):
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument

    t0 = time.time()
    tagged = [TaggedDocument(toks, [i]) for i, toks in enumerate(tokens_train)]
    model = Doc2Vec(documents=tagged, vector_size=size, window=5, min_count=2,
                    workers=4, epochs=20, dm=1, seed=RANDOM_STATE)

    Xtr = np.vstack([model.infer_vector(toks) for toks in tokens_train])
    Xte = np.vstack([model.infer_vector(toks) for toks in tokens_test])
    elapsed = time.time() - t0
    save_npz("doc2vec", Xtr, Xte, y_train, y_test)
    return {"name": "Doc2Vec", "dim": size, "time_s": elapsed}


def run_glove(tokens_train, tokens_test, y_train, y_test):
    """GloVe pré-entraîné (glove-wiki-gigaword-100) — moyenne des vecteurs par doc."""
    import gensim.downloader as gloader

    t0 = time.time()
    kv = gloader.load("glove-wiki-gigaword-100")
    size = kv.vector_size

    def doc_vec(tokens):
        vecs = [kv[t] for t in tokens if t in kv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(size, dtype=np.float32)

    Xtr = np.vstack([doc_vec(toks) for toks in tokens_train])
    Xte = np.vstack([doc_vec(toks) for toks in tokens_test])
    elapsed = time.time() - t0
    save_npz("glove", Xtr, Xte, y_train, y_test)
    return {"name": "GloVe (wiki-gigaword-100)", "dim": size, "time_s": elapsed}


def run_sbert(texts_train, texts_test, y_train, y_test):
    """Sentence-BERT (MiniLM) — embeddings contextuels denses."""
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    Xtr = model.encode(list(texts_train), show_progress_bar=True, batch_size=32,
                       convert_to_numpy=True)
    Xte = model.encode(list(texts_test), show_progress_bar=True, batch_size=32,
                       convert_to_numpy=True)
    elapsed = time.time() - t0
    save_npz("sbert", Xtr, Xte, y_train, y_test)
    return {"name": "Sentence-BERT (MiniLM)", "dim": Xtr.shape[1], "time_s": elapsed}


def run_roberta(texts_train, texts_test, y_train, y_test):
    """RoBERTa (distil) via sentence-transformers — vecteurs contextuels."""
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/all-distilroberta-v1")
    Xtr = model.encode(list(texts_train), show_progress_bar=True, batch_size=16,
                       convert_to_numpy=True)
    Xte = model.encode(list(texts_test), show_progress_bar=True, batch_size=16,
                       convert_to_numpy=True)
    elapsed = time.time() - t0
    save_npz("roberta", Xtr, Xte, y_train, y_test)
    return {"name": "RoBERTa (distil)", "dim": Xtr.shape[1], "time_s": elapsed}


def main():
    df = load_clean()
    df["tokens"] = df["text_lemma"].fillna("").map(str.split)
    df["text_lemma"] = df["text_lemma"].fillna("")

    X_text = df["text_lemma"].values
    X_tokens = df["tokens"].values
    y = df["label"].values

    idx = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, stratify=y,
                                       random_state=RANDOM_STATE)
    np.savez(EMBED_DIR / "split_idx.npz", idx_train=idx_tr, idx_test=idx_te)

    texts_train, texts_test = X_text[idx_tr], X_text[idx_te]
    tokens_train, tokens_test = list(X_tokens[idx_tr]), list(X_tokens[idx_te])
    y_train, y_test = y[idx_tr], y[idx_te]

    summary = []
    print("== BoW ==")
    summary.append(run_bow(texts_train, texts_test, y_train, y_test))
    print("== TF-IDF ==")
    summary.append(run_tfidf(texts_train, texts_test, y_train, y_test))
    print("== Word2Vec ==")
    summary.append(run_word2vec(tokens_train, tokens_test, y_train, y_test))
    print("== Doc2Vec ==")
    summary.append(run_doc2vec(tokens_train, tokens_test, y_train, y_test))
    try:
        print("== GloVe ==")
        summary.append(run_glove(tokens_train, tokens_test, y_train, y_test))
    except Exception as exc:
        print(f"[!] GloVe non disponible : {exc}")
    try:
        print("== Sentence-BERT ==")
        summary.append(run_sbert(df["text"].values[idx_tr], df["text"].values[idx_te],
                                 y_train, y_test))
    except Exception as exc:
        print(f"[!] SBERT non disponible : {exc}")
    try:
        print("== RoBERTa ==")
        summary.append(run_roberta(df["text"].values[idx_tr], df["text"].values[idx_te],
                                   y_train, y_test))
    except Exception as exc:
        print(f"[!] RoBERTa non disponible : {exc}")

    pd.DataFrame(summary).to_csv(EMBED_DIR / "embeddings_summary.csv", index=False)
    print("\n[OK] Embeddings générés :")
    print(pd.DataFrame(summary))


if __name__ == "__main__":
    main()
