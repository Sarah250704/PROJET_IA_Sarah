"""
Interface Streamlit — démo du détecteur de textes IA.

Lancement :
    streamlit run app.py
"""
from __future__ import annotations

import importlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUTS_DIR / "best_model.pkl"
CLEAN_CSV = DATA_DIR / "dataset_clean.csv"

_prep = importlib.import_module("02_preprocessing")


@st.cache_resource
def load_or_train_model():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        return data["vec"], data["clf"]

    if not CLEAN_CSV.exists():
        st.error(f"{CLEAN_CSV} introuvable. Lance d'abord 00_load_dataset.py "
                 "et 02_preprocessing.py.")
        st.stop()

    with st.spinner("Entraînement du modèle..."):
        df = pd.read_csv(CLEAN_CSV)
        X = df["text_lemma"].fillna("").values
        y = df["label"].values
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2,
                              sublinear_tf=True)
        Xv = vec.fit_transform(X)
        clf = LinearSVC(random_state=42, max_iter=2000)
        clf.fit(Xv, y)
        OUTPUTS_DIR.mkdir(exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"vec": vec, "clf": clf}, f)
    return vec, clf


def predict(text: str, vec, clf):
    cleaned = _prep.clean_text(text)
    tokens = _prep.tokenize_and_lemmatize(cleaned)
    lemma = " ".join(tokens)
    Xv = vec.transform([lemma])
    score = float(clf.decision_function(Xv)[0])
    proba_ai = 1.0 / (1.0 + np.exp(-score))
    return int(score > 0), proba_ai, lemma, score, Xv


def top_contributions(Xv, vec, clf, k: int = 10):
    """Renvoie les mots qui ont le plus contribué à la décision.

    Pour un SVM linéaire, la contribution d'une feature i au score final est
    simplement coef[i] * tfidf_value[i]. On trie par contribution signée.
    """
    coefs = clf.coef_.ravel()
    indices = Xv.nonzero()[1]
    values = Xv.data
    contribs = coefs[indices] * values

    feature_names = vec.get_feature_names_out()
    pairs = sorted(
        [(feature_names[i], float(c)) for i, c in zip(indices, contribs)],
        key=lambda x: x[1],
    )
    top_human = [(w, c) for w, c in pairs if c < 0][:k]
    top_ai = [(w, c) for w, c in pairs[::-1] if c > 0][:k]
    return top_human, top_ai


EXAMPLES = {
    "— choisir un exemple —": "",
    "Essai ChatGPT": (
        "Education plays a fundamental role in shaping individuals and society as a whole. "
        "It empowers people with the knowledge, skills, and critical thinking abilities "
        "necessary to navigate an increasingly complex world. Moreover, education fosters "
        "personal growth by encouraging curiosity, creativity, and lifelong learning. "
        "Furthermore, an educated population contributes significantly to economic development "
        "and social progress. In conclusion, education is not merely a personal asset but a "
        "cornerstone of human development."
    ),
    "Essai étudiant": (
        "education is important because without it we couldn't really do anything in life. "
        "like my parents always told me that school is the most important thing and i need "
        "to focus on it even if its boring sometimes. i think people who study get better "
        "jobs but its not always true bc i know some ppl who didnt finish school and they "
        "have good jobs too. anyway you should try your best i guess thats my opinion."
    ),
    "Texte IA argumentatif": (
        "In today's rapidly evolving digital landscape, artificial intelligence has emerged "
        "as a transformative force across numerous industries. Furthermore, it is essential "
        "to recognize the significant implications of these advancements for society as a whole. "
        "Additionally, these technologies offer unprecedented opportunities for innovation."
    ),
    "Témoignage": (
        "yo so basically i was tryna study for my exam yesterday but my brain just wasn't "
        "working lol. like i read the same paragraph 5 times and still didn't get it. "
        "anyway gonna try again tonight wish me luck"
    ),
}


def main():
    st.set_page_config(page_title="Détection texte IA", layout="centered")
    st.title("Détection de textes générés par IA")
    st.write("Modèle : TF-IDF + SVM linéaire, entraîné sur 6000 textes "
             "(humains et IA). F1 = 0,9992 sur le test set.")

    vec, clf = load_or_train_model()

    choice = st.selectbox("Exemples", list(EXAMPLES.keys()))
    text = st.text_area("Texte à analyser", value=EXAMPLES[choice], height=200)

    if st.button("Analyser", type="primary"):
        text = text.strip()
        if not text:
            st.warning("Texte vide.")
            return
        if len(text.split()) < 5:
            st.warning("Texte trop court (moins de 5 mots).")
            return

        label, proba_ai, lemma, score, Xv = predict(text, vec, clf)
        pred = "IA" if label == 1 else "Humain"

        st.subheader(f"Prédiction : {pred}")

        col1, col2 = st.columns(2)
        col1.metric("Probabilité IA", f"{proba_ai * 100:.1f} %")
        col2.metric("Mots analysés", len(text.split()))

        st.progress(float(proba_ai))

        st.markdown("#### Mots qui ont fait pencher la décision")
        top_human, top_ai = top_contributions(Xv, vec, clf, k=10)

        col_h, col_a = st.columns(2)
        with col_h:
            st.markdown("**Vers Humain**")
            if top_human:
                df_h = pd.DataFrame(top_human, columns=["mot / bigramme", "poids"])
                df_h["poids"] = df_h["poids"].abs().round(3)
                st.dataframe(df_h, hide_index=True, use_container_width=True)
            else:
                st.write("(aucun)")
        with col_a:
            st.markdown("**Vers IA**")
            if top_ai:
                df_a = pd.DataFrame(top_ai, columns=["mot / bigramme", "poids"])
                df_a["poids"] = df_a["poids"].round(3)
                st.dataframe(df_a, hide_index=True, use_container_width=True)
            else:
                st.write("(aucun)")

        st.caption("Le poids est la contribution du mot au score final du SVM "
                   "(coefficient appris × poids TF-IDF dans ce texte). Plus le "
                   "poids est élevé, plus le mot a tiré la prédiction vers la "
                   "classe correspondante.")

        with st.expander("Texte après nettoyage (lemmes utilisés par le modèle)"):
            st.code(lemma if lemma else "(aucun token retenu)", language="text")


if __name__ == "__main__":
    main()
