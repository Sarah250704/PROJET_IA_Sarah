"""
CLI de test — prédit si un texte est écrit par un humain ou généré par IA.

Utilisation :
  python predict.py "Mon texte à analyser..."
  echo "Mon texte" | python predict.py
  python predict.py --examples           # teste sur quelques exemples préchargés

Au premier lancement, le script entraîne TF-IDF + SVM linéaire sur le dataset
prétraité (`data/dataset_clean.csv`) et sauvegarde le modèle dans
`outputs/best_model.pkl`. Les lancements suivants sont instantanés.
"""
from __future__ import annotations

import importlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from utils import DATA_DIR, OUTPUTS_DIR, RANDOM_STATE

MODEL_PATH = OUTPUTS_DIR / "best_model.pkl"
CLEAN_CSV = DATA_DIR / "dataset_clean.csv"


def train_and_save():
    """Entraîne TF-IDF + LinearSVM sur tout le dataset prétraité et sauvegarde."""
    print("[predict] Premier lancement — entraînement du modèle (TF-IDF + LinearSVM)…")
    if not CLEAN_CSV.exists():
        sys.exit(f"[erreur] {CLEAN_CSV} introuvable. Exécute d'abord :\n"
                 f"        python 00_load_dataset.py && python 02_preprocessing.py")
    df = pd.read_csv(CLEAN_CSV)
    X = df["text_lemma"].fillna("").values
    y = df["label"].values

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True)
    Xv = vec.fit_transform(X)

    clf = LinearSVC(random_state=RANDOM_STATE, max_iter=2000)
    clf.fit(Xv, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"vec": vec, "clf": clf}, f)
    print(f"[predict] Modèle sauvegardé dans {MODEL_PATH}")
    return vec, clf


def load_or_train():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        return data["vec"], data["clf"]
    return train_and_save()


# On réutilise les fonctions de prétraitement du pipeline principal.
# Le nom commence par un chiffre → on passe par importlib.
_prep = importlib.import_module("02_preprocessing")


def preprocess(text: str) -> str:
    """Applique le même prétraitement que pour l'entraînement (lemmatisation incluse)."""
    cleaned = _prep.clean_text(text)
    tokens = _prep.tokenize_and_lemmatize(cleaned)
    return " ".join(tokens)


def predict(text: str, vec, clf) -> tuple[int, float]:
    """Retourne (label, proba_ia). label ∈ {0=humain, 1=IA}."""
    Xv = vec.transform([preprocess(text)])
    score = float(clf.decision_function(Xv)[0])
    # LinearSVC ne fournit pas predict_proba. On convertit la distance à l'hyperplan
    # en pseudo-probabilité via une sigmoïde (calibration grossière mais lisible).
    proba_ai = 1.0 / (1.0 + np.exp(-score))
    label = int(score > 0)
    return label, proba_ai


def run_examples(vec, clf):
    """Teste le modèle sur quelques textes connus pour valider rapidement."""
    examples = [
        ("Humain attendu",
         "i think that we wouldn't know what are we doing if we had no goals. like, "
         "everyone needs something to aim for otherwise life is kinda pointless lol. "
         "my grandma always said dreams are important and she was right."),
        ("IA attendue",
         "Furthermore, committing to a career from an early age provides numerous "
         "advantages. It allows individuals to develop specialized skills, build "
         "professional networks, and accumulate valuable experience. Additionally, "
         "early commitment fosters a sense of purpose and direction in life."),
        ("Humain attendu",
         "Hope that this information helped you so much! I was stuck on the same thing "
         "last week and honestly the teacher didn't explain it well. Anyway good luck"),
        ("IA attendue",
         "In conclusion, it is essential to prioritize education and personal "
         "development. By investing time and effort in continuous learning, individuals "
         "can unlock new opportunities and achieve their full potential."),
    ]
    print("\n=== Test sur exemples préchargés ===\n")
    for expected, text in examples:
        label, proba = predict(text, vec, clf)
        pred = "IA" if label == 1 else "Humain"
        ok = "OK" if pred.lower() in expected.lower() else "KO"
        snippet = text[:70].replace("\n", " ") + "..."
        print(f"  [{ok}] attendu={expected:18s}  predit={pred:6s}  "
              f"(p_IA={proba*100:5.1f}%)  « {snippet} »")


def main():
    vec, clf = load_or_train()

    if len(sys.argv) > 1 and sys.argv[1] == "--examples":
        run_examples(vec, clf)
        return

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        print("Colle ton texte puis Ctrl+D (Linux/Mac) ou Ctrl+Z+Entrée (Windows) :")
        text = sys.stdin.read()

    text = text.strip()
    if not text:
        sys.exit("[erreur] texte vide.")

    label, proba_ai = predict(text, vec, clf)
    pred = "IA" if label == 1 else "Humain"
    proba_pct = proba_ai * 100
    confidence = proba_pct if label == 1 else (100 - proba_pct)
    n_words = len(text.split())

    bar_len = 30
    filled = int(bar_len * proba_ai)
    bar = "█" * filled + "░" * (bar_len - filled)

    print()
    print("┌──────────────────────────────────────────────┐")
    print(f"│ Prédiction      : {pred:6s}                       │")
    print(f"│ Probabilité IA  : {proba_pct:5.1f} %                       │")
    print(f"│ Confiance       : {confidence:5.1f} %                       │")
    print(f"│ Mots analysés   : {n_words:5d}                         │")
    print("└──────────────────────────────────────────────┘")
    print(f"  Humain [{bar}] IA")


if __name__ == "__main__":
    main()
