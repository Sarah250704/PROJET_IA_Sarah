"""
Étape 2 — Prétraitement des textes.

Pipeline complet :
1. Lowercasing
2. Nettoyage : suppression URL, e-mails, chiffres, ponctuation
3. Tokenization
4. Suppression des stopwords (anglais — le corpus HC3/DAIGT est en anglais)
5. Lemmatisation (WordNet)

Sortie :
- data/dataset_clean.csv : colonnes text (original), text_clean (chaîne nettoyée),
  tokens (liste tokenisée lemmatisée), label.
"""
from __future__ import annotations

import re
import string

import nltk
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from utils import DATA_DIR, load_dataset_csv

# Garantit que les ressources NLTK sont là (déjà téléchargées au setup, on relance au cas où)
for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet",
            "omw-1.4", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
NUM_RE = re.compile(r"\d+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _wordnet_pos(tag: str):
    """Mappe les tags POS NLTK vers les tags WordNet."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def clean_text(text: str) -> str:
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = NUM_RE.sub(" ", text)
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(clean: str) -> list[str]:
    tokens = word_tokenize(clean)
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS and len(t) > 1]
    tagged = nltk.pos_tag(tokens)
    lemmas = [LEMMATIZER.lemmatize(tok, _wordnet_pos(tag)) for tok, tag in tagged]
    return lemmas


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text_clean"] = out["text"].astype(str).map(clean_text)
    out["tokens"] = out["text_clean"].map(tokenize_and_lemmatize)
    out["text_lemma"] = out["tokens"].map(lambda toks: " ".join(toks))
    return out


def main():
    df = load_dataset_csv()
    print(f"Prétraitement de {len(df)} textes…")

    clean = preprocess_dataframe(df)

    # Filtre les textes vides après nettoyage
    before = len(clean)
    clean = clean[clean["tokens"].map(len) >= 5].reset_index(drop=True)
    print(f"Filtrage : {before - len(clean)} textes trop courts retirés")

    out_path = DATA_DIR / "dataset_clean.csv"
    clean[["text", "text_clean", "text_lemma", "label"]].to_csv(out_path, index=False)
    print(f"[OK] Sauvegardé dans {out_path}")
    print(clean[["text_lemma", "label"]].head())


if __name__ == "__main__":
    main()
