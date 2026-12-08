"""
Étape 0 — Chargement du dataset.

Le projet demande l'utilisation du dataset Kaggle "LLM Detect AI Generated Text"
(https://www.kaggle.com/competitions/llm-detect-ai-generated-text).

Le téléchargement via l'API Kaggle nécessite un kaggle.json (compte Kaggle).
À défaut, on utilise un dataset équivalent depuis Hugging Face Hub qui contient
les mêmes types de paires (texte humain vs texte généré par IA) :
  - artem9k/ai-text-detection-pile  (gros, multi-source)
  - Hello-SimpleAI/HC3              (Human ChatGPT Comparison Corpus)
  - dmitva/human_ai_generated_text  (essais étudiants vs LLM)

Stratégie :
1. Si data/train_essays.csv existe (téléchargé depuis Kaggle), on l'utilise.
2. Sinon on télécharge un mirror depuis Hugging Face.
3. On sauvegarde le dataset homogénéisé en data/dataset.csv : colonnes "text" et "label"
   où label = 0 pour humain et label = 1 pour IA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from utils import DATA_DIR, RANDOM_STATE

KAGGLE_TRAIN_CSV = DATA_DIR / "train_essays.csv"
OUT_CSV = DATA_DIR / "dataset.csv"


def load_kaggle_local() -> pd.DataFrame | None:
    """Charge le CSV Kaggle s'il a été téléchargé manuellement."""
    if KAGGLE_TRAIN_CSV.exists():
        df = pd.read_csv(KAGGLE_TRAIN_CSV)
        # Format Kaggle: id, prompt_id, text, generated
        df = df.rename(columns={"generated": "label"})[["text", "label"]]
        print(f"[Kaggle] Chargé {len(df)} échantillons depuis {KAGGLE_TRAIN_CSV.name}")
        return df
    return None


def load_huggingface() -> pd.DataFrame:
    """Télécharge un dataset compatible depuis Hugging Face.

    On utilise `dmitva/human_ai_generated_text` : paires d'essais (un humain + un IA)
    sur la même instruction. Très proche du dataset Kaggle DAIGT (essais d'étudiants
    vs textes générés par LLM).
    """
    from datasets import load_dataset

    print("[HF] Téléchargement de dmitva/human_ai_generated_text...")
    ds = load_dataset("dmitva/human_ai_generated_text", split="train")

    # Le dataset contient 1M paires. Pour rester raisonnable en mémoire et en temps de
    # calcul, on tire un sous-échantillon aléatoire AVANT d'itérer en Python.
    # 10 000 paires → ~20 000 textes, largement plus que les 6 000 ciblés ensuite.
    N_SAMPLE = 10_000
    if len(ds) > N_SAMPLE:
        ds = ds.shuffle(seed=RANDOM_STATE).select(range(N_SAMPLE))
        print(f"[HF] Sous-échantillonnage à {N_SAMPLE} paires")

    rows = []
    for ex in ds:
        h = (ex.get("human_text") or "").strip()
        a = (ex.get("ai_text") or "").strip()
        if h and len(h) > 100:
            rows.append({"text": h, "label": 0})
        if a and len(a) > 100:
            rows.append({"text": a, "label": 1})

    df = pd.DataFrame(rows)
    print(f"[HF] {len(df)} échantillons construits "
          f"({(df.label == 0).sum()} humains, {(df.label == 1).sum()} IA)")
    return df


def main():
    df = load_kaggle_local()
    if df is None:
        df = load_huggingface()

    # Mélange + reset index
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # Pour rester dans des temps de calcul raisonnables (BERT etc.) on échantillonne
    # tout en gardant l'équilibre des classes. Modifier MAX_PER_CLASS pour tout garder.
    MAX_PER_CLASS = 3000
    if df["label"].value_counts().min() > MAX_PER_CLASS:
        balanced = df.groupby("label", group_keys=False).sample(
            n=MAX_PER_CLASS, random_state=RANDOM_STATE
        )
        balanced = balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"[Sampling] Échantillonnage équilibré : {len(balanced)} textes "
              f"({MAX_PER_CLASS} par classe)")
        df = balanced

    df.to_csv(OUT_CSV, index=False)
    print(f"[OK] Dataset sauvegardé : {OUT_CSV}")
    print(df.head())
    print("\nDistribution des classes :")
    print(df["label"].value_counts().rename({0: "humain", 1: "IA"}))


if __name__ == "__main__":
    main()
