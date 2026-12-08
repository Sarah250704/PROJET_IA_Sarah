"""
Fonctions utilitaires partagées par tous les scripts du projet.

Projet : Détection de textes générés par IA (Detection of AI-Generated Texts)
Auteur : Sarah
Cours  : Artificial Intelligence Project
"""
from __future__ import annotations

import os
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Racine du projet (le dossier qui contient utils.py)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def save_json(obj, name: str):
    path = OUTPUTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    return path


def save_pickle(obj, name: str):
    path = OUTPUTS_DIR / name
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path


def load_pickle(name: str):
    path = OUTPUTS_DIR / name
    with open(path, "rb") as f:
        return pickle.load(f)


def save_fig(fig, name: str, dpi: int = 120):
    path = OUTPUTS_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def load_dataset_csv(name: str = "dataset.csv") -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)
