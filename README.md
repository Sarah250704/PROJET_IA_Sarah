# Projet IA — Détection de textes générés par IA

Ce dossier contient le code source du projet d'intelligence artificielle :
*Detection of AI-Generated Texts Using Embedding Techniques and Machine Learning*.

## Structure

| Fichier | Rôle |
|---------|------|
| `requirements.txt` | Liste des dépendances Python |
| `utils.py` | Fonctions utilitaires (chemins, sauvegarde) |
| `00_load_dataset.py` | Téléchargement / chargement du dataset |
| `01_dataset_analysis.py` | Analyse exploratoire (Partie 1) |
| `02_preprocessing.py` | Prétraitement de texte (Partie 2) |
| `03_embeddings.py` | Génération des embeddings (Partie 3) |
| `04_classification.py` | Classification supervisée + K-Means + hyperparameter tuning (Partie 4) |
| `05_visualization.py` | Matrices de confusion, PCA, t-SNE (Partie 5) |
| `06_theoretical_formalism.md` | Formalisme théorique de TF-IDF + LinearSVM (Partie 6) |
| `07_length_ablation.py` | Ablation : impact du biais de longueur sur la détection |
| `08_hierarchical_clustering.py` | Clustering hiérarchique agglomératif (Partie 4 unsupervised) |
| `app.py` | Interface Streamlit de démonstration |
| `predict.py` | Prédiction sur un texte unique en ligne de commande |
| `run_all.py` | Pipeline complet |
| `data/` | Datasets (CSV) + embeddings (NPZ) |
| `outputs/` | Figures (PNG), résultats (JSON, CSV) |

## Installation (Ubuntu/WSL)

```bash
python3 -m venv ~/projectia_venv
source ~/projectia_venv/bin/activate
pip install -r requirements.txt
```

NLTK télécharge automatiquement les ressources nécessaires à la première exécution.

## Exécution

```bash
# Tout le pipeline :
python run_all.py

# Une étape précise :
python run_all.py 01_dataset_analysis
```

## Dataset

Par défaut, on télécharge `dmitva/human_ai_generated_text` (Hugging Face) — un dataset
de 1M paires (texte humain, texte généré par IA) sur le même sujet, équivalent
fonctionnel au DAIGT Kaggle (qui exige des credentials). On échantillonne 6000 textes
équilibrés (3000 humain / 3000 IA) pour rester dans des temps de calcul raisonnables.

## Référence

Voir `consigne/IA Project.pdf` (dossier parent) pour les exigences détaillées.
