"""
Pipeline complet — exécute toutes les étapes du projet dans l'ordre.

Usage : python run_all.py
"""
import importlib
import sys
import time

STAGES = [
    "00_load_dataset",
    "01_dataset_analysis",
    "02_preprocessing",
    "03_embeddings",
    "04_classification",
    "05_visualization",
    "07_length_ablation",
    "08_hierarchical_clustering",
]


def main():
    only = sys.argv[1:] or STAGES
    for name in only:
        if name not in STAGES:
            print(f"[skip] {name} (inconnu)")
            continue
        print(f"\n{'=' * 60}\n>>> {name}\n{'=' * 60}")
        t0 = time.time()
        # Les modules ont des noms commençant par un chiffre — on utilise importlib
        importlib.import_module(name).main()
        print(f"<<< {name} terminé en {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
