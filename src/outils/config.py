"""Configuration commune à toutes les parties (chemins, constantes).

Ce fichier n'est pas exécuté : il est importé (`from outils import config`) par
chaque partie. Le centraliser garantit que toutes les parties utilisent
exactement les mêmes chemins.
"""
from pathlib import Path


# --- Chemins : données ----------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # src/outils/config.py -> racine du projet
DATA_DIR = ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw_data"         # brut téléchargé (par p1_explore.py)
KAGGLE_DATASET = "maharshipandya/-spotify-tracks-dataset"

RAW_PATH = RAW_DATA_DIR / "raw_dataset_spotify.csv"

# --- Chemins : résultats -------------------------------------------------------
# Même numérotation que les parties : results/<N>_... est produit par src/p<N>_...
RESULTS_DIR = ROOT / "results"
EXPLORATION_DIR = RESULTS_DIR / "1_exploration"   # sorties de p1_explore.py


# --- Variables ------------------------------------------------------------------
TARGET = "danceability"  # variable à prédire

