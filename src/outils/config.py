"""Configuration commune à toutes les parties (chemins, constantes, protocole).

Ce fichier n'est pas exécuté : il est importé (`from outils import config`) par
chaque partie. Le centraliser garantit que toutes les parties utilisent
exactement les mêmes chemins, la même graine et le même protocole d'évaluation.
"""
from pathlib import Path


# --- Chemins : données ----------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # src/outils/config.py -> racine du projet
DATA_DIR = ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "1_raw_data"       # brut téléchargé (par p1_explore.py)
KAGGLE_DATASET = "maharshipandya/-spotify-tracks-dataset"

RAW_PATH = RAW_DATA_DIR / "raw_dataset_spotify.csv"

CLEAN_DATA_DIR = DATA_DIR / "2_clean_data"   # table nettoyée (par p2_clean.py)
CLEAN_PATH = CLEAN_DATA_DIR / "clean_dataset_spotify.csv"

# --- Chemins : scraping ------------------------------------------------------------
# Clés et contact des API : fichier à la racine, jamais commité (voir .gitignore)
API_KEYS_PATH = ROOT / "api_keys.txt"
SCRAPED_DIR = DATA_DIR / "3_scraped_data"    # un sous-dossier par source

# LRCLIB (paroles, par src/scrapping/lrclib/lrclib_lyrics.py)
LRCLIB_DIR = SCRAPED_DIR / "lrclib"
LRCLIB_LYRICS_PATH = LRCLIB_DIR / "lyrics_lrclib.parquet"  # une ligne par morceau traité, relu à la relance pour reprendre
LRCLIB_API = "https://lrclib.net/api"

# ListenBrainz (MBID, métadonnées MusicBrainz, popularité, relations entre artistes,
# par src/scrapping/listenbrainz/listenbrainz_metadata.py)
LISTENBRAINZ_DIR = SCRAPED_DIR / "listenbrainz"
LISTENBRAINZ_API = "https://api.listenbrainz.org/1"
LISTENBRAINZ_LABS_API = "https://labs.api.listenbrainz.org"  # API expérimentale (artistes similaires)
MUSICBRAINZ_API = "https://musicbrainz.org/ws/2"  # recherche d'artiste par nom (1 requête / s)

# --- Chemins : variables tirées des données collectées ----------------------------
FEATURES_DIR = DATA_DIR / "4_features_data"   # une table de variables par source (par p4_...)
LYRICS_CLEAN_PATH = FEATURES_DIR / "lyrics_clean.parquet"   # paroles LRCLIB nettoyées, en anglais (+ instrumentaux)
LYRICS_FEATURES_PATH = FEATURES_DIR / "lyrics_features.csv"  # track_id + métriques des paroles

# --- Chemins : résultats -------------------------------------------------------
# Même numérotation que les parties : results/<N>_... est produit par src/p<N>_...
RESULTS_DIR = ROOT / "results"
EXPLORATION_DIR = RESULTS_DIR / "1_exploration"   # sorties de p1_explore.py

CLEANING_DIR = RESULTS_DIR / "2_cleaning"         # sorties de p2_clean.py

EXPERIMENTS_DIR = RESULTS_DIR / "3_experiments"   # sorties de p3_experiments.py (un sous-dossier par expérience)
EXPERIMENTS_TABLE_PATH = EXPERIMENTS_DIR / "experiments_table.csv"  # Toutes les expériences et une ligne par expérience

SCRAPING_DIR = RESULTS_DIR / "4_scrapping"      # documentation des API (scripts de src/scrapping/)
LISTENBRAINZ_ENDPOINTS_PATH = SCRAPING_DIR / "listenbrainz_endpoints.md"  # ce que renvoie chaque endpoint public testé
LRCLIB_ENDPOINTS_PATH = SCRAPING_DIR / "lrclib_endpoints.md"  # idem pour LRCLIB
# README.md (même dossier, écrit à la main) : documentation de la partie (collectes, appels, fichiers, fonctions)

LYRICS_DIR = RESULTS_DIR / "4_lyrics"           # sorties de p4_lyrics_features.py (journal, corrélations)
TEXT_MINING_DIR = RESULTS_DIR / "4_text_mining" # sorties de p4_lyrics_text_mining.py (journaux, figures)

AUDIT_PATH = EXPLORATION_DIR / "explore_audit.csv"
CLEANING_LOG_PATH = CLEANING_DIR / "cleaning_log.csv"


# --- Variables ------------------------------------------------------------------
TARGET = "danceability"  # variable à prédire

# Colonnes gardées pour la suite : les métadonnées du morceau.
# On garde l'identifiant, l'artiste, le titre, l'album, duration_ms, explicit,
# track_genre et la cible danceability.
#
# On exclut volontairement popularity et toutes les variables audio (energy,
# valence, loudness, tempo, acousticness, speechiness, instrumentalness,
# liveness, key, mode, time_signature). En effet, elles sont calculées par Spotify
# (algorithme d'analyse audio, comme la danceabilité). 

KEEP_COLUMNS = [
    "track_id",
    "artists",
    "track_name",
    "album_name",
    "duration_ms",
    "explicit",
    "track_genre",
    "danceability",
]

# Colonnes avec des variables censées être dans l'intervalle [0, 1]
UNIT_COLUMNS = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]

# Règles pour repérer les durées anormales
MIN_DURATION_MS = 20_000          # en dessous : jingle / extrait
MAX_DURATION_MS = 3_600_000       # au-dessus d'1 h : podcast, bruit blanc, mix


# --- Hasard et stratification ----------------------------------------------------
RANDOM_STATE = 42    
N_BINS = 50          # nombre de groupes de danceability pour stratifier le split train/test (p3)


# --- Protocole d'évaluation (le même pour toutes les expériences) ---------------
TEST_SIZE = 0.2   # 20 % des morceaux gardés pour le test final, jamais utilisés pour choisir le modèle
CV_FOLDS = 5      # validation croisée en 5 plis sur le train : réglage et choix du modèle
GROUP_COLUMN = "main_artist"  # split groupé : tous les morceaux d'un artiste vont du même côté (train ou test, et même pli)
N_ITER = 15       # combinaisons d'hyperparamètres tirées au hasard par modèle (RandomizedSearchCV)


# --- Jeux de variables donnés aux modèles (une entrée = une expérience) ----------
#   - numeric : colonnes numériques, données telles quelles
#   - categorical : colonnes catégorielles, encodées en one-hot

FEATURE_SETS = {
    # Baseline : seulement les métadonnées du morceau
    "baseline": {
        "numeric": ["duration_ms", "explicit"],
        "categorical": ["track_genre"],
    },
}
