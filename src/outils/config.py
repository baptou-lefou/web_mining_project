"""Configuration commune à toutes les parties (chemins, constantes, protocole).

Ce fichier n'est pas exécuté : il est importé (`from outils import config`) par
chaque partie. Le centraliser garantit que toutes les parties utilisent
exactement les mêmes chemins, la même graine et le même protocole d'évaluation.
"""
from pathlib import Path


# --- Chemins : données ----------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # src/outils/config.py -> racine du projet
DATA_DIR = ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "1_raw"       # brut téléchargé (par p1_load_explore/explore.py)
KAGGLE_DATASET = "maharshipandya/-spotify-tracks-dataset"

RAW_PATH = RAW_DATA_DIR / "raw_dataset_spotify.csv"

CLEAN_DATA_DIR = DATA_DIR / "2_clean"   # table nettoyée (par p2_clean/clean.py)
CLEAN_PATH = CLEAN_DATA_DIR / "clean_dataset_spotify.csv"

# --- Chemins : scraping ------------------------------------------------------------
# Clés et contact des API : fichier à la racine, jamais commité (voir .gitignore)
API_KEYS_PATH = ROOT / "api_keys.txt"
SCRAPED_DIR = DATA_DIR / "3_scraped"    # un sous-dossier par source (par src/p3_scraping/)

# LRCLIB (paroles, par src/p3_scraping/lrclib.py)
LRCLIB_DIR = SCRAPED_DIR / "lrclib"
LRCLIB_LYRICS_PATH = LRCLIB_DIR / "lyrics_lrclib.parquet"  # une ligne par morceau traité, relu à la relance pour reprendre
LRCLIB_API = "https://lrclib.net/api"

# ListenBrainz (MBID, métadonnées MusicBrainz, popularité, relations entre artistes,
# par src/p3_scraping/listenbrainz.py)
LISTENBRAINZ_DIR = SCRAPED_DIR / "listenbrainz"
LISTENBRAINZ_API = "https://api.listenbrainz.org/1"
LISTENBRAINZ_LABS_API = "https://labs.api.listenbrainz.org"  # API expérimentale (artistes similaires)
MUSICBRAINZ_API = "https://musicbrainz.org/ws/2"  # recherche d'artiste par nom (1 requête / s)

# Wikipédia (page de chaque artiste, par src/p3_scraping/wikipedia.py)
WIKIPEDIA_DIR = SCRAPED_DIR / "wikipedia"
WIKIPEDIA_ARTISTS_PATH = WIKIPEDIA_DIR / "artists_wikipedia.csv"  # une ligne par artiste principal

# --- Chemins : jeu commun à toutes les sources (par src/p4_common_dataset/) -----------
COMMON_DATA_DIR = DATA_DIR / "4_common_dataset"
LYRICS_CLEAN_PATH = COMMON_DATA_DIR / "lyrics_clean.parquet"   # paroles LRCLIB nettoyées, en anglais (+ instrumentaux)
# Morceaux présents dans toutes les sources, avec leur côté du découpage (train / test) : lu par
# les métriques des paroles, le text mining et toutes les expériences
COMMON_PATH = COMMON_DATA_DIR / "common_dataset.csv"

# --- Chemins : variables tirées des données collectées ----------------------------
FEATURES_DIR = DATA_DIR / "5_features"   # une table de variables par source (par src/p5_features/)
LYRICS_FEATURES_PATH = FEATURES_DIR / "lyrics_features.csv"  # track_id + métriques des paroles

TEXT_MINING_DATA_DIR = DATA_DIR / "6_text_mining"   # textes prétraités et vecteurs (par src/p6_text_mining/)
LYRICS_LEMMAS_PATH = TEXT_MINING_DATA_DIR / "lyrics_lemmas.parquet"  # track_id + lemmes des paroles, séparés par des espaces
LYRICS_TFIDF_PATH = TEXT_MINING_DATA_DIR / "lyrics_tfidf.parquet"    # track_id + un poids TF-IDF par mot gardé
LYRICS_DOC2VEC_PATH = TEXT_MINING_DATA_DIR / "lyrics_doc2vec.parquet"  # track_id + un vecteur Doc2Vec par morceau
LYRICS_BERT_PATH = TEXT_MINING_DATA_DIR / "lyrics_bert.parquet"  # track_id + un vecteur BERT par morceau
LYRICS_BERT_FINETUNED_PATH = TEXT_MINING_DATA_DIR / "lyrics_bert_finetuned.parquet"  # track_id + la danceability devinée par BERT fine-tuné
BERT_FINETUNED_DIR = TEXT_MINING_DATA_DIR / "bert_finetuned_model"  # le BERT fine-tuné final (ignoré par Git : trop gros)
BIOGRAPHIES_BERT_PATH = TEXT_MINING_DATA_DIR / "biographies_bert.parquet"  # main_artist + un vecteur BERT par biographie

# --- Chemins : résultats -------------------------------------------------------
# Même numérotation que les parties : results/<N>_... est produit par src/p<N>_...
RESULTS_DIR = ROOT / "results"
EXPLORATION_DIR = RESULTS_DIR / "1_exploration"   # sorties de p1_load_explore/explore.py

CLEANING_DIR = RESULTS_DIR / "2_cleaning"         # sorties de p2_clean/clean.py

SCRAPING_DIR = RESULTS_DIR / "3_scraping"         # documentation des API (scripts/)
LISTENBRAINZ_ENDPOINTS_PATH = SCRAPING_DIR / "listenbrainz_endpoints.md"  # ce que renvoie chaque endpoint public testé
LRCLIB_ENDPOINTS_PATH = SCRAPING_DIR / "lrclib_endpoints.md"  # idem pour LRCLIB
# README.md (même dossier, écrit à la main) : documentation de la partie (collectes, appels, fichiers, fonctions)

COMMON_DIR = RESULTS_DIR / "4_common_dataset"     # sorties de src/p4_common_dataset/ (journaux, contrôle des colonnes)

LYRICS_DIR = RESULTS_DIR / "5_features" / "lyrics"            # sorties de p5_features/lyrics_features.py (corrélations)

TEXT_MINING_DIR = RESULTS_DIR / "6_text_mining" / "lyrics"    # sorties des scripts lyrics_... de src/p6_text_mining/ (tableaux, figures)

# Link analysis (graphe d'artistes) : à venir, pas encore utilisés
LINK_ANALYSIS_DIR = RESULTS_DIR / "7_link_analysis"
LINK_ANALYSIS_DATA_DIR = DATA_DIR / "7_link_analysis"

EXPERIMENTS_DIR = RESULTS_DIR / "8_experiments"   # sorties de src/p8_experiments/ (un sous-dossier par expérience)
EXPERIMENTS_TABLE_PATH = EXPERIMENTS_DIR / "experiments_table.csv"  # Toutes les expériences et une ligne par expérience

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

# Les 12 métriques des paroles (calculées par p5_features/lyrics_features.py)
LYRICS_FEATURES = [
    "n_words",
    "words_per_minute",
    "lexical_diversity",
    "repeated_line_ratio",
    "top_line_share",
    "share_vocables",
    "sentiment_compound",
    "sentiment_pos",
    "sentiment_neg",
    "intro_s",
    "vocal_coverage",
    "is_instrumental",
]

# TF-IDF des paroles : nombre de mots gardés, les plus fréquents du train
# (choix expliqué dans p6_text_mining/lyrics_tfidf.py)
TFIDF_MAX_FEATURES = 1000

# Doc2Vec des paroles : nombre de dimensions de chaque vecteur
# (choix expliqué dans p6_text_mining/lyrics_doc2vec.py)
DOC2VEC_SIZE = 50

# BERT des paroles et des biographies : modèle déjà entraîné, et nombre de dimensions gardées dans chaque vecteur
# (choix expliqués dans p6_text_mining/lyrics_bert.py)
BERT_MODEL = "nomic-ai/modernbert-embed-base"
BERT_SIZE = 256

# PCA des vecteurs Doc2Vec et BERT : part de la variance gardée
# (choix expliqué dans p8_experiments/baseline_vs_lyrics_pca.py)
PCA_SHARES = [0.90, 0.80]

# Règles pour repérer les durées anormales
MIN_DURATION_MS = 20_000          # en dessous : jingle / extrait
MAX_DURATION_MS = 3_600_000       # au-dessus d'1 h : podcast, bruit blanc, mix


# --- Hasard et stratification ----------------------------------------------------
RANDOM_STATE = 42    
N_BINS = 50          # nombre de groupes de danceability pour stratifier le split train/test (common_dataset.py)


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
