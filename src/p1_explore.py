"""Partie 1 : Exploration du fichier BRUT.

Le fichier brut est téléchargé depuis Kaggle s'il est absent.
Puis découverte des données : dimensions, types, valeurs manquantes,
statistiques (describe), répartition des catégories (value_counts), doublons.

Rien n'est modifié ici : le DataFrame est seulement lu.

Sorties : data/raw_data/raw_dataset_spotify.csv (si téléchargé),
          results/1_exploration/ (tableaux CSV)
"""
import shutil # Module qui permet de gérer les fichiers de l'ordi

import pandas as pd

from outils import config
from outils.display import print_part, print_section, print_table

#Paramètres liés uniquement à la partie d'exploration
PART_TITLE = "PARTIE 1 : EXPLORATION DES DONNÉES BRUTES"
OUT_DIR = config.EXPLORATION_DIR


# --- 1. Téléchargement des données ----------------------------------------------
def download_raw_data():

    # Si le fichier existe déjà, ne rien faire, juste afficher dans la console
    if config.RAW_PATH.exists():
        print(f"Dataset déjà présent : {config.RAW_PATH.relative_to(config.ROOT)}") #Affiche jusqu'à la racine du projet
        return

    import kagglehub  # Importé seulement si le fichier n'existe pas 

    # Téléchargement du seul fichier dataset.csv dans le cache de kagglehub
    # (renvoie le chemin du CSV dans ce cache)
    csv_path = kagglehub.dataset_download(config.KAGGLE_DATASET, path="dataset.csv")


    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True) # Crée le dossier /data/raw_data/ si il n'extiste pas et /data si il n'existe pas
    shutil.copy(csv_path, config.RAW_PATH) # Copie le fichier CSV dans le dossier /data/raw_data/
    print(f"Dataset sauvegardé dans : {config.RAW_PATH.relative_to(config.ROOT)}")


# --- 2. Découverte ------------------------------------------------------------
def discover(df):
    #Permet de se rendre compte de la taille du dataset
    print_section("1.1 Dimensions et premières lignes")
    print(f"{df.shape[0]:,} lignes, {df.shape[1]} colonnes".replace(",", " ", 1))
    # Transposé (une ligne par colonne) : 21 colonnes ne tiennent pas en largeur
    print_table(df.head(3).T,"3 premières lignes (transposées : une ligne par colonne)")

    print_section("1.2 Types et contenu des colonnes")
    df.info()

    print_section("1.3 Analyse approfondie des colonnes")
    overview = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "non manquantes": df.notna().sum(),
        "manquantes": df.isna().sum(),
        "valeurs distinctes": df.nunique(),
    })
    print_table(overview, "Type, valeurs manquantes et valeurs distinctes par colonne")
    # Conservation  de l'analyse en csv
    overview.to_csv(OUT_DIR / "columns_overview.csv")

    print_section("1.4 Statistiques des variables numériques : describe()")
    # ICi on transpose la matrice pour l'avoir dans un sens joli
    desc_num = df.describe().T
    print_table(desc_num, "describe() des variables numériques")
    # Conservation  de l'analyse en csv
    desc_num.to_csv(OUT_DIR / "describe_numeric.csv")

    print_section("1.5 Statistiques des variables texte : describe(include='object')")
    desc_txt = df.describe(include=["object", "string"]).T
    # pandas renvoie ces comptes en type "object" : on les remet en entiers
    desc_txt = desc_txt.astype({"count": int, "unique": int, "freq": int})
    # Colonnes contenant du texte (string) ou sous format object pandas
    print_table(desc_txt, "describe() des variables texte")
    # Conservation  de l'analyse en csv
    desc_txt.to_csv(OUT_DIR / "describe_text.csv")

    print_section("1.6 Lignes avec des valeurs manquantes")
    #axis = 1 pour travailler horizontalement dans l'analyse et le any pour retourner false si au moins une cellule est manquante
    print_table(df[df.isna().any(axis=1)].add_prefix("ligne "), "Lignes contenant au moins un NaN (transposées)")

    print_section("1.7 Répartition des variables catégorielles : value_counts()")
    counts_dir = OUT_DIR / "value_counts"
    counts_dir.mkdir(parents=True, exist_ok=True)

    genre_counts = df["track_genre"].value_counts()
    # 114 genres : on n'affiche que les 10 premiers (le CSV les contient tous)
    print_table(genre_counts.head(10), f"track_genre : 10 premières valeurs sur {len(genre_counts)} "
                                       f"(de {genre_counts.min()} à {genre_counts.max()} lignes par valeur)")
    genre_counts.to_csv(counts_dir / "track_genre.csv")

    explicit_counts = df["explicit"].value_counts()
    print_table(explicit_counts, "explicit")
    explicit_counts.to_csv(counts_dir / "explicit.csv")

    key_counts = df["key"].value_counts()
    print_table(key_counts, "key")
    key_counts.to_csv(counts_dir / "key.csv")

    mode_counts = df["mode"].value_counts()
    print_table(mode_counts, "mode")
    mode_counts.to_csv(counts_dir / "mode.csv")

    time_signature_counts = df["time_signature"].value_counts()
    print_table(time_signature_counts, "time_signature")
    time_signature_counts.to_csv(counts_dir / "time_signature.csv")

    print_section("1.8 Valeurs particulières de la cible et des variables liées")
    zero_dance = df["danceability"] == 0
    zero_tempo = df["tempo"] == 0
    special = pd.DataFrame(
        {"lignes": [zero_dance.sum(), zero_tempo.sum(), (df["time_signature"] == 0).sum(),
                    (zero_dance & zero_tempo).sum()]},
        index=["danceability = 0", "tempo = 0", "time_signature = 0",
               "danceability = 0 ET tempo = 0"],
    )
    print_table(special, "Valeurs à 0 (ces lignes se recoupent-elles ?)")

    print_section("1.9 Doublons")
    # "Unnamed: 0" est un ancien index (0, 1, 2...), différent sur chaque ligne :
    # on le retire, sinon aucune ligne ne serait jamais identique à une autre.
    duplicates = pd.Series({
        "lignes entièrement identiques": df.drop(columns="Unnamed: 0").duplicated().sum(),
        "track_id en double": df["track_id"].duplicated().sum(),
        "track_id distincts": df["track_id"].nunique(),
    }, name="lignes")
    print_table(duplicates, "Doublons")

    # Le track_id le plus répété, pour voir ce qui change d'une ligne à l'autre
    example_id = df["track_id"].value_counts().index[0]
    example = df[df["track_id"] == example_id][["track_id", "track_name", "artists", "track_genre", "danceability"]]
    print_table(example, f"Le track_id le plus répété ({len(example)} lignes)")

# Appel par un fichier extérieur
def explore():
    """Partie 1 : téléchargement si besoin, puis découverte des données."""
    download_raw_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.RAW_PATH)
    discover(df)

# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    explore()
