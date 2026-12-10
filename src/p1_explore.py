"""Partie 1 : Exploration du fichier BRUT.

Le fichier brut est téléchargé depuis Kaggle s'il est absent.
Puis découverte des données : dimensions, types, valeurs manquantes,
statistiques (describe), répartition des catégories (value_counts), doublons.
Ensuite diagnostic : la liste des problèmes repérés, avec une piste de nettoyage.
Enfin figures : les problèmes illustrés et le lien entre genre et danceability.

Rien n'est modifié ici : le DataFrame est seulement lu.

Sorties : data/raw_data/raw_dataset_spotify.csv (si téléchargé),
          results/1_exploration/ (tableaux CSV, audit en CSV et en image, figures/)
"""
import shutil # Module qui permet de gérer les fichiers de l'ordi

import pandas as pd

from outils import config, viz
from outils.display import print_part, print_section, print_table

#Paramètres liés uniquement à la partie d'exploration
PART_TITLE = "PARTIE 1 : EXPLORATION DES DONNÉES BRUTES"
OUT_DIR = config.EXPLORATION_DIR
FIG_DIR = OUT_DIR / "figures"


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
    counts = {}  # nombre de lignes concernées par chaque problème repéré (repris par le diagnostic)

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

    # Variables censées être entre 0 et 1 : y a-t-il des valeurs en dehors ?
    unit = df[config.UNIT_COLUMNS]
    out_of_bounds = (unit < 0) | (unit > 1)      # True pour chaque cellule hors de [0, 1]
    invalid_rows = out_of_bounds.any(axis=1)     # True si au moins une cellule de la ligne l'est
    counts["out_of_bounds"] = invalid_rows.sum()
    print("Lignes avec une variable [0, 1] hors bornes :", counts["out_of_bounds"])

    print_section("1.5 Statistiques des variables texte : describe(include='object')")
    desc_txt = df.describe(include=["object", "string"]).T
    # Colonnes contenant du texte (string) ou sous format object pandas
    print_table(desc_txt, "describe() des variables texte")
    # Conservation  de l'analyse en csv
    desc_txt.to_csv(OUT_DIR / "describe_text.csv")

    print_section("1.6 Lignes avec des valeurs manquantes")
    #axis = 1 pour travailler horizontalement dans l'analyse et le any pour retourner True si au moins une cellule est manquante
    missing = df.isna().any(axis=1)
    counts["missing"] = missing.sum()
    print_table(df[missing].T.add_prefix("ligne "), "Lignes contenant au moins un NaN (transposées)")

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
    counts["failed_audio"] = ((df["tempo"] == 0) | (df["time_signature"] == 0)).sum()
    print("Lignes avec tempo = 0 ou time_signature = 0 :", counts["failed_audio"])

    print_section("1.9 Doublons")
    # "Unnamed: 0" est un ancien index (0, 1, 2...), différent sur chaque ligne :
    # on le retire, sinon aucune ligne ne serait jamais identique à une autre.
    counts["identical_rows"] = df.drop(columns="Unnamed: 0").duplicated().sum()
    counts["duplicated_track_id"] = df["track_id"].duplicated().sum()
    # Pour chaque ligne : nombre de genres différents de son track_id
    n_genres = df.groupby("track_id")["track_genre"].transform("nunique")
    counts["several_genres"] = (n_genres > 1).sum()
    duplicates = pd.Series({
        "lignes entièrement identiques": counts["identical_rows"],
        "track_id en double": counts["duplicated_track_id"],
        "track_id distincts": df["track_id"].nunique(),
        "lignes dont le track_id a plusieurs genres": counts["several_genres"],
    }, name="lignes")
    print_table(duplicates, "Doublons")

    # Le track_id le plus répété, pour voir ce qui change d'une ligne à l'autre
    example_id = df["track_id"].value_counts().index[0]
    example = df[df["track_id"] == example_id][["track_id", "track_name", "artists", "track_genre", "danceability"]]
    print_table(example, f"Le track_id le plus répété ({len(example)} lignes)")

    print_section("1.10 Même titre + artiste sous des track_id différents")
    # Une seule ligne par track_id, pour ne pas recompter les doublons de track_id
    one_per_id = df.drop_duplicates("track_id")
    # Titre et artiste en minuscules, collés : "rockin' around the christmas tree - brenda lee"
    # (minuscules : "Hello" et "HELLO" comptent comme le même titre)
    title_artist = one_per_id["track_name"].str.lower() + " - " + one_per_id["artists"].str.lower()
    counts["same_title_artist"] = title_artist.duplicated().sum()
    print("track_id dont le titre + artiste existe déjà sous un autre track_id :", counts["same_title_artist"])

    # Le titre + artiste le plus répété, pour voir ce qui différencie ces track_id
    most_repeated = title_artist.value_counts().index[0]
    example = one_per_id[title_artist == most_repeated][["track_id", "track_name", "artists", "album_name", "track_genre"]]
    print_table(example.head(), f"Le titre + artiste le plus répété : {len(example)} track_id (5 premiers)")

    print_section("1.11 Artistes multiples")
    # Plusieurs artistes sont séparés par ";" dans la colonne artists (ex. "A;B;C")
    several = df["artists"].str.contains(";", na=False)
    counts["several_artists"] = several.sum()
    print("Lignes avec plusieurs artistes :", counts["several_artists"])
    print_table(df[several][["track_name", "artists"]].head(), "Exemples")

    print_section("1.12 Durées anormales")
    counts["too_short"] = (df["duration_ms"] < config.MIN_DURATION_MS).sum()
    counts["too_long"] = (df["duration_ms"] > config.MAX_DURATION_MS).sum()
    print("Morceaux de moins de 20 s :", counts["too_short"])
    print("Morceaux de plus d'1 h :", counts["too_long"])

    return counts


# --- 3. Diagnostic --------------------------------------------------------------
def diagnose(counts, df):
    """Tableau des problèmes comptés pendant la découverte, avec pour chacun
    une piste de nettoyage. Ce sont des constats : rien n'est modifié."""
    print_section("2. Problèmes identifiés")
    rows = [
        ["Valeurs manquantes", counts["missing"], "Supprimer la ligne (titre, artiste, album absent)"],
        ["Variables [0, 1] hors bornes", counts["out_of_bounds"], "Pas concerné"],
        ["Durée < 20 s", counts["too_short"], "Supprimer (jingles, extraits)"],
        ["Durée > 1 h", counts["too_long"], "Supprimer (podcasts, mix)"],
        ["tempo = 0 ou time_signature = 0", counts["failed_audio"], "Supprimer (danceability = 0)"],
        ["Lignes entièrement identiques", counts["identical_rows"], "Garder une seule ligne"],
        ["track_id en double", counts["duplicated_track_id"], "Garder le premier track id"],
        ["track_id présents dans plusieurs genres", counts["several_genres"], "Genre tiré au hasard (pas le 1er par ordre alphabétique)"],
        ["Même titre + artiste, track_id différents", counts["same_title_artist"], "Enlever les doublons"],
        ["Artistes multiples (A;B;C)", counts["several_artists"], "Isoler l'artiste principal"],
    ]
    audit = pd.DataFrame(rows, columns=["problème détecté", "lignes concernées", "piste de nettoyage"])
    # Part du fichier brut, placée avant la piste de nettoyage
    n_rows = len(df)
    audit.insert(2, "% du brut", (100 * audit["lignes concernées"] / n_rows).round(2))

    audit.to_csv(config.AUDIT_PATH, index=False)
    print_table(audit, "Audit du fichier brut")
    print("À noter aussi : la colonne 'Unnamed: 0' est un ancien index, à supprimer.")
    viz.render_table(audit, OUT_DIR, "explore_audit.png")


# --- 4. Figures -----------------------------------------------------------------
def make_figures(df):
    print_section("3. Figures")
    viz.plot_target_distribution(df, FIG_DIR)
    viz.plot_duration_distribution(df, FIG_DIR)
    viz.plot_genres_per_track(df, FIG_DIR)
    viz.plot_genre_danceability(df, FIG_DIR)

# Appel par un fichier extérieur
def explore():
    """Partie 1 : téléchargement si besoin, découverte, diagnostic puis figures."""
    download_raw_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.RAW_PATH)
    counts = discover(df)
    diagnose(counts, df)
    make_figures(df)

# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    explore()
