"""Partie 2 : nettoyage du dataset brut.

Besoins : le fichier brut data/1_raw/raw_dataset_spotify.csv, téléchargé par p1_load_explore/explore.py.

Applique les pistes repérées dans p1_load_explore/explore.py et garde tous les morceaux
restants. Chaque étape est tracée dans un journal : combien de lignes elle
retire et combien il en reste.

Sorties : data/2_clean/clean_dataset_spotify.csv (table nettoyée),
          results/2_cleaning/ (journal en CSV et en image)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils
from outils import config  # noqa: E402
from outils.display import print_part  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402

PART_TITLE = "PARTIE 2 : NETTOYAGE DES DONNÉES"


# --- Journal de nettoyage ------------------------------------------------------
def log_step(log, label, before, after, reason):
    """Ajoute une ligne au journal et renvoie `after`, pour écrire :
    df = log_step(log, "nom de l'étape", df, df_filtré, "motif")"""
    log.append([label, len(before) - len(after), len(after), reason])
    return after


# --- Nettoyage -----------------------------------------------------------------
# Appel par un fichier extérieur
def clean_dataset():

    # Vérifie que le fichier existe, sinon erreur
    check_file(config.RAW_PATH, "p1_load_explore/explore.py")

    # Lis le fichier
    df = pd.read_csv(config.RAW_PATH)
    print(f"Fichier brut : {len(df)} lignes, {len(df.columns)} colonnes")

    # On ne garde que les colonnes utiles (voir KEEP_COLUMNS dans config.py) :
    # l'ancien index "Unnamed: 0", popularity et les variables audio disparaissent
    df = df[config.KEEP_COLUMNS]
    print(f"Colonnes gardées : {len(df.columns)} -> {df.columns.tolist()}")
    n_raw = len(df)
    log = [["Fichier brut", "–", n_raw, "Point de départ"]]

    # 1. Valeurs manquantes
    df = log_step(log, "Valeurs manquantes", df, df.dropna(), "Titre, artiste et album absents")

    # 2. Danceability hors de [0, 1] (contrôle de sécurité)
    df = log_step(log, "Danceability hors de [0, 1]", df, df[df[config.TARGET].between(0, 1)], "Aucun problème, contrôle validé")

    # 3. Morceaux trop courts
    df = log_step(log, "Durée inférieure à 20 s", df, df[df["duration_ms"] >= config.MIN_DURATION_MS], "Jingles et extraits")

    # 4. Morceaux trop longs
    df = log_step(log, "Durée supérieure à 1 h", df, df[df["duration_ms"] <= config.MAX_DURATION_MS], "Podcasts, bruit blanc et mix")

    # 5. track_id en double (même morceau dans plusieurs genres) : on garde la 1re
    # ligne après avoir tout mélanger (random_state = 42), donc un genre tiré au hasard. 
    df = df.sample(frac=1, random_state=config.RANDOM_STATE)
    df = log_step(log, "Même morceau (même track_id) présent dans plusieurs genres", df, df.drop_duplicates("track_id"), "Un seul genre gardé, au hasard")

    # 6. Même titre + artiste sous des track_id différents.
    title_artist = df["track_name"].str.lower() + " - " + df["artists"].str.lower()
    df = log_step(log, "Même titre et mêmes artistes, mais plusieurs track_id différents", df, df[~title_artist.duplicated()], "Première occurrence gardée")

    # 7. Artiste principal : le 1er de "A;B;C" (aucune ligne retirée, une colonne ajoutée)
    df["main_artist"] = df["artists"].str.split(";").str[0]
    log.append(["Artiste principal isolé", 0, len(df), "Premier artiste crédité gardé"])

    # 8. explicit en nombre : True / False -> 1 / 0 (aucune ligne retirée), pour les modèles
    df["explicit"] = df["explicit"].astype(int)
    log.append(["Explicit converti en 1 ou 0", 0, len(df), "True / False non exploitable tel quel"])


    # Journal de nettoyage : une ligne par étape, puis le total
    log.append(["Total", n_raw - len(df), len(df), "Total retiré / table livrée"])
    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "traitement ou motif"])
    save_table(report, "Journal de nettoyage", config.CLEANING_DIR, "cleaning_log")

    # Table livrée
    config.CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Remettre les index dans l'ordre + ne pas crée de nouvelle colonne pour les nouveaux index 
    df.reset_index(drop=True).to_csv(config.CLEAN_PATH, index=False)
    print(f"Table livrée : {len(df)} lignes -> {config.CLEAN_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    clean_dataset()
