"""Partie 2 : nettoyage du dataset brut.

Besoins : le fichier brut data/raw_data/raw_dataset_spotify.csv, téléchargé par p1_explore.py.

Applique les pistes repérées dans p1_explore.py. Chaque étape est tracée
dans un journal : combien de lignes elle retire et combien il en reste.

Sorties : results/2_cleaning/ (journal en CSV et en image)
"""
import pandas as pd

from outils import config, viz
from outils.display import print_part, print_table

PART_TITLE = "PARTIE 2 : NETTOYAGE DES DONNÉES"


# --- Journal de nettoyage ------------------------------------------------------
def log_step(log, label, before, after, reason):
    """Ajoute une ligne au journal et renvoie `after`, pour écrire :
    df = log_step(log, "1. ...", df, df_filtré, "motif")"""
    log.append([label, len(before) - len(after), len(after), reason])
    return after


# --- Nettoyage -----------------------------------------------------------------
# Appel par un fichier extérieur
def clean_dataset():

    # Vérifie que le fichier existe, sinon erreur
    if not config.RAW_PATH.exists():
        raise FileNotFoundError(
            f"Fichier brut introuvable : {config.RAW_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord la partie 1 : uv run python src/p1_explore.py"
        )

    # Lis le fichier
    df = pd.read_csv(config.RAW_PATH)
    print(f"Fichier brut : {len(df)} lignes, {len(df.columns)} colonnes")

    # On ne garde que les colonnes utiles (voir KEEP_COLUMNS dans config.py) :
    # l'ancien index "Unnamed: 0", popularity et les variables audio disparaissent
    df = df[config.KEEP_COLUMNS]
    print(f"Colonnes gardées : {len(df.columns)} -> {df.columns.tolist()}")
    n_raw = len(df)
    log = [["0. Fichier brut", 0, n_raw, "Point de départ"]]

    # 1. Valeurs manquantes
    df = log_step(log, "1. Valeurs manquantes", df, df.dropna(),
                  "Titre, artiste ou album absent")

    # 2. Danceability hors de [0, 1] (contrôle de sécurité)
    df = log_step(log, "2. Danceability hors [0, 1]", df, df[df[config.TARGET].between(0, 1)],
                  "Valeur impossible")

    # 3. Morceaux trop courts
    df = log_step(log, "3. Durée < 20 s", df, df[df["duration_ms"] >= config.MIN_DURATION_MS],
                  "Jingles et extraits")

    # 4. Morceaux trop longs
    df = log_step(log, "4. Durée > 1 h", df, df[df["duration_ms"] <= config.MAX_DURATION_MS],
                  "Podcasts, bruit blanc, mix")

    print(f"Table nettoyée : {len(df)} lignes")

    # Journal de nettoyage : une ligne par étape, puis le total
    log.append(["Total", n_raw - len(df), len(df), "Total retiré / table nettoyée"])
    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "motif"])

    config.CLEANING_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.CLEANING_LOG_PATH, index=False)
    print_table(report, "Journal de nettoyage")
    viz.render_table(report, config.CLEANING_DIR, "cleaning_log.png")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    clean_dataset()
