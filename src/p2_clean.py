"""Partie 2 : nettoyage du dataset brut.

Besoins : le fichier brut data/raw_data/raw_dataset_spotify.csv, téléchargé par p1_explore.py.

Applique les pistes repérées dans p1_explore.py, ne garde que les morceaux en
anglais (pour le text mining), puis tire un échantillon de 10 000 morceaux
stratifié sur la danceability. Chaque étape est tracée dans un
journal : combien de lignes elle retire et combien il en reste.

Sorties : data/clean_data/clean_dataset_spotify.csv (table nettoyée),
          results/2_cleaning/ (journal en CSV et en image)
"""
import pandas as pd
from lingua import Language, LanguageDetectorBuilder
from sklearn.model_selection import train_test_split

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
    df = log_step(log, "1. Valeurs manquantes", df, df.dropna(),"Titre, artiste et album absent")

    # 2. Danceability hors de [0, 1] (contrôle de sécurité)
    df = log_step(log, "2. Danceability hors [0, 1]", df, df[df[config.TARGET].between(0, 1)],"Rien effectué, test validé")

    # 3. Morceaux trop courts
    df = log_step(log, "3. Durée < 20 s", df, df[df["duration_ms"] >= config.MIN_DURATION_MS],"Jingles et extraits, pas des morceaux conventionnels")

    # 4. Morceaux trop longs
    df = log_step(log, "4. Durée > 1 h", df, df[df["duration_ms"] <= config.MAX_DURATION_MS],"Podcasts, bruit blanc, mix, pas des morceaux conventionnels")

    # 5. Genres non anglophones (liste NON_ENGLISH_GENRES dans config.py), avant le
    # dédoublonnage : on retire tout track_id présent dans au moins un de ces genres
    # (un morceau à la fois en "pop" et en "pop-film" est retiré, quel que soit le genre tiré ensuite)
    non_english_ids = df.loc[df["track_genre"].isin(config.NON_ENGLISH_GENRES), "track_id"]
    df = log_step(log, "5. Genres non anglophones", df, df[~df["track_id"].isin(non_english_ids)], "Morceau présent dans un genre d'une autre langue (k-pop, spanish...)")

    # 6. track_id en double (même morceau dans plusieurs genres) : on garde la 1re
    # ligne après avoir tout mélanger (random_state = 42), donc un genre tiré au hasard. 
    df = df.sample(frac=1, random_state=config.RANDOM_STATE)
    df = log_step(log, "6. track_id en double", df, df.drop_duplicates("track_id"), "Même morceau dans plusieurs genres (Suppression aléatoire)")

    # 7. Même titre + artiste sous des track_id différents.
    title_artist = df["track_name"].str.lower() + " - " + df["artists"].str.lower()
    df = log_step(log, "7. Même titre + artiste", df, df[~title_artist.duplicated()],"Même morceau sous d'autres track_id (Conservation du 1er)")

    # 8. Langue du titre + album, devinée par lingua : on ne garde que l'anglais(PAroles en anglais plus tard à traiter)
    # Le titre seul est souvent trop court, l'album ajoute des mots.
    # Le détecteur est limité aux langues fréquentes du dataset : plus rapide et
    # moins d'erreurs sur les titres courts.
    detector = LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.SPANISH, Language.PORTUGUESE, Language.FRENCH,
        Language.GERMAN, Language.ITALIAN, Language.SWEDISH, Language.DUTCH,
        Language.POLISH, Language.TURKISH, Language.MALAY, Language.INDONESIAN,
    ).build()
    text = df["track_name"] + ". " + df["album_name"]
    languages = detector.detect_languages_in_parallel_of(text.tolist())  # une langue par morceau
    is_english = [language == Language.ENGLISH for language in languages]
    df = log_step(log, "8. Titre non anglais", df, df[is_english], "Langue du titre + album devinée par lingua")

    # 9. Artiste principal : le 1er de "A;B;C" (aucune ligne retirée, une colonne ajoutée)
    df["main_artist"] = df["artists"].str.split(";").str[0]
    log.append(["9. Artiste principal", 0, len(df), "Conserver le 1er artiste de A;B;C"])

    # 10. explicit en nombre : True / False -> 1 / 0 (aucune ligne retirée), pour les modèles
    df["explicit"] = df["explicit"].astype(int)
    log.append(["10. explicit en 1 / 0", 0, len(df), "True / False -> 1 / 0, lisible par les modèles"])

    print(f"Table nettoyée : {len(df)} lignes")

    # 11. Échantillon de 10 000 morceaux, stratifié sur la danceability : on coupe
    # la danceability en 50 groupes de même taille (qcut), puis on tire la même
    # proportion dans chaque groupe 
    #Cela est fait pour conserver la distribution de la danceabilité
    groups = pd.qcut(df[config.TARGET], q=config.N_BINS, labels=False, duplicates="drop")
    # Utilisation détournée de train test, pour chercher un échantillon de 10 000
    sample, _ = train_test_split(df, train_size=config.SAMPLE_SIZE, stratify=groups,random_state=config.RANDOM_STATE)
    df = log_step(log, "11. Échantillon stratifié", df, sample, "Taille de travail (10 000 morceaux)")

    # Journal de nettoyage : une ligne par étape, puis le total
    log.append(["Total", n_raw - len(df), len(df), "Total retiré / table livrée"])
    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "motif"])

    config.CLEANING_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.CLEANING_LOG_PATH, index=False)
    print_table(report, "Journal de nettoyage")
    viz.render_table(report, config.CLEANING_DIR, "cleaning_log.png")

    # Table livrée
    config.CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Remettre les index dans l'ordre + ne pas crée de nouvelle colonne pour les nouveaux index 
    df.reset_index(drop=True).to_csv(config.CLEAN_PATH, index=False)
    print(f"Table livrée : {len(df)} lignes -> {config.CLEAN_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    clean_dataset()
