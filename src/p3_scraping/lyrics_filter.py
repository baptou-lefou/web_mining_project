"""Partie 3 : choix des chansons dont les paroles sont utilisables (en anglais, ou instrumentales).

Se lance entre lrclib.py et listenbrainz.py : ListenBrainz n'est interrogé que pour ces chansons.

Besoins   : les paroles data/3_scraped/lrclib/lyrics_lrclib.parquet (lrclib.py)
Sorties   : data/3_scraped/lrclib/lyrics_selection.csv, la liste des chansons gardées ;
            results/3_scraping/lyrics_filter_log, le journal des chansons écartées (CSV et image) ;
            results/3_scraping/language_thresholds, les chansons gardées selon le seuil de langue (CSV et image)
Lancement : uv run python src/p3_scraping/lyrics_filter.py   (quelques minutes)

Ce script choisit des chansons, il ne modifie aucune parole : le texte est nettoyé dans
p5_features/lyrics_features.py. Rien n'est appris sur l'ensemble des morceaux, donc aucune
fuite vers le test.
"""
import sys
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402
from p2_clean.clean import log_step  # noqa: E402  même journal que le nettoyage de la partie 2

PART_TITLE = "PARTIE 3 : CHOIX DES CHANSONS SELON LEURS PAROLES"

MIN_ENGLISH_CONFIDENCE = 0.5   # confiance minimum (entre 0 et 1) que les paroles sont en anglais


def filter_lyrics():
    """Garde les chansons en anglais et les instrumentaux, et note combien chaque filtre en écarte."""
    check_file(config.LRCLIB_LYRICS_PATH, "p3_scraping/lrclib.py")
    df = pd.read_parquet(config.LRCLIB_LYRICS_PATH,
                         columns=["track_id", "match_method", "lyrics_found", "instrumental", "plainLyrics"])
    n_raw = len(df)
    log = [["0. Fichier LRCLIB", 0, n_raw, "Point de départ (un morceau de la table nettoyée par ligne)"]]

    # 1. Morceau non trouvé sur LRCLIB
    df = log_step(log, "1. Morceau non trouvé", df, df[df["match_method"] != "not_found"],
                  "Aucun résultat LRCLIB (ni /get, ni /search)")

    # 2. Trouvé, mais ni paroles ni instrumental : rien à mesurer
    # Instrumental : marqué comme tel ET sans paroles. Si LRCLIB donne quand même
    # des paroles (5 morceaux), les paroles l'emportent.
    instrumental = df["instrumental"].fillna(False).astype(bool) & ~df["lyrics_found"]
    df = df.assign(is_instrumental=instrumental.astype(int))
    df = log_step(log, "2. Trouvé, sans paroles", df, df[df["lyrics_found"] | instrumental],
                  "Ni paroles, ni marqué instrumental")

    # 3. Seulement des balises entre crochets, comme [Chorus] ou [Verse 1] : rien n'est chanté
    df["text"] = df["plainLyrics"].fillna("").str.replace(r"\[[^\]]*\]", "", regex=True).str.strip()
    df = log_step(log, "3. Paroles vides", df, df[(df["text"] != "") | (df["is_instrumental"] == 1)],
                  "Seulement des balises entre crochets, aucun mot chanté")

    # 4. Langue : les instrumentaux ne passent pas ce test
    sung = df["is_instrumental"] == 0
    texts = df.loc[sung, "text"].tolist()
    print(f"Détection de la langue de {len(texts)} paroles (quelques minutes)...")
    detector = LanguageDetectorBuilder.from_all_languages().build()
    # Confiance (entre 0 et 1) que le texte est en anglais, et langue la plus probable
    df.loc[sung, "english_confidence"] = detector.compute_language_confidence_in_parallel(texts, Language.ENGLISH)
    languages = detector.detect_languages_in_parallel_of(texts)
    df["language"] = "instrumental"
    df.loc[sung, "language"] = [language.name.lower() if language else "unknown" for language in languages]

    # Combien de morceaux chaque seuil garderait (pour juger le choix de 0,5)
    table = pd.DataFrame({"seuil de confiance": [0.3, 0.5, 0.7, 0.9]})
    table["chansons gardées"] = [(df["english_confidence"] >= threshold).sum() for threshold in table["seuil de confiance"]]
    kept = (df["english_confidence"] >= MIN_ENGLISH_CONFIDENCE).sum()
    table["% des chansons gardées à 0,5"] = table["chansons gardées"] / kept * 100
    save_table(table, "Chansons chantées gardées selon le seuil (anglais)", config.SCRAPING_DIR, "language_thresholds", decimals=1)

    english = (df["english_confidence"] >= MIN_ENGLISH_CONFIDENCE) | (df["is_instrumental"] == 1)
    df = log_step(log, "4. Langue non anglaise", df, df[english],
                  f"Confiance anglais < {MIN_ENGLISH_CONFIDENCE} (instrumentaux gardés)")

    # Journal : une ligne par étape, puis le total
    log.append(["Total", n_raw - len(df), len(df), "Total retiré / chansons gardées"])
    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "motif"])
    save_table(report, "Choix des chansons selon leurs paroles", config.SCRAPING_DIR, "lyrics_filter_log")

    selection = df[["track_id", "is_instrumental", "language", "english_confidence"]]
    selection.to_csv(config.LYRICS_SELECTION_PATH, index=False)
    print(f"Liste : {len(selection)} chansons, dont {selection['is_instrumental'].sum()} instrumentales "
          f"-> {config.LYRICS_SELECTION_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    filter_lyrics()
