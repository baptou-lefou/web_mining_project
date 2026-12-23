"""Partie 4 : nettoyage des paroles LRCLIB (quels morceaux ont des paroles anglaises ?).

Lancement : uv run python src/p4_common_dataset/lyrics_clean.py
Besoins : les paroles data/3_scraped/lrclib/lyrics_lrclib.parquet
          (collectées par src/p3_scraping/lrclib.py).

clean_lyrics() garde les morceaux avec des paroles en anglais (et les instrumentaux),
puis nettoie le texte. Chaque filtre est tracé dans un journal. Rien n'est appris sur
l'ensemble des morceaux, donc aucune fuite vers le test. Le parquet LRCLIB n'est jamais modifié.

Sorties : data/4_common_dataset/lyrics_clean.parquet (paroles nettoyées), lu par common_dataset.py,
          lyrics_features.py et lyrics_preprocessing.py ;
          results/4_common_dataset/ (journal de nettoyage, en CSV et en image)
"""
import re
import sys
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_table  # noqa: E402
from p2_clean.clean import log_step  # noqa: E402  même journal que le nettoyage de la partie 2

PART_TITLE = "PARTIE 4 : NETTOYAGE DES PAROLES"

MIN_ENGLISH_CONFIDENCE = 0.5   # confiance minimum (entre 0 et 1) que les paroles sont en anglais
LOG_PATH = config.COMMON_DIR / "lyrics_cleaning_log.csv"


# --- Nettoyage du texte ------------------------------------------------------------
def clean_text(text):
    """Nettoie les paroles d'un morceau, sans changer ce qui est chanté."""
    # Balises entre crochets : [Chorus], [Verse 1], [PRINCE CHARMING], [offset:0]...
    # Elles ne sont pas chantées. Les lignes entre parenthèses (chœurs) sont gardées.
    text = re.sub(r"\[[^\]]*\]", "", text)

    # Apostrophes typographiques -> apostrophe simple (sinon « you’re » ≠ « you're »)
    text = text.replace("’", "'").replace("‘", "'")

    # Chaque ligne : espaces multiples ramenés à un seul, espaces en bout de ligne retirés
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)

    # 3 sauts de ligne ou plus -> une seule ligne vide (elle sépare les couplets)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- Étape 0 : nettoyage --------------------------------------------------------------
def clean_lyrics():
    """Garde les paroles en anglais et les instrumentaux, nettoie le texte, écrit
    lyrics_clean.parquet et le journal de nettoyage."""

    # Vérifie que les paroles ont été collectées
    if not config.LRCLIB_LYRICS_PATH.exists():
        raise FileNotFoundError(
            f"Paroles introuvables : {config.LRCLIB_LYRICS_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord la collecte : uv run python src/p3_scraping/lrclib.py"
        )

    columns = ["track_id", "duration_s", "match_method", "lyrics_found", "instrumental",
               "has_synced", "plainLyrics", "syncedLyrics"]
    df = pd.read_parquet(config.LRCLIB_LYRICS_PATH, columns=columns)
    n_raw = len(df)
    print(f"Fichier LRCLIB : {n_raw} morceaux")
    log = [["0. Fichier LRCLIB", 0, n_raw, "Point de départ (un morceau de la table nettoyée par ligne)"]]

    # 1. Morceau non trouvé sur LRCLIB
    df = log_step(log, "1. Morceau non trouvé", df, df[df["match_method"] != "not_found"],
                  "Aucun résultat LRCLIB (ni /get, ni /search)")

    # 2. Trouvé, mais ni paroles ni instrumental : rien à mesurer
    instrumental = df["instrumental"].fillna(False).astype(bool)
    no_result = ~df["lyrics_found"] & ~instrumental
    df = log_step(log, "2. Trouvé, sans paroles", df, df[~no_result],
                  "Ni paroles, ni marqué instrumental")

    # Instrumental : marqué comme tel ET sans paroles. Si LRCLIB donne quand même
    # des paroles (5 morceaux), les paroles l'emportent.
    df = df.copy()
    df["is_instrumental"] = (df["instrumental"].fillna(False).astype(bool) & ~df["lyrics_found"]).astype(int)
    df["has_synced"] = df["has_synced"].astype(int)

    # 3. Nettoyage du texte (aucune ligne retirée)
    df["lyrics_clean"] = df["plainLyrics"].fillna("").map(clean_text)
    df.loc[df["is_instrumental"] == 1, "lyrics_clean"] = ""
    log.append(["3. Nettoyage du texte", 0, len(df),
                "Balises [...], apostrophes, espaces et lignes vides en trop"])

    # 4. Paroles vides une fois nettoyées (par exemple : seulement des balises)
    empty = (df["lyrics_clean"] == "") & (df["is_instrumental"] == 0)
    df = log_step(log, "4. Paroles vides après nettoyage", df, df[~empty],
                  "Plus aucun texte après le nettoyage")

    # 5. Langue : les instrumentaux ne passent pas ce test
    sung = df["is_instrumental"] == 0
    print(f"Détection de la langue de {sung.sum()} paroles (quelques minutes)...")
    detector = LanguageDetectorBuilder.from_all_languages().build()
    texts = df.loc[sung, "lyrics_clean"].tolist()

    # Confiance (entre 0 et 1) que le texte est en anglais, et langue la plus probable
    df["english_confidence"] = float("nan")
    df.loc[sung, "english_confidence"] = detector.compute_language_confidence_in_parallel(texts, Language.ENGLISH)
    languages = detector.detect_languages_in_parallel_of(texts)
    df["language"] = "instrumental"
    df.loc[sung, "language"] = [lang.name.lower() if lang else "unknown" for lang in languages]

    # Combien de morceaux chaque seuil garderait (pour juger le choix de 0,5)
    thresholds = pd.DataFrame({
        "seuil de confiance": [0.3, 0.5, 0.7, 0.9],
        "morceaux chantés gardés": [(df.loc[sung, "english_confidence"] >= s).sum() for s in [0.3, 0.5, 0.7, 0.9]],
    })
    print_table(thresholds, "Morceaux chantés gardés selon le seuil (anglais)")

    english = (df["english_confidence"] >= MIN_ENGLISH_CONFIDENCE) | (df["is_instrumental"] == 1)
    df = log_step(log, "5. Langue non anglaise", df, df[english],
                  f"Confiance anglais < {MIN_ENGLISH_CONFIDENCE} (instrumentaux gardés)")

    # Journal de nettoyage : une ligne par étape, puis le total
    log.append(["Total", n_raw - len(df), len(df), "Total retiré / table livrée"])
    report = pd.DataFrame(log, columns=["étape", "lignes retirées", "lignes restantes", "motif"])

    config.COMMON_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(LOG_PATH, index=False)
    print_table(report, "Journal de nettoyage des paroles")
    viz.render_table(report, config.COMMON_DIR, "lyrics_cleaning_log.png")

    # Table livrée : les paroles restent dans data/
    keep = ["track_id", "duration_s", "is_instrumental", "has_synced", "lyrics_clean",
            "syncedLyrics", "language", "english_confidence"]
    config.COMMON_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = df[keep].reset_index(drop=True)
    df.to_parquet(config.LYRICS_CLEAN_PATH, index=False)
    print(f"Table livrée : {len(df)} morceaux ({df['is_instrumental'].sum()} instrumentaux) "
          f"-> {config.LYRICS_CLEAN_PATH.relative_to(config.ROOT)}")
    return df


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    clean_lyrics()
