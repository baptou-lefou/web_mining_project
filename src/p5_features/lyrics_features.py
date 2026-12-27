"""Partie 5 : nettoyage des paroles LRCLIB, puis variables tirées de ces paroles.

Lancement : uv run python src/p5_features/lyrics_features.py
Besoins :
  - les paroles data/3_scraped/lrclib/lyrics_lrclib.parquet (p3_scraping/lrclib.py) ;
  - la table commune data/4_common_dataset/common_dataset.csv (p4_common_dataset/common_dataset.py) :
    seuls ses morceaux reçoivent des métriques, et on y lit la danceability.

Étapes :
  1. clean_lyrics() : nettoie le texte des morceaux communs, sans changer ce qui est chanté ;
  2. extract_features() : une ligne de métriques par morceau (volume, répétition,
     sentiment, rythme, indicateur) ;
  3. summarize_features() : corrélation de chaque métrique avec la danceability (tableau et graphique).

Tout est calculé morceau par morceau : rien n'est appris sur l'ensemble des
morceaux, donc aucune fuite vers le test.

Sorties : data/5_features/lyrics_clean.parquet (paroles nettoyées, lues aussi par la partie 6),
          data/5_features/lyrics_features.csv (track_id + métriques),
          results/5_features/lyrics/ (corrélations en CSV et en image)
"""
import re
import sys
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from outils.files import check_file  # noqa: E402

PART_TITLE = "PARTIE 5 : VARIABLES TIRÉES DES PAROLES"

# Un mot : lettres ou chiffres (accents compris), avec d'éventuelles apostrophes
# internes : « don't » et « rock'n'roll » comptent pour un mot
WORD_PATTERN = re.compile(r"\w+(?:'\w+)*")

MATTR_WINDOW = 50   # taille de la fenêtre (en mots) de la diversité lexicale (MATTR)

# Une ligne des paroles synchronisées : « [mm:ss.xx] texte » (minutes, secondes, texte)
TIMESTAMP_PATTERN = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\](.*)$")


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


def clean_lyrics():
    """Nettoie les paroles des morceaux communs et les enregistre : les métriques, le TF-IDF,
    Doc2Vec et BERT partent ainsi tous du même texte."""
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py")
    check_file(config.LRCLIB_LYRICS_PATH, "p3_scraping/lrclib.py")
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "is_instrumental"])
    lyrics = pd.read_parquet(config.LRCLIB_LYRICS_PATH,
                             columns=["track_id", "duration_s", "plainLyrics", "syncedLyrics"])
    df = common.merge(lyrics, on="track_id", validate="one_to_one")
    df["lyrics_clean"] = df["plainLyrics"].fillna("").map(clean_text)   # instrumental : texte vide

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df[["track_id", "is_instrumental", "lyrics_clean"]].to_parquet(config.LYRICS_CLEAN_PATH, index=False)
    print(f"{len(df)} paroles nettoyées -> {config.LYRICS_CLEAN_PATH.relative_to(config.ROOT)}")
    return df


# --- Métriques ----------------------------------------------------------------------
def words(text):
    """Liste des mots des paroles, en minuscules."""
    return WORD_PATTERN.findall(text.lower())


def mattr(word_list, window=MATTR_WINDOW):
    """Diversité lexicale MATTR : part de mots différents dans chaque fenêtre de
    `window` mots consécutifs (mots 1 à 50, puis 2 à 51...), en moyenne.
    Toutes les fenêtres ont la même taille : la longueur du texte ne joue plus.
    Texte plus court que la fenêtre : part de mots différents sur tout le texte.
    Aucun mot : NaN (non calculable)."""
    n = len(word_list)
    if n == 0:
        return float("nan")
    if n <= window:
        return len(set(word_list)) / n

    n_windows = n - window + 1
    total = 0
    for start in range(n_windows):
        total += len(set(word_list[start:start + window])) / window
    return total / n_windows


def lines(text):
    """Lignes des paroles, chacune ramenée à ses mots en minuscules :
    « Oh, baby! » et « oh baby » donnent la même ligne. Lignes sans mot ignorées."""
    result = []
    for line in text.split("\n"):
        line_words = words(line)
        if line_words:
            result.append(" ".join(line_words))
    return result


def repeated_line_ratio(line_list):
    """Part des lignes qui répètent une ligne déjà chantée :
    1 − lignes différentes / lignes. Aucune ligne : NaN (non calculable)."""
    if len(line_list) == 0:
        return float("nan")
    return 1 - len(set(line_list)) / len(line_list)


# Sentiment avec VADER : un dictionnaire fixe d'environ 7 500 mots anglais notés de
# −4 à +4 (« love » ≈ +3,2, « hate » ≈ −2,7), corrigés par des règles (négation
# « not good », « very », MAJUSCULES, « ! », « but »). Rien n'est appris sur nos
# données : pas de fuite. Pour un texte, VADER renvoie :
#   - compound : bilan global, somme des notes ramenée entre −1 et +1 par
#                somme / √(somme² + 15) ;
#   - pos, neg : part du texte positive / négative (entre 0 et 1).
#
# Pourquoi ligne par ligne, puis la moyenne des lignes (version B), et pas le texte
# entier en un seul appel (version A) ? Les deux ont été mesurées :
#   - sur une chanson entière, la somme des notes devient très grande et compound
#     colle à +1 ou −1 (une somme de 20 donne déjà 0,98) : 59 % des morceaux
#     dépassaient ±0,95. Le score ne distingue plus « un peu » de « très » positif ;
#   - VADER est fait pour des phrases courtes (des tweets) : sur une ligne, la somme
#     reste petite et la formule marche bien. Aucun morceau saturé en version B ;
#   - les deux versions classent les morceaux presque pareil (Spearman 0,94 entre
#     les deux compound) : on ne perd rien, et la version B est 3 fois plus rapide.
VADER = SentimentIntensityAnalyzer()


def line_sentiment(text):
    """Sentiment moyen des lignes du morceau : compound, pos et neg de VADER,
    calculés ligne par ligne puis moyennés (une ligne neutre compte pour 0).
    Les lignes sont celles qui contiennent au moins un mot, mais gardées telles
    quelles (contrairement à lines()) : VADER se sert des majuscules et des « ! ».
    Aucune ligne (instrumental) : NaN, le sentiment n'est pas calculable."""
    text_lines = [line for line in text.split("\n") if words(line)]
    if len(text_lines) == 0:
        return {"compound": float("nan"), "pos": float("nan"), "neg": float("nan")}

    scores = [VADER.polarity_scores(line) for line in text_lines]
    return {
        "compound": sum(score["compound"] for score in scores) / len(scores),
        "pos": sum(score["pos"] for score in scores) / len(scores),
        "neg": sum(score["neg"] for score in scores) / len(scores),
    }


def sung_times(synced):
    """Horodatages (en secondes, triés) des lignes synchronisées qui contiennent au
    moins un mot. Le texte de la ligne passe par clean_text() comme les paroles :
    une ligne « [Chorus] » ou « [Originally by Wham!] » devient vide et est ignorée,
    comme les lignes vides horodatées (pauses, solos).
    Pas de paroles synchronisées : liste vide."""
    if not isinstance(synced, str):
        return []
    times = []
    for line in synced.split("\n"):
        match = TIMESTAMP_PATTERN.match(line.strip())
        if match and words(clean_text(match.group(3))):
            minutes = int(match.group(1))
            seconds = float(match.group(2))
            times.append(minutes * 60 + seconds)
    return sorted(times)   # trié : quelques morceaux ont leurs horodatages dans le désordre


def vocal_coverage(times, duration_s):
    """Part du morceau où l'on chante : (dernière ligne chantée − première) / durée.
    Aucune ligne chantée : NaN. Dernière ligne après la fin du morceau Spotify : les
    paroles ont été synchronisées sur une autre version (live, version longue...),
    la valeur serait fausse (jusqu'à 5 fois la durée) : NaN aussi."""
    if len(times) == 0 or times[-1] > duration_s:
        return float("nan")
    return (times[-1] - times[0]) / duration_s


def extract_features(df):
    """Une ligne par morceau de la table commune : track_id + métriques.
    Chaque valeur ne dépend que des paroles du morceau lui-même."""
    features = df[["track_id"]].copy()
    word_lists = df["lyrics_clean"].map(words)  # les mots de chaque morceau (liste vide si instrumental)
    line_lists = df["lyrics_clean"].map(lines)  # les lignes de chaque morceau (liste vide si instrumental)

    # --- Volume (instrumentaux : 0) ---
    # Nombre de mots (instrumental : texte vide, donc 0)
    features["n_words"] = word_lists.map(len)

    # Débit : mots par minute, sur la durée Spotify du morceau (toujours ≥ 20 s,
    # voir p2_clean/clean.py). Instrumental : 0 mot, donc 0.
    features["words_per_minute"] = features["n_words"] / (df["duration_s"] / 60)

    # --- Répétition (instrumentaux : NaN, pas de texte à comparer) ---
    # Diversité lexicale MATTR (fenêtre de 50 mots) : proche de 1 = varié,
    # proche de 0 = quelques mots qui tournent en boucle
    features["lexical_diversity"] = word_lists.map(mattr)

    # Part de lignes répétées : 0 = aucune ligne chantée deux fois,
    # proche de 1 = quelques lignes (refrain, accroche) reprises en boucle
    features["repeated_line_ratio"] = line_lists.map(repeated_line_ratio)

    # --- Sentiment (instrumentaux : NaN) ---
    # VADER ligne par ligne, puis moyenne des lignes (voir line_sentiment). Environ 1 min.
    sentiments = df["lyrics_clean"].map(line_sentiment)   # un dictionnaire par morceau
    features["sentiment_compound"] = sentiments.map(lambda scores: scores["compound"])  # bilan, de −1 à +1
    features["sentiment_pos"] = sentiments.map(lambda scores: scores["pos"])            # part positive
    features["sentiment_neg"] = sentiments.map(lambda scores: scores["neg"])            # part négative

    # --- Rythme, tiré des paroles synchronisées (instrumentaux et sans synchro : NaN) ---
    time_lists = df["syncedLyrics"].map(sung_times)   # horodatages des lignes chantées
    # Temps avant la première ligne chantée, en secondes (aucune ligne : NaN)
    features["intro_s"] = time_lists.map(lambda times: times[0] if times else float("nan"))
    # Part du morceau où l'on chante, entre 0 et 1. On ne connaît que le début de la
    # dernière ligne, pas sa fin : la valeur est un peu sous-estimée.
    features["vocal_coverage"] = [vocal_coverage(times, duration_s)
                                  for times, duration_s in zip(time_lists, df["duration_s"])]

    # --- Indicateur ---
    # 1 = instrumental (marqué comme tel par LRCLIB, sans paroles), calculé dans p3_scraping/lyrics_filter.py
    features["is_instrumental"] = df["is_instrumental"]

    features.to_csv(config.LYRICS_FEATURES_PATH, index=False)
    print(f"\n{len(features)} morceaux, {len(features.columns) - 1} métriques "
          f"-> {config.LYRICS_FEATURES_PATH.relative_to(config.ROOT)}")
    return features


def summarize_features(features):
    """Récapitulatif : corrélation de Spearman de chaque métrique avec la danceability,
    de la plus forte à la plus faible (en valeur absolue). Tableau + graphique.
    Spearman : corrélation des rangs (ne suppose pas de relation linéaire)."""
    clean = pd.read_csv(config.COMMON_PATH, usecols=["track_id", config.TARGET])
    df = features.merge(clean, on="track_id")

    rows = []
    for name in features.columns.drop("track_id"):
        rows.append({
            "métrique": name,
            "morceaux avec une valeur": df[name].notna().sum(),
            "NaN": df[name].isna().sum(),
            "Spearman avec la danceability": df[name].corr(df[config.TARGET], method="spearman"),
        })
    summary = pd.DataFrame(rows)
    # Tri par force de la relation, quel que soit son sens (+ ou −)
    summary = summary.sort_values("Spearman avec la danceability", key=abs, ascending=False)

    print_section("Récapitulatif")
    print_table(summary.set_index("métrique"), "Corrélation de chaque métrique avec la danceability", decimals=3)
    summary.to_csv(config.LYRICS_DIR / "lyrics_correlations.csv", index=False)
    viz.plot_lyrics_correlations(summary, config.LYRICS_DIR)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    summarize_features(extract_features(clean_lyrics()))
