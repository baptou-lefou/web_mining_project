"""Partie 4 : variables tirées des paroles LRCLIB (text mining).

Lancement : uv run python src/p4_lyrics_features.py
Besoins :
  - les paroles data/3_scraped_data/lrclib/lyrics_lrclib.parquet
    (collectées par src/scrapping/lrclib/lrclib_lyrics.py) ;
  - la table nettoyée data/2_clean_data/clean_dataset_spotify.csv (p2_clean.py),
    pour comparer les métriques à la danceability.

Étapes :
  1. clean_lyrics() : garde les morceaux avec des paroles en anglais (et les
     instrumentaux), puis nettoie le texte. Chaque filtre est tracé dans un journal ;
  2. extract_features() : une ligne de métriques par morceau (volume, répétition,
     style, sentiment, rythme, indicateur). Chaque métrique est ensuite comparée à
     la danceability (check_feature) ;
  3. summarize_features() : tableau récapitulatif des corrélations et graphique.

Tout est calculé morceau par morceau : rien n'est appris sur l'ensemble des
morceaux, donc aucune fuite vers le test. Un morceau retiré ici reste dans le
dataset : ses métriques seront simplement vides (NaN) à la jointure.
Le parquet LRCLIB et la table nettoyée ne sont jamais modifiés.

Sorties : data/4_features_data/lyrics_clean.parquet (paroles nettoyées),
          data/4_features_data/lyrics_features.csv (track_id + métriques),
          results/4_lyrics/ (journal de nettoyage, corrélations en CSV et en image)
"""
import re
from collections import Counter

import pandas as pd
from lingua import Language, LanguageDetectorBuilder
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from outils import config, viz
from outils.display import print_part, print_section, print_table
from p2_clean import log_step  # même journal que le nettoyage de la partie 2

PART_TITLE = "PARTIE 4 : VARIABLES TIRÉES DES PAROLES"

MIN_ENGLISH_CONFIDENCE = 0.5   # confiance minimum (entre 0 et 1) que les paroles sont en anglais
LOG_PATH = config.LYRICS_DIR / "lyrics_cleaning_log.csv"

# Un mot : lettres ou chiffres (accents compris), avec d'éventuelles apostrophes
# internes : « don't » et « rock'n'roll » comptent pour un mot
WORD_PATTERN = re.compile(r"\w+(?:'\w+)*")

MATTR_WINDOW = 50   # taille de la fenêtre (en mots) de la diversité lexicale (MATTR)

# Vocalises : syllabes sans vrai sens (les formes les plus fréquentes du corpus), plus
# « baby », mot de remplissage typique de la pop. Écartés car ambigus : « o », « yo », « nah », « huh »
VOCABLES = {"oh", "ohh", "ooh", "oooh", "oo", "ah", "ahh", "aah", "yeah", "yea",
            "la", "na", "da", "doo", "ba", "hey", "uh", "whoa", "woah", "woo",
            "eh", "ay", "ayy", "aye", "ha", "mm", "mmm", "hmm", "baby"}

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


# --- Étape 0 : nettoyage --------------------------------------------------------------
def clean_lyrics():
    """Garde les paroles en anglais et les instrumentaux, nettoie le texte, écrit
    lyrics_clean.parquet et le journal de nettoyage."""

    # Vérifie que les paroles ont été collectées
    if not config.LRCLIB_LYRICS_PATH.exists():
        raise FileNotFoundError(
            f"Paroles introuvables : {config.LRCLIB_LYRICS_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord la collecte : uv run python src/scrapping/lrclib/lrclib_lyrics.py"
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

    config.LYRICS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(LOG_PATH, index=False)
    print_table(report, "Journal de nettoyage des paroles")
    viz.render_table(report, config.LYRICS_DIR, "lyrics_cleaning_log.png")

    # Table livrée : les paroles restent dans data/ (ignoré par Git)
    keep = ["track_id", "duration_s", "is_instrumental", "has_synced", "lyrics_clean",
            "syncedLyrics", "language", "english_confidence"]
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = df[keep].reset_index(drop=True)
    df.to_parquet(config.LYRICS_CLEAN_PATH, index=False)
    print(f"Table livrée : {len(df)} morceaux ({df['is_instrumental'].sum()} instrumentaux) "
          f"-> {config.LYRICS_CLEAN_PATH.relative_to(config.ROOT)}")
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


def top_line_share(line_list):
    """Part de la ligne la plus répétée : ses apparitions / nombre de lignes.
    Aucune ligne répétée : 0 (sinon la valeur ne dépendrait que de la longueur).
    Aucune ligne : NaN (non calculable)."""
    if len(line_list) == 0:
        return float("nan")
    top_count = Counter(line_list).most_common(1)[0][1]  # apparitions de la ligne la plus fréquente
    if top_count < 2:
        return 0.0
    return top_count / len(line_list)


def share_of_words(word_list, word_set):
    """Part des mots du morceau qui sont dans word_set.
    Aucun mot (instrumental) : 0, comme toutes les métriques de style."""
    if len(word_list) == 0:
        return 0.0
    n_found = sum(word in word_set for word in word_list)
    return n_found / len(word_list)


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


def extract_features():
    """Une ligne par morceau de lyrics_clean.parquet : track_id + métriques.
    Chaque valeur ne dépend que des paroles du morceau lui-même."""
    if not config.LYRICS_CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"Paroles nettoyées introuvables : {config.LYRICS_CLEAN_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord clean_lyrics() (uv run python src/p4_lyrics_features.py)"
        )
    df = pd.read_parquet(config.LYRICS_CLEAN_PATH)
    features = df[["track_id"]].copy()
    word_lists = df["lyrics_clean"].map(words)  # les mots de chaque morceau (liste vide si instrumental)
    line_lists = df["lyrics_clean"].map(lines)  # les lignes de chaque morceau (liste vide si instrumental)

    # --- Volume (instrumentaux : 0) ---
    # Nombre de mots (instrumental : texte vide, donc 0)
    features["n_words"] = word_lists.map(len)

    # Débit : mots par minute, sur la durée Spotify du morceau (toujours ≥ 20 s,
    # voir p2_clean.py). Instrumental : 0 mot, donc 0.
    features["words_per_minute"] = features["n_words"] / (df["duration_s"] / 60)

    # --- Répétition (instrumentaux : NaN, pas de texte à comparer) ---
    # Diversité lexicale MATTR (fenêtre de 50 mots) : proche de 1 = varié,
    # proche de 0 = quelques mots qui tournent en boucle
    features["lexical_diversity"] = word_lists.map(mattr)

    # Part de lignes répétées : 0 = aucune ligne chantée deux fois,
    # proche de 1 = quelques lignes (refrain, accroche) reprises en boucle
    features["repeated_line_ratio"] = line_lists.map(repeated_line_ratio)

    # Part de la ligne la plus répétée : proche de 1 = une seule accroche en boucle,
    # 0 = aucune ligne chantée deux fois
    features["top_line_share"] = line_lists.map(top_line_share)

    # --- Style (instrumentaux : 0) ---
    # Part de vocalises (oh, yeah, la, na, hey, baby... voir VOCABLES)
    features["share_vocables"] = word_lists.map(lambda word_list: share_of_words(word_list, VOCABLES))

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
    # 1 = instrumental (marqué comme tel par LRCLIB, sans paroles), calculé dans clean_lyrics()
    features["is_instrumental"] = df["is_instrumental"]

    features.to_csv(config.LYRICS_FEATURES_PATH, index=False)
    print(f"\n{len(features)} morceaux, {len(features.columns) - 1} métriques "
          f"-> {config.LYRICS_FEATURES_PATH.relative_to(config.ROOT)}")
    return features


def check_feature(features, name):
    """Affiche, pour une métrique : describe(), le nombre de NaN, la corrélation
    de Spearman avec la danceability et 3 exemples (bas, médian, haut)."""
    clean = pd.read_csv(config.CLEAN_PATH, usecols=["track_id", "track_name", "main_artist", config.TARGET])
    df = features[["track_id", name]].merge(clean, on="track_id")
    if name != "is_instrumental":   # sinon la colonne est déjà là (c'est la métrique vérifiée)
        lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH, columns=["track_id", "is_instrumental"])
        df = df.merge(lyrics, on="track_id")
    sung = df[df["is_instrumental"] == 0]

    print_section(name)
    print_table(df[name].describe(), f"describe() de {name}")
    print(f"NaN : {df[name].isna().sum()} sur {len(df)} morceaux")

    # Spearman : corrélation des rangs (ne suppose pas de relation linéaire)
    corr = pd.DataFrame({
        "morceaux": ["tous (instrumentaux compris)", "chantés seulement"],
        "n": [df[name].notna().sum(), sung[name].notna().sum()],
        "Spearman avec la danceability": [df[name].corr(df[config.TARGET], method="spearman"),
                                          sung[name].corr(sung[config.TARGET], method="spearman")],
    })
    print_table(corr, f"Corrélation de {name} avec la danceability", decimals=3)

    # 3 exemples parmi les morceaux chantés : 10 %, 50 % et 90 % des valeurs
    ordered = sung.dropna(subset=[name]).sort_values(name).reset_index(drop=True)
    examples = ordered.iloc[[int(q * (len(ordered) - 1)) for q in [0.1, 0.5, 0.9]]]
    examples = examples[["track_name", "main_artist", name, config.TARGET]]
    examples.index = ["bas (10 %)", "médian (50 %)", "haut (90 %)"]
    print_table(examples, f"Exemples de {name}")


def summarize_features(features):
    """Récapitulatif : corrélation de Spearman de chaque métrique avec la danceability,
    de la plus forte à la plus faible (en valeur absolue). Tableau + graphique."""
    clean = pd.read_csv(config.CLEAN_PATH, usecols=["track_id", config.TARGET])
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
    clean_lyrics()
    features = extract_features()
    for name in features.columns.drop("track_id"):
        check_feature(features, name)
    summarize_features(features)
