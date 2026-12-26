"""Partie 6, script 1 sur 5 : prétraitement des paroles (texte brut -> liste de mots propres).

Rôle : préparer le texte, et rien d'autre. Chaque chanson entre comme un texte brut et ressort
comme une suite de lemmes (« I'm dancing, oh! » -> « dance oh »).
Il ne calcule aucun vecteur : c'est le rôle des scripts 2 (lyrics_tfidf.py) et 3
(lyrics_doc2vec.py), qui partent de ces lemmes. Le script 4 (bert_vectors.py) lit le texte brut.

Lancement : uv run python src/p6_text_mining/lyrics_preprocessing.py   (environ 1 minute 30)
Besoins :
  - les paroles nettoyées data/4_common_dataset/lyrics_clean.parquet
    (produites par p4_common_dataset/lyrics_clean.py) ;
  - la table commune data/4_common_dataset/common_dataset.csv (p4_common_dataset/common_dataset.py),
    pour les titres, les artistes et le découpage train / test.

Étapes :
  1. describe_corpus() : taille, provenance, critères de sélection et qualité du corpus ;
  2a. normalize_text() : nettoyage du texte (minuscules, contractions, ponctuation,
      chiffres, alphabets non latins) ;
  2b. nltk.word_tokenize() : découpage en tokens (unigrammes). Le texte ne contient plus que des
      lettres et des espaces : « gonna », déjà développé, n'est donc pas coupé en « gon » + « na » ;
  2c. remove_stopwords() : retrait des mots vides (liste nltk + would, could, us)
      et des tokens d'une seule lettre. Les vocalises (oh, yeah, baby...) sont gardées ;
  2d. lemmatize_documents() : chaque mot ramené à sa forme de base (lemmatisation WordNet) ;
  save_lemmas() : enregistre les lemmes de l'étape 2d, le résultat de ce script ;
  2e. justify_frequency() : choisit les seuils pour retirer les termes trop rares (min_df) ou
      trop répandus (max_df), comptés sur le train. lyrics_tfidf.py réutilise ces seuils.
Les fonctions justify_...() montrent d'où vient chaque choix. Elles ne changent pas les lemmes.

Outils repris du cours (exercices 6 à 9 de mlsmm2153) : nltk pour les tokens,
les mots vides et la lemmatisation.

Un document = les paroles d'un morceau chanté. Les instrumentaux n'ont pas de texte :
ils restent dans le dataset, avec un texte vide (vecteur TF-IDF à zéro).

Corpus : les morceaux présents dans toutes les sources, avec le découpage train / test de
la table commune (groupé par artiste). Tout ce qui apprend sur le corpus (vocabulaire,
seuils de fréquence...) n'utilise que les documents du train.

Sorties :
  - data/6_text_mining/lyrics_lemmas.parquet : track_id et lemmes de chaque morceau de la table
    commune (texte vide pour un instrumental) ;
  - results/6_text_mining/lyrics/ : tableaux (CSV et image) qui justifient chaque choix, figures.
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402
from p5_features.lyrics_features import words  # noqa: E402

PART_TITLE = "PARTIE 6 : PRÉTRAITEMENT DES PAROLES"

# Caractères « non latins » : tout ce qui n'est ni un alphabet latin (accents compris,
# \x00-\u024F), ni de la ponctuation typographique (\u2000-\u206F), ni un espace
NON_LATIN = re.compile(r"[^\x00-\u024F\u2000-\u206F\s]")


# --- Données -------------------------------------------------------------------
def load_corpus():
    """Les paroles des morceaux de la table commune, avec le titre, l'artiste principal
    et le côté du découpage (train / test) de chaque morceau."""
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py")
    lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH,
                             columns=["track_id", "is_instrumental", "lyrics_clean"])
    # La danceability ne sert qu'à justifier des choix et à explorer, toujours sur le train seulement
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "track_name", "main_artist", config.TARGET, "split"])
    return lyrics.merge(common, on="track_id")   # ne garde que les morceaux de la table commune


def vocabulary(documents):
    """Tous les mots différents d'une colonne de listes de mots."""
    return {token for tokens in documents for token in tokens}


# --- Étape 1 : description du corpus ------------------------------------------
def describe_corpus(corpus, docs):
    """Taille, provenance, critères de sélection et qualité du corpus.
    Rien n'est appris ici : on décrit seulement les textes (pas de fuite)."""
    # Provenance : le journal de clean_lyrics() (p4_common_dataset/lyrics_clean.py)
    cleaning_log = pd.read_csv(config.COMMON_DIR / "lyrics_cleaning_log.csv")

    lyrics = docs["lyrics_clean"]
    n_words = lyrics.map(lambda text: len(words(text)))

    # Doublons : même texte pour plusieurs track_id (remix, live, rééditions, reprises...)
    exact = lyrics[lyrics.duplicated(keep=False)]
    # Texte normalisé : seulement les mots en minuscules (ponctuation et casse ignorées),
    # pour repérer les paroles identiques à la ponctuation près
    normalized = lyrics.map(lambda text: " ".join(words(text)))
    same = normalized[normalized.duplicated(keep=False)]
    n_splits = docs.loc[same.index, "split"].groupby(same).nunique()
    cut = n_splits.index[n_splits > 1]                             # textes présents dans le train ET le test

    # Caractères non latins : à quel alphabet appartiennent-ils ? Le nom Unicode d'un
    # caractère commence par son alphabet (« HANGUL SYLLABLE I » -> HANGUL)
    non_latin = lyrics.map(NON_LATIN.findall)
    alphabets = Counter(unicodedata.name(char, "INCONNU").split()[0] for chars in non_latin for char in chars)

    rows = [
        ["Provenance", "Morceaux de la table nettoyée envoyés à LRCLIB", cleaning_log["lignes restantes"].iloc[0],
         "jointure /api/get (artiste, titre, album, durée), puis /api/search (durée ±2 s)"],
        ["Provenance", "Morceaux gardés (anglais + instrumentaux)", cleaning_log["lignes restantes"].iloc[-1],
         "confiance anglais (lingua) >= 0,5"],
        ["Provenance", "... présents aussi dans les autres sources", len(corpus), "Wikipédia et ListenBrainz (common_dataset.py)"],
        ["Taille", "Documents (morceaux chantés)", len(docs), "un document = les paroles d'un morceau"],
        ["Taille", "Instrumentaux (hors corpus)", len(corpus) - len(docs), "gardés dans le dataset, sans texte"],
        ["Taille", "Documents du train / du test",
         f"{(docs['split'] == 'train').sum():,} / {(docs['split'] == 'test').sum():,}".replace(",", " "), "découpage de common_dataset.py"],
        ["Taille", "Mots au total", n_words.sum(), ""],
        ["Taille", "Mots par document (médiane)", int(n_words.median()), ""],
        ["Doublons", "Morceaux aux paroles identiques (au caractère près)", len(exact), f"{exact.nunique()} textes différents"],
        ["Doublons", "Morceaux aux paroles identiques (mots en minuscules)", len(same),
         f"{same.nunique()} textes différents, {len(same) - same.nunique()} copies en trop"],
        ["Doublons", "... textes présents dans le train ET le test", len(cut), f"{same.isin(cut).sum()} morceaux : risque de fuite"],
        ["Qualité", "Restes de balises [ ]", lyrics.str.contains(r"[\[\]]").sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Restes { } < >", lyrics.str.contains(r"[{}<>]").sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Liens (http, www)", lyrics.str.contains(r"http|www\.", case=False).sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Lignes de crédits (« Producer: »...)",
         lyrics.str.contains(r"(?im)^\s*(?:lyrics|producer|written|composer)\b[^:\n]{0,20}:").sum(), ""],
        ["Qualité", "Documents avec des caractères non latins", (non_latin.map(len) > 0).sum(),
         "alphabets : " + ", ".join(name.lower() for name, _ in alphabets.most_common(5)) + " ; retirés à l'étape 2a"],
        ["Qualité", "... dont plus de 5 % des caractères", (non_latin.map(len) / lyrics.map(len) > 0.05).sum(),
         "passages dans une autre langue"],
    ]
    summary = pd.DataFrame(rows, columns=["catégorie", "indicateur", "valeur", "commentaire"])
    save_table(summary, "Description du corpus", config.TEXT_MINING_DIR, "corpus_summary")
    viz.plot_words_per_document(n_words, config.TEXT_MINING_DIR)


# --- Étape 2a : nettoyage du texte ---------------------------------------------
# Formes familières et contractions -> mots complets. Dictionnaire fixe, choisi en
# regardant les formes les plus fréquentes du train (rien n'est appris : pas de fuite)
CONTRACTIONS = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "tryna": "trying to",
    "gimme": "give me", "lemme": "let me", "kinda": "kind of", "outta": "out of",
    "ain't": "is not", "can't": "can not", "won't": "will not", "let's": "let us",
    "y'all": "you all", "ya'll": "you all", "c'mon": "come on", "i'ma": "i am going to", "imma": "i am going to",
    "'cause": "because", "cuz": "because", "'cos": "because", "'til": "until", "'till": "until",
    "'em": "them", "'bout": "about", "'round": "around", "'fore": "before",
}
# Terminaisons contractées -> mot complet (« didn't » -> « did not », « i'm » -> « i am »)
SUFFIXES = [("n't", " not"), ("'m", " am"), ("'re", " are"), ("'ll", " will"), ("'ve", " have"), ("'d", " would")]
# Mots après lesquels « 's » veut dire « is » (« it's » -> « it is »). Ailleurs (« life's »),
# c'est presque toujours un possessif : on retire le « 's »
S_MEANS_IS = {"it", "that", "there", "here", "he", "she", "what", "who", "where", "how", "when", "why", "this"}


def expand_word(match):
    """Développe un mot contracté (appelée par re.sub sur chaque mot du texte)."""
    word = match.group(0)
    if word in CONTRACTIONS:
        return CONTRACTIONS[word]
    for end, full in SUFFIXES:
        if word.endswith(end):
            return word[:-len(end)] + full
    if word.endswith("'s"):
        if word[:-2] in S_MEANS_IS:
            return word[:-2] + " is"
        return word[:-2]
    if word.endswith("in'") and len(word) > 3:   # « g » final perdu : « lovin' » -> « loving »
        return word[:-1] + "g"
    return word


def normalize_text(text):
    """Texte des paroles -> mots en minuscules (a à z) séparés par une espace.
    Règles fixes, document par document : aucune fuite possible."""
    text = text.lower()
    # Blocs entre accolades ou chevrons ({Chorus}, <i>...</i>) et liens : pas chantés
    text = re.sub(r"\{[^}]*\}|<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Contractions : chaque « mot » (lettres et apostrophes) passe par expand_word
    text = re.sub(r"[a-z']+", expand_word, text)
    # Accents retirés (« café » -> « cafe ») : NFKD sépare la lettre de son accent
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    # Tout ce qui n'est pas une lettre de a à z devient une espace : ponctuation, chiffres,
    # apostrophes restantes, alphabets non latins, retours à la ligne
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()


# --- Étape 2c : mots vides (exercice 6) -----------------------------------------
# Liste nltk (198 mots grammaticaux : the, i, you, and, not...), plus 3 mots que notre
# développement des contractions fait apparaître (« I'd » -> would, « let's » -> us) et
# qui sont aussi grammaticaux que « should » ou « we », déjà dans la liste.
# On ne retire PAS les vocalises (oh, yeah, ooh, la, na, baby...) : sur le train, elles
# distinguent les morceaux dansants (ex. danceability 0,604 avec « yeah », 0,521 sans).
# Le cours retire « film » parce qu'il ne distingue rien ; ici, ce n'est pas le cas.
EXTRA_STOPWORDS = {"would", "could", "us"}
# Mots vérifiés dans le tableau (love : un mot « normal », pour comparer)
VOCALISES_CHECKED = ["oh", "yeah", "ooh", "baby", "hey", "la", "na", "love"]


def remove_stopwords(documents):
    """Étape 2c : retire les mots vides et les tokens d'une seule lettre (is_useful de l'exercice 6).
    On ne reprend pas le filtre « plus de 2 lettres » de l'exercice 12 : il retirerait
    oh, la, na et même go."""
    stop_words = set(nltk.corpus.stopwords.words("english")) | EXTRA_STOPWORDS
    return documents.map(lambda tokens: [t for t in tokens if t not in stop_words and len(t) > 1])


def justify_vocalises(train):
    """Pourquoi garder les vocalises ? On compare la danceability des morceaux du train qui
    contiennent le mot et de ceux qui ne le contiennent pas."""
    rows = []
    for word in VOCALISES_CHECKED:
        has_word = train["tokens_useful"].map(lambda tokens: word in tokens)
        rows.append({"mot": word, "% des documents": has_word.mean() * 100,
                     "danceability avec": train.loc[has_word, config.TARGET].mean(),
                     "danceability sans": train.loc[~has_word, config.TARGET].mean()})
    save_table(pd.DataFrame(rows).round(3), "Vocalises gardées : danceability avec / sans le mot (train)",
               config.TEXT_MINING_DIR, "stopwords_vocalises")


# --- Étape 2d : lemmatisation (WordNet) -----------------------------------------
# On ramène chaque mot à sa forme du dictionnaire : dancing / danced / dances -> dance.
# Choisie plutôt que la racinisation de Porter (exercice 6), qui coupe la fin des mots :
#   - les mots restent lisibles (baby, et non babi), utile pour les mots typiques et les nuages de mots ;
#   - pas de confusion entre mots de sens différents (Porter : general, generous -> gener) ;
#   - les verbes irréguliers sont traités (said -> say, gone -> go).
# Elle réduit un peu moins le vocabulaire (-22 % contre -29 %), le filtre par fréquence compense.
LEMMATIZER = nltk.stem.WordNetLemmatizer()
# Mots fréquents du corpus qui montrent la différence (lisibilité, verbes irréguliers, confusions)
STEM_EXAMPLES = ["dancing", "baby", "everything", "happy", "said", "gone", "crying",
                 "general", "generous", "university", "universe"]


def lemmatize(token):
    """Sans analyse grammaticale, on lit le mot d'abord comme un nom (eyes -> eye),
    puis comme un verbe (going -> go)."""
    return LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(token), pos="v")


def lemmatize_documents(documents):
    """Étape 2d : remplace chaque token par son lemme."""
    # Chaque mot différent n'est lemmatisé qu'une fois (dictionnaire mot -> lemme) : beaucoup plus rapide.
    # Pas de fuite : WordNet est un dictionnaire fixe, il n'apprend rien sur nos données.
    lemma_of = {token: lemmatize(token) for token in vocabulary(documents)}
    return documents.map(lambda tokens: [lemma_of[t] for t in tokens])


def justify_lemmatization(train):
    """WordNet ou la racinisation de Porter (exercice 6) ? La taille du vocabulaire du train avec
    chacun, puis ce qu'ils font de quelques mots."""
    stemmer = nltk.stem.PorterStemmer()
    before = vocabulary(train["tokens_useful"])
    lemmas, stems = vocabulary(train["lemmas"]), {stemmer.stem(token) for token in before}
    print(f"Vocabulaire du train : {len(before)} mots, {len(lemmas)} lemmes avec WordNet "
          f"({len(lemmas) / len(before) - 1:+.0%}), {len(stems)} racines avec Porter ({len(stems) / len(before) - 1:+.0%})")

    comparison = pd.DataFrame({
        "mot": STEM_EXAMPLES,
        "Porter": [stemmer.stem(word) for word in STEM_EXAMPLES],
        "WordNet (retenu)": [lemmatize(word) for word in STEM_EXAMPLES],
    })
    save_table(comparison, "Porter ou WordNet : quelques mots du corpus", config.TEXT_MINING_DIR, "lemmatization_comparison")


# --- Étape 2e : filtrage par fréquence documentaire ---------------------------------
# Fréquence documentaire d'un terme = nombre de documents qui le contiennent.
# Valeurs du cours (exercices 10c et 12). Sur le train :
#   - min_df = 5 : retire 74 % des lemmes (vus dans moins de 5 chansons : mots étrangers,
#     fautes, mots très rares), mais seulement 3,3 % des mots du texte ;
#   - max_df = 0,5 : simple filet de sécurité, ne retire que « go » et « know ».
#     Pas plus bas : à 0,3 on perdrait « love » et « oh », qui portent du signal.
MIN_DF = 5
MAX_DF = 0.5
MIN_DF_TESTED = [1, 2, 3, 5, 10, 20]       # valeurs comparées dans les tableaux
MAX_DF_TESTED = [0.3, 0.4, 0.5, 0.7]


def justify_frequency(train):
    """Étape 2e : ce que garde chaque seuil possible, puis la taille du vocabulaire après chaque étape.
    Pas de fuite : les fréquences sont comptées sur le train seulement."""
    n_docs = len(train)
    # Pour chaque terme : le nombre de documents qui le contiennent, et le nombre de fois où il apparaît
    # (sorted : les termes à égalité sortent toujours dans le même ordre)
    frequencies = pd.Series(Counter(term for lemmas in train["lemmas"] for term in sorted(set(lemmas))))
    occurrences = pd.Series(Counter(term for lemmas in train["lemmas"] for term in lemmas))

    rows = []
    for min_df in MIN_DF_TESTED:
        kept = frequencies.index[frequencies >= min_df]
        rows.append({"min_df": min_df, "termes gardés": len(kept),
                     "% des occurrences gardées": occurrences[kept].sum() / occurrences.sum() * 100})
    save_table(pd.DataFrame(rows).round(1), f"Choix de min_df (retenu : {MIN_DF})", config.TEXT_MINING_DIR, "min_df_choice")

    rows = []
    for max_df in MAX_DF_TESTED:
        removed = frequencies[frequencies > max_df * n_docs].sort_values(ascending=False).index
        rows.append({"max_df": max_df, "termes retirés": ", ".join(removed) or "aucun"})
    save_table(pd.DataFrame(rows), f"Choix de max_df (retenu : {MAX_DF})", config.TEXT_MINING_DIR, "max_df_choice")

    viz.plot_document_frequency(frequencies, n_docs, MIN_DF, MAX_DF, config.TEXT_MINING_DIR)

    # Taille du vocabulaire après chaque étape (« Les 4 étapes de réduction »)
    kept = set(frequencies.index[(frequencies >= MIN_DF) & (frequencies <= MAX_DF * n_docs)])
    steps = {
        "brut (séparé aux espaces)": train["lyrics_clean"].str.split(),
        "2a. nettoyage": train["text_clean"].str.split(),
        "2b. tokenisation": train["tokens"],
        "2c. mots vides": train["tokens_useful"],
        "2d. lemmatisation": train["lemmas"],
        f"2e. fréquence ({MIN_DF} docs <= df <= {MAX_DF:.0%})": train["lemmas"].map(lambda lemmas: [t for t in lemmas if t in kept]),
    }
    rows = [{"étape": name, "termes différents": len(vocabulary(documents)), "occurrences": documents.map(len).sum()}
            for name, documents in steps.items()]
    save_table(pd.DataFrame(rows), "Taille du vocabulaire du train après chaque étape", config.TEXT_MINING_DIR, "vocabulary_reduction")


# --- Enregistrement des lemmes -----------------------------------------------------
def save_lemmas(corpus, docs):
    """Enregistre les lemmes (étape 2d) de chaque morceau de la table commune, en une chaîne
    séparée par des espaces. Un instrumental n'a pas de paroles : sa chaîne est vide.
    Le filtre de l'étape 2e n'est pas appliqué : il est compté sur tout le train, alors qu'une
    validation croisée doit pouvoir le refaire dans chaque pli."""
    table = corpus[["track_id"]].copy()
    table["lemmas"] = docs["lemmas"].map(" ".join)   # les deux tables ont les mêmes numéros de ligne
    table["lemmas"] = table["lemmas"].fillna("")

    config.TEXT_MINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.LYRICS_LEMMAS_PATH, index=False)
    print(f"{len(table)} morceaux, dont {(table['lemmas'] == '').sum()} sans texte (instrumentaux)")
    print(f"Lemmes -> {config.LYRICS_LEMMAS_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    # Données de nltk (téléchargées la première fois, ensuite instantané)
    for name in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(name, quiet=True)

    print_section("Étape 1 : description du corpus")
    corpus = load_corpus()
    docs = corpus[corpus["is_instrumental"] == 0].copy()   # un document = un morceau chanté
    describe_corpus(corpus, docs)

    print_section("Étape 2 : du texte brut aux lemmes")
    docs["text_clean"] = docs["lyrics_clean"].map(normalize_text)     # 2a. nettoyage
    docs["tokens"] = docs["text_clean"].map(nltk.word_tokenize)       # 2b. découpage en mots
    docs["tokens_useful"] = remove_stopwords(docs["tokens"])          # 2c. sans les mots vides
    docs["lemmas"] = lemmatize_documents(docs["tokens_useful"])       # 2d. forme de base de chaque mot
    save_lemmas(corpus, docs)

    print_section("D'où viennent les choix (sur le train seulement)")
    train = docs[docs["split"] == "train"]
    justify_vocalises(train)        # étape 2c
    justify_lemmatization(train)    # étape 2d
    justify_frequency(train)        # étape 2e
