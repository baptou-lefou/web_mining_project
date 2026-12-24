"""Partie 6, script 1 sur 4 : prétraitement des paroles (texte brut -> liste de mots propres).

Rôle : préparer le texte, et rien d'autre. Chaque chanson entre comme un texte brut et ressort
comme une suite de lemmes (« I'm dancing, oh! » -> « dance oh »).
Il ne calcule aucun vecteur : c'est le rôle des scripts 2 (lyrics_tfidf.py) et 3
(lyrics_doc2vec.py), qui partent de ces lemmes. Le script 4 (lyrics_bert.py) lit le texte brut.

Lancement : uv run python src/p6_text_mining/lyrics_preprocessing.py
Besoins :
  - les paroles nettoyées data/4_common_dataset/lyrics_clean.parquet
    (produites par p4_common_dataset/lyrics_clean.py) ;
  - la table commune data/4_common_dataset/common_dataset.csv (p4_common_dataset/common_dataset.py),
    pour les titres, les artistes et le découpage train / test.

Étapes :
  1. describe_corpus() : taille, provenance, critères de sélection et qualité du corpus ;
  2a. clean_documents() : nettoyage du texte (minuscules, contractions, ponctuation,
      chiffres, alphabets non latins) ;
  2b. tokenize_documents() : découpage en tokens (nltk.word_tokenize, unigrammes) ;
  2c. remove_stopwords() : retrait des mots vides (liste nltk + would, could, us)
      et des tokens d'une seule lettre. Les vocalises (oh, yeah, baby...) sont gardées ;
  2d. lemmatize_documents() : chaque mot ramené à sa forme de base (lemmatisation WordNet) ;
  2e. filter_by_frequency() : choisit les seuils pour retirer les termes trop rares (min_df) ou
      trop répandus (max_df), comptés sur le train. lyrics_tfidf.py réutilise ces seuils ;
  save_lemmas() : enregistre les lemmes de l'étape 2d, le résultat de ce script.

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
from outils.display import print_part, print_section, print_table  # noqa: E402
from p5_features.lyrics_features import words  # noqa: E402

PART_TITLE = "PARTIE 6 : PRÉTRAITEMENT DES PAROLES"

# Caractères « non latins » : tout ce qui n'est ni un alphabet latin (accents compris,
# \x00-\u024F), ni de la ponctuation typographique (\u2000-\u206F), ni un espace
NON_LATIN = re.compile(r"[^\x00-\u024F\u2000-\u206F\s]")


# --- Données -------------------------------------------------------------------
def load_corpus():
    """Les paroles des morceaux de la table commune, avec le titre, l'artiste principal
    et le côté du découpage (train / test) de chaque morceau."""
    if not config.COMMON_PATH.exists():
        raise FileNotFoundError(
            f"Table commune introuvable : {config.COMMON_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord : uv run python src/p4_common_dataset/common_dataset.py"
        )
    lyrics = pd.read_parquet(config.LYRICS_CLEAN_PATH,
                             columns=["track_id", "is_instrumental", "lyrics_clean"])
    # La danceability ne sert qu'à justifier des choix et à explorer, toujours sur le train seulement
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "track_name", "main_artist", config.TARGET, "split"])
    return lyrics.merge(common, on="track_id")   # ne garde que les morceaux de la table commune


# --- Étape 1 : description du corpus ------------------------------------------
def describe_corpus(df):
    """Taille, provenance, critères de sélection et qualité du corpus.
    Rien n'est appris ici : on décrit seulement les textes (pas de fuite)."""
    print_section("Étape 1 : description du corpus")

    # Provenance : le journal de clean_lyrics() (p4_common_dataset/lyrics_clean.py)
    cleaning_log = pd.read_csv(config.COMMON_DIR / "lyrics_cleaning_log.csv")
    print_table(cleaning_log.set_index("étape"), "Provenance et sélection (journal de clean_lyrics)")

    docs = df[df["is_instrumental"] == 0].copy()   # un document = un morceau chanté
    docs["n_words"] = docs["lyrics_clean"].map(lambda text: len(words(text)))
    # Texte normalisé : seulement les mots en minuscules (ponctuation et casse ignorées),
    # pour repérer les paroles identiques à la ponctuation près
    docs["normalized"] = docs["lyrics_clean"].map(lambda text: " ".join(words(text)))

    # Doublons : même texte pour plusieurs track_id (remix, live, rééditions, reprises...)
    exact = docs[docs.duplicated("lyrics_clean", keep=False)]
    same = docs[docs.duplicated("normalized", keep=False)]
    groups = same.groupby("normalized")
    n_groups = groups.ngroups
    cut = groups["split"].nunique() > 1                            # textes présents dans le train ET le test
    n_cut_tracks = same["normalized"].isin(cut[cut].index).sum()

    # Caractères non latins : à quel alphabet appartiennent-ils ? Le nom Unicode d'un
    # caractère commence par son alphabet (« HANGUL SYLLABLE I » -> HANGUL)
    alphabets = Counter()
    for text in docs["lyrics_clean"]:
        for char in NON_LATIN.findall(text):
            alphabets[unicodedata.name(char, "INCONNU").split()[0]] += 1
    # Part des caractères non latins dans chaque document
    non_latin_share = docs["lyrics_clean"].map(lambda text: len(NON_LATIN.findall(text)) / max(len(text), 1))

    lyrics = docs["lyrics_clean"]
    rows = [
        ["Provenance", "Morceaux de la table nettoyée envoyés à LRCLIB", cleaning_log["lignes restantes"].iloc[0],
         "jointure /api/get (artiste, titre, album, durée), puis /api/search (durée ±2 s)"],
        ["Provenance", "Morceaux gardés (anglais + instrumentaux)", cleaning_log["lignes restantes"].iloc[-1],
         "confiance anglais (lingua) >= 0,5"],
        ["Provenance", "... présents aussi dans les autres sources", len(df), "Wikipédia et ListenBrainz (common_dataset.py)"],
        ["Taille", "Documents (morceaux chantés)", len(docs), "un document = les paroles d'un morceau"],
        ["Taille", "Instrumentaux (hors corpus)", (df["is_instrumental"] == 1).sum(), "gardés dans le dataset, sans texte"],
        ["Taille", "Documents du train / du test",
         f"{(docs['split'] == 'train').sum():,} / {(docs['split'] == 'test').sum():,}".replace(",", " "), "découpage de common_dataset.py"],
        ["Taille", "Mots au total", docs["n_words"].sum(), ""],
        ["Taille", "Mots par document (médiane)", int(docs["n_words"].median()), ""],
        ["Doublons", "Morceaux aux paroles identiques (au caractère près)", len(exact), f"{exact['lyrics_clean'].nunique()} textes différents"],
        ["Doublons", "Morceaux aux paroles identiques (mots en minuscules)", len(same), f"{n_groups} textes différents, {len(same) - n_groups} copies en trop"],
        ["Doublons", "... textes présents dans le train ET le test", cut.sum(), f"{n_cut_tracks} morceaux : risque de fuite"],
        ["Qualité", "Restes de balises [ ]", lyrics.str.contains(r"[\[\]]").sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Restes { } < >", lyrics.str.contains(r"[{}<>]").sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Liens (http, www)", lyrics.str.contains(r"http|www\.", case=False).sum(), "retirés au nettoyage (étape 2a)"],
        ["Qualité", "Lignes de crédits (« Producer: »...)",
         lyrics.str.contains(r"(?im)^\s*(?:lyrics|producer|written|composer)\b[^:\n]{0,20}:").sum(), ""],
        ["Qualité", "Documents avec des caractères non latins", lyrics.str.contains(NON_LATIN).sum(),
         "alphabets : " + ", ".join(name.lower() for name, _ in alphabets.most_common(5)) + " ; retirés à l'étape 2a"],
        ["Qualité", "... dont plus de 5 % des caractères", (non_latin_share > 0.05).sum(), "passages dans une autre langue"],
    ]
    summary = pd.DataFrame(rows, columns=["catégorie", "indicateur", "valeur", "commentaire"])

    config.TEXT_MINING_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.TEXT_MINING_DIR / "corpus_summary.csv", index=False)
    print_table(summary.set_index("catégorie"), "Description du corpus")
    viz.render_table(summary, config.TEXT_MINING_DIR, "corpus_summary.png")

    print_table(docs["n_words"].describe(), "Nombre de mots par document")
    viz.plot_words_per_document(docs["n_words"], config.TEXT_MINING_DIR)

    # Alphabets non latins les plus fréquents, avec leur nombre de caractères
    print_table(pd.Series(dict(alphabets.most_common(10)), name="caractères"), "Alphabets non latins les plus fréquents")

    # 3 exemples : documents à 10 %, 50 % et 90 % du nombre de mots
    ordered = docs.sort_values("n_words").reset_index(drop=True)
    print("\nExemples de documents (300 premiers caractères, « / » = retour à la ligne) :")
    for q in [0.1, 0.5, 0.9]:
        row = ordered.iloc[int(q * (len(ordered) - 1))]
        print(f"\n- {row['track_name']} ({row['main_artist']}), {row['n_words']} mots, {row['split']} :")
        print("  " + row["lyrics_clean"][:300].replace("\n", " / "))

    return docs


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


def clean_documents(docs):
    """Étape 2a : applique normalize_text() à chaque document et montre l'effet."""
    print_section("Étape 2a : nettoyage du texte")
    docs = docs.copy()
    docs["text_clean"] = docs["lyrics_clean"].map(normalize_text)

    # Taille du vocabulaire du train avant / après (mots = suites séparées par des espaces)
    train = docs[docs["split"] == "train"]
    vocab_raw = {word for text in train["lyrics_clean"] for word in text.split()}
    vocab_clean = {word for text in train["text_clean"] for word in text.split()}
    print(f"Vocabulaire du train : {len(vocab_raw):,} mots bruts -> {len(vocab_clean):,} après nettoyage".replace(",", " "))
    print(f"Documents vides après nettoyage : {(docs['text_clean'] == '').sum()}")

    # Avant / après sur quelques lignes typiques (contractions, « g » perdu, ponctuation,
    # accolades, alphabet non latin)
    patterns = [r"bein'", r"gonna|wanna", r"'cause", r"\{", r"[\uac00-\ud7a3]"]
    print("\nAvant / après (une ligne par exemple) :")
    for pattern in patterns:
        for text in train["lyrics_clean"]:
            line = next((line for line in text.split("\n") if re.search(pattern, line)), None)
            if line:
                print(f"  avant : {line}")
                print(f"  après : {normalize_text(line)}\n")
                break
    return docs


# --- Étape 2b : tokenisation (exercice 6) ----------------------------------------
def tokenize(text):
    """Liste des tokens (unigrammes) d'un texte nettoyé, avec nltk.word_tokenize.
    Le texte ne contient plus que des lettres a à z et des espaces (étape 2a) :
    le découpage ne crée donc pas de fragments comme « gon » + « na » pour « gonna »."""
    return nltk.word_tokenize(text)


def tokenize_documents(docs):
    """Étape 2b : découpe chaque document nettoyé en tokens."""
    print_section("Étape 2b : tokenisation")
    docs = docs.copy()
    docs["tokens"] = docs["text_clean"].map(tokenize)

    # Contrôle : sur un texte déjà nettoyé, word_tokenize doit couper aux espaces
    same = (docs["tokens"] == docs["text_clean"].str.split()).mean()
    print(f"Documents découpés exactement aux espaces : {same:.1%}")

    train = docs[docs["split"] == "train"]
    vocabulary = {token for tokens in train["tokens"] for token in tokens}
    n_tokens = docs["tokens"].map(len)
    print(f"Vocabulaire du train : {len(vocabulary):,} tokens différents".replace(",", " "))
    print(f"Tokens par document : médiane {n_tokens.median():.0f}, minimum {n_tokens.min()}, maximum {n_tokens.max()}")
    example = train.iloc[0]
    print(f"Exemple ({example['track_name']}) : {example['tokens'][:15]}")
    return docs


# --- Étape 2c : mots vides (exercice 6) -----------------------------------------
# Liste nltk (198 mots grammaticaux : the, i, you, and, not...), plus 3 mots que notre
# développement des contractions fait apparaître (« I'd » -> would, « let's » -> us) et
# qui sont aussi grammaticaux que « should » ou « we », déjà dans la liste.
# On ne retire PAS les vocalises (oh, yeah, ooh, la, na, baby...) : sur le train, elles
# distinguent les morceaux dansants (ex. danceability 0,611 avec « yeah », 0,537 sans).
# Le cours retire « film » parce qu'il ne distingue rien ; ici, ce n'est pas le cas.
EXTRA_STOPWORDS = {"would", "could", "us"}
# Mots vérifiés dans le contrôle (love : un mot « normal », pour comparer)
VOCALISES_CHECKED = ["oh", "yeah", "ooh", "baby", "hey", "la", "na", "love"]


def is_useful(token, stop_words):
    """Comme is_useful de l'exercice 6 : pas un mot vide, et plus d'une lettre.
    (isalpha() est inutile : depuis l'étape 2a, il ne reste que des lettres.)
    On ne reprend pas le filtre « plus de 2 lettres » de l'exercice 12 : il retirerait
    oh, la, na et même go."""
    return token not in stop_words and len(token) > 1


def remove_stopwords(docs):
    """Étape 2c : retire les mots vides et les tokens d'une seule lettre."""
    print_section("Étape 2c : mots vides")
    stop_words = set(nltk.corpus.stopwords.words("english")) | EXTRA_STOPWORDS
    docs = docs.copy()
    docs["tokens_useful"] = docs["tokens"].map(lambda tokens: [t for t in tokens if is_useful(t, stop_words)])

    # Contrôles, sur le train
    train = docs[docs["split"] == "train"]
    n_before = train["tokens"].map(len).sum()
    n_after = train["tokens_useful"].map(len).sum()
    single = Counter(t for tokens in train["tokens"] for t in tokens if len(t) == 1 and t not in stop_words)
    vocabulary = {token for tokens in train["tokens_useful"] for token in tokens}
    n_tokens = docs["tokens_useful"].map(len)
    print(f"Liste de mots vides : {len(stop_words)} mots (nltk + {sorted(EXTRA_STOPWORDS)})")
    print(f"Occurrences retirées dans le train : {1 - n_after / n_before:.1%}")
    print(f"Tokens d'une lettre retirés (hors liste nltk) : {sum(single.values()):,} occurrences, "
          f"surtout {[t for t, _ in single.most_common(6)]}".replace(",", " ", 1))
    print(f"Vocabulaire du train : {len(vocabulary):,} mots différents".replace(",", " "))
    print(f"Tokens par document : médiane {n_tokens.median():.0f}, minimum {n_tokens.min()}, maximum {n_tokens.max()}")
    print(f"Documents devenus vides : {(n_tokens == 0).sum()}")
    example = train.iloc[0]
    print(f"Exemple ({example['track_name']}) : {example['tokens_useful'][:15]}")

    # Justification : pourquoi garder les vocalises ? On compare la danceability des
    # morceaux du train qui contiennent le mot et de ceux qui ne le contiennent pas.
    rows = []
    for word in VOCALISES_CHECKED:
        has_word = train["tokens_useful"].map(lambda tokens: word in tokens)
        rows.append({"mot": word, "% des documents": has_word.mean() * 100,
                     "danceability avec": train.loc[has_word, config.TARGET].mean(),
                     "danceability sans": train.loc[~has_word, config.TARGET].mean()})
    check = pd.DataFrame(rows)
    print_table(check.set_index("mot"), "Vocalises gardées : danceability avec / sans le mot (train)", decimals=3)
    check.round(3).to_csv(config.TEXT_MINING_DIR / "stopwords_vocalises.csv", index=False)
    viz.render_table(check.round(3), config.TEXT_MINING_DIR, "stopwords_vocalises.png")
    return docs


# --- Étape 2d : lemmatisation (WordNet) -----------------------------------------
# On ramène chaque mot à sa forme du dictionnaire : dancing / danced / dances -> dance.
# Choisie plutôt que la racinisation de Porter (exercice 6), qui coupe la fin des mots :
#   - les mots restent lisibles (baby, et non babi), utile pour les mots typiques et les nuages de mots ;
#   - pas de confusion entre mots de sens différents (Porter : general, generous -> gener) ;
#   - les verbes irréguliers sont traités (said -> say, gone -> go).
# Elle réduit un peu moins le vocabulaire (-22 % contre -29 %), le filtre par fréquence compense.
# Mots fréquents du corpus qui montrent la différence (lisibilité, verbes irréguliers, confusions)
STEM_EXAMPLES = ["dancing", "baby", "everything", "happy", "said", "gone", "crying",
                 "general", "generous", "university", "universe"]


def lemmatize(token, lemmatizer):
    """Sans analyse grammaticale, on lit le mot d'abord comme un nom (eyes -> eye),
    puis comme un verbe (going -> go)."""
    return lemmatizer.lemmatize(lemmatizer.lemmatize(token), pos="v")


def lemmatize_documents(docs):
    """Étape 2d : remplace chaque token par son lemme."""
    print_section("Étape 2d : lemmatisation (WordNet)")
    lemmatizer = nltk.stem.WordNetLemmatizer()

    # Chaque mot différent n'est lemmatisé qu'une fois (dictionnaire mot -> lemme) : beaucoup plus rapide.
    # Pas de fuite : WordNet est un dictionnaire fixe, il n'apprend rien sur nos données.
    vocabulary = {token for tokens in docs["tokens_useful"] for token in tokens}
    lemma_of = {token: lemmatize(token, lemmatizer) for token in vocabulary}
    docs = docs.copy()
    docs["lemmas"] = docs["tokens_useful"].map(lambda tokens: [lemma_of[t] for t in tokens])

    # Contrôles, sur le train
    train = docs[docs["split"] == "train"]
    before = {token for tokens in train["tokens_useful"] for token in tokens}
    after = {lemma for lemmas in train["lemmas"] for lemma in lemmas}
    print(f"Vocabulaire du train : {len(before):,} mots -> {len(after):,} lemmes "
          f"({len(after) / len(before) - 1:+.0%})".replace(",", " "))
    examples = ["dancing", "danced", "dances", "eyes", "said", "gone", "going", "crying", "nights", "baby", "better"]
    print("Exemples :", ", ".join(f"{word} -> {lemma_of[word]}" for word in examples if word in lemma_of))
    example = train.iloc[0]
    print(f"Exemple ({example['track_name']}) : {example['lemmas'][:15]}")

    # Justification : comparaison avec la racinisation de Porter (exercice 6)
    stemmer = nltk.stem.PorterStemmer()
    stemmed = {stemmer.stem(token) for token in before}
    n_words, n_stems = f"{len(before):,}".replace(",", " "), f"{len(stemmed):,}".replace(",", " ")
    print(f"Pour comparer, avec Porter : {n_words} mots -> {n_stems} racines ({len(stemmed) / len(before) - 1:+.0%})")
    comparison = pd.DataFrame({
        "mot": STEM_EXAMPLES,
        "Porter": [stemmer.stem(word) for word in STEM_EXAMPLES],
        "WordNet (retenu)": [lemmatize(word, lemmatizer) for word in STEM_EXAMPLES],
    })
    print_table(comparison.set_index("mot"), "Porter ou WordNet : quelques mots du corpus")
    comparison.to_csv(config.TEXT_MINING_DIR / "lemmatization_comparison.csv", index=False)
    viz.render_table(comparison, config.TEXT_MINING_DIR, "lemmatization_comparison.png")
    return docs


# --- Étape 2e : filtrage par fréquence documentaire ---------------------------------
# Fréquence documentaire d'un terme = nombre de documents qui le contiennent.
# Valeurs du cours (exercices 10c et 12). Sur le train :
#   - min_df = 5 : retire 74 % des lemmes (vus dans moins de 5 chansons : mots étrangers,
#     fautes, mots très rares), mais seulement 3,3 % des mots du texte ;
#   - max_df = 0,5 : simple filet de sécurité, ne retire que « go » et « know ».
#     Pas plus bas : à 0,3 on perdrait « love » et « oh », qui portent du signal.
MIN_DF = 5
MAX_DF = 0.5
MIN_DF_TESTED = [1, 2, 3, 5, 10, 20]       # valeurs comparées dans le contrôle
MAX_DF_TESTED = [0.3, 0.4, 0.5, 0.7]


def filter_by_frequency(docs):
    """Étape 2e : garde les termes présents dans au moins MIN_DF documents du train
    et dans au plus MAX_DF des documents du train."""
    print_section("Étape 2e : filtrage par fréquence documentaire")
    train = docs[docs["split"] == "train"]
    n_docs = len(train)
    # Pas de fuite : les fréquences sont comptées sur le train seulement.
    # Un terme qui n'existe que dans le test est simplement ignoré.
    doc_freq = Counter(term for lemmas in train["lemmas"] for term in set(lemmas))
    kept = {term for term, n in doc_freq.items() if MIN_DF <= n <= MAX_DF * n_docs}
    docs = docs.copy()
    docs["terms"] = docs["lemmas"].map(lambda lemmas: [t for t in lemmas if t in kept])

    print(f"Documents du train : {n_docs:,}".replace(",", " "))
    print(f"Termes trop répandus retirés (> {MAX_DF:.0%} des documents) : "
          f"{sorted(t for t, n in doc_freq.items() if n > MAX_DF * n_docs)}")
    n_terms = docs["terms"].map(len)
    print(f"Termes par document : médiane {n_terms.median():.0f}, minimum {n_terms.min()}, maximum {n_terms.max()}")
    print(f"Documents devenus vides : {(n_terms == 0).sum()}")

    # Justification des seuils : ce que garde chaque valeur possible (train)
    frequencies = pd.Series(doc_freq)
    occurrences = Counter(term for lemmas in train["lemmas"] for term in lemmas)
    total = sum(occurrences.values())
    min_df_choice = pd.DataFrame({"min_df": MIN_DF_TESTED})
    min_df_choice["termes gardés"] = [(frequencies >= k).sum() for k in MIN_DF_TESTED]
    min_df_choice["% des occurrences gardées"] = [
        sum(occurrences[t] for t in frequencies.index[frequencies >= k]) / total * 100 for k in MIN_DF_TESTED]
    print_table(min_df_choice.set_index("min_df"), f"Choix de min_df (retenu : {MIN_DF})", decimals=1)
    max_df_choice = pd.DataFrame({"max_df": MAX_DF_TESTED})
    max_df_choice["termes retirés"] = [
        ", ".join(frequencies[frequencies > f * n_docs].sort_values(ascending=False).index) or "aucun"
        for f in MAX_DF_TESTED]
    print_table(max_df_choice.set_index("max_df"), f"Choix de max_df (retenu : {MAX_DF})")
    min_df_choice.round(1).to_csv(config.TEXT_MINING_DIR / "min_df_choice.csv", index=False)
    max_df_choice.to_csv(config.TEXT_MINING_DIR / "max_df_choice.csv", index=False)
    viz.render_table(min_df_choice.round(1), config.TEXT_MINING_DIR, "min_df_choice.png")
    viz.render_table(max_df_choice, config.TEXT_MINING_DIR, "max_df_choice.png")

    viz.plot_document_frequency(pd.Series(doc_freq), n_docs, MIN_DF, MAX_DF, config.TEXT_MINING_DIR)

    # Contrôle 1 : taille du vocabulaire du train après chaque étape (« Les 4 étapes de réduction »)
    train_all = docs[docs["split"] == "train"]
    steps = [
        ("brut (séparé aux espaces)", train_all["lyrics_clean"].str.split()),
        ("2a. nettoyage", train_all["text_clean"].str.split()),
        ("2b. tokenisation", train_all["tokens"]),
        ("2c. mots vides", train_all["tokens_useful"]),
        ("2d. lemmatisation", train_all["lemmas"]),
        (f"2e. fréquence ({MIN_DF} docs <= df <= {MAX_DF:.0%})", train_all["terms"]),
    ]
    reduction = pd.DataFrame({
        "étape": [name for name, _ in steps],
        "termes différents": [len({t for tokens in column for t in tokens}) for _, column in steps],
        "occurrences": [int(column.map(len).sum()) for _, column in steps],
    })
    print_table(reduction.set_index("étape"), "Taille du vocabulaire du train après chaque étape")
    reduction.to_csv(config.TEXT_MINING_DIR / "vocabulary_reduction.csv", index=False)
    viz.render_table(reduction, config.TEXT_MINING_DIR, "vocabulary_reduction.png")

    # Contrôle 2 : les 30 termes les plus fréquents (en nombre d'occurrences dans le train)
    train = docs[docs["split"] == "train"]  # relu : il contient maintenant la colonne « terms »
    counts = Counter(t for terms in train["terms"] for t in terms)
    top = pd.DataFrame(counts.most_common(30), columns=["terme", "occurrences"])
    top["% des documents"] = top["terme"].map(lambda t: doc_freq[t] / n_docs * 100).round(1)
    top.index = top.index + 1  # rang, de 1 à 30
    print_table(top, "Les 30 termes les plus fréquents (train)")

    # Contrôle 3 : 2 morceaux avant / après tout le prétraitement
    for _, row in train.sample(2, random_state=config.RANDOM_STATE).iterrows():
        print(f"\n{row['track_name']} ({row['main_artist']})")
        print("  avant :", " ".join(row["lyrics_clean"].split())[:200])
        print("  après :", " ".join(row["terms"])[:200])
    return docs


# --- Enregistrement des lemmes -----------------------------------------------------
def save_lemmas(corpus, docs):
    """Enregistre les lemmes (étape 2d) de chaque morceau de la table commune, en une chaîne
    séparée par des espaces. Un instrumental n'a pas de paroles : sa chaîne est vide.
    On n'enregistre pas « terms » (étape 2e) : son filtre de fréquence est compté sur tout le
    train, alors qu'une validation croisée doit pouvoir le refaire dans chaque pli."""
    print_section("Enregistrement des lemmes")
    lemmas = pd.DataFrame({"track_id": docs["track_id"], "lemmas": docs["lemmas"].map(" ".join)})
    table = corpus[["track_id"]].merge(lemmas, on="track_id", how="left", validate="one_to_one")
    table["lemmas"] = table["lemmas"].fillna("")

    config.TEXT_MINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.LYRICS_LEMMAS_PATH, index=False)
    print(f"{len(table)} morceaux, dont {(table['lemmas'] == '').sum()} sans texte (instrumentaux)")
    print(f"Lemmes -> {config.LYRICS_LEMMAS_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    # Données de nltk (téléchargées la première fois, ensuite instantané)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    corpus = load_corpus()
    docs = describe_corpus(corpus)
    docs = clean_documents(docs)
    docs = tokenize_documents(docs)
    docs = remove_stopwords(docs)
    docs = lemmatize_documents(docs)
    docs = filter_by_frequency(docs)
    save_lemmas(corpus, docs)
