"""Partie 6, script 2 sur 5 : vecteurs TF-IDF des paroles (liste de mots -> nombres).

Rôle : transformer les lemmes de chaque chanson en un vecteur, avec un poids par mot
(exercice 7 du cours). Il ne nettoie aucun texte : c'est fait par le script 1,
lyrics_preprocessing.py.

Lancement : uv run python src/p6_text_mining/lyrics_tfidf.py
Besoins :
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet
    (produits par p6_text_mining/lyrics_preprocessing.py) ;
  - la table commune data/4_common_dataset/common_dataset.csv, pour le découpage train / test.

Étapes :
  1. load_lemmas() : lit les lemmes de chaque morceau ;
  2. justify_max_features() : montre pourquoi on garde 1 000 mots ;
  3. learn_tfidf() : apprend les mots et leurs IDF sur le train ;
  4. compute_tfidf() : calcule le poids de chaque mot dans chaque chanson ;
  5. save_vectors() : enregistre le vecteur de tous les morceaux.

Pas de fuite vers le test : les mots et leurs IDF sont appris sur le train seulement, puis
appliqués à tous les morceaux. Dans une validation croisée, l'expérience
baseline_vs_texts.py rappelle learn_tfidf() sur la partie entraînement de chaque pli.

Sorties :
  - data/6_text_mining/lyrics_tfidf.parquet : track_id + une colonne tfidf_<mot> par mot gardé
  - results/6_text_mining/lyrics/
      max_features_choice.csv  ce que couvre chaque nombre de mots possible (+ image)
      tfidf_coverage.png       la même chose en courbe, avec le choix de 1 000 mots
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402
from p6_text_mining.lyrics_preprocessing import MAX_DF, MIN_DF  # noqa: E402

PART_TITLE = "PARTIE 6 : TF-IDF DES PAROLES"

WORD = r"\S+"   # un mot = tout ce qui est entre deux espaces (les lemmes sont déjà prêts)

# Pourquoi 1 000 mots (config.TFIDF_MAX_FEATURES) ?
# 9 877 mots passent les seuils min_df et max_df. On garde les 1 000 plus fréquents du train :
#   - ils couvrent déjà 83 % du texte (tableau max_features_choice) : les 8 900 autres mots,
#     tous plus rares, ne représentent que 17 % des occurrences ;
#   - au-delà, on gagne peu : passer de 1 000 à 2 000 mots double la taille des vecteurs pour
#     couvrir 8 points de plus, alors que passer de 500 à 1 000 en apportait plus de 10 ;
#   - chaque mot gardé apparaît au moins 305 fois dans le train : assez pour que le modèle
#     apprenne quelque chose de fiable. Avec 5 000 mots, on descendrait à 24 fois ;
#   - XGBoost reste rapide : son temps de calcul augmente avec le nombre de colonnes.
# C'est un compromis entre information et taille, pas un optimum exact : 1 500 se défendrait aussi.
# Ce choix ne regarde pas la danceability. p8_experiments/baseline_vs_texts.py part de ces 1 000 mots, et
# mesure si on peut les résumer en moins de colonnes.
MAX_FEATURES_TESTED = [100, 300, 500, 1000, 2000, 5000]  # valeurs comparées dans le tableau


def load_lemmas():
    """Les lemmes de chaque morceau de la table commune, avec son côté du découpage (train / test)."""
    check_file(config.LYRICS_LEMMAS_PATH, "p6_text_mining/lyrics_preprocessing.py")
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "split"])
    lemmas = pd.read_parquet(config.LYRICS_LEMMAS_PATH)
    return common.merge(lemmas, on="track_id", how="left", validate="one_to_one")


def justify_max_features(train_texts):
    """Combien de mots garder ? On regarde quelle part du texte couvre chaque valeur (train)."""
    # Nombre d'occurrences de chaque mot qui passe min_df et max_df, du plus fréquent au plus rare
    counts = CountVectorizer(token_pattern=WORD, min_df=MIN_DF, max_df=MAX_DF).fit_transform(train_texts)
    occurrences = np.sort(np.asarray(counts.sum(axis=0))[0])[::-1]

    sizes = MAX_FEATURES_TESTED + [len(occurrences)]   # dernière ligne : tous les mots
    rows = []
    for k in sizes:
        rows.append({
            "max_features": k,
            "% des occurrences couvertes": occurrences[:k].sum() / occurrences.sum() * 100,
            "occurrences du mot le plus rare gardé": occurrences[k - 1],
        })
    save_table(pd.DataFrame(rows).round(1),
               f"Nombre de mots gardés (retenu : {config.TFIDF_MAX_FEATURES}, dernière ligne : tous)",
               config.TEXT_MINING_DIR, "max_features_choice")
    coverage = occurrences.cumsum() / occurrences.sum()   # avec 1 mot, puis 2, puis 3...
    viz.plot_tfidf_coverage(coverage, sizes, config.TFIDF_MAX_FEATURES, config.TEXT_MINING_DIR)


def learn_tfidf(train_texts):
    """Apprend les mots à garder et leurs IDF, sur les textes du train.

        IDF d'un mot = ln(nombre de textes / nombre de textes qui contiennent ce mot)

    Un mot rare a un grand IDF. Un mot présent dans tous les textes aurait un IDF de 0."""
    vocabulary = CountVectorizer(token_pattern=WORD, min_df=MIN_DF, max_df=MAX_DF, max_features=config.TFIDF_MAX_FEATURES)
    counts = vocabulary.fit_transform(train_texts)              # une ligne par texte, une colonne par mot
    texts_with_word = np.asarray((counts > 0).sum(axis=0))[0]   # dans combien de textes chaque mot apparaît
    idf = np.log(len(train_texts) / texts_with_word)
    return vocabulary, idf


def compute_tfidf(vocabulary, idf, texts):
    """Le poids de chaque mot dans chaque texte, avec la formule de l'exercice 7 :

        TF-IDF = (occurrences du mot dans le texte / nombre de mots du texte) * IDF du mot

    La parenthèse est la fréquence relative : grâce à cette division, une longue chanson ne pèse pas
    plus qu'une courte. Un instrumental n'a aucun mot (0 / 0) : ses cases restent vides."""
    # Préfixe tfidf_ : un mot ne peut pas être confondu avec une autre colonne (ex. « explicit »)
    columns = [f"tfidf_{word}" for word in vocabulary.get_feature_names_out()]
    occurrences = pd.DataFrame(vocabulary.transform(texts).toarray(), columns=columns, index=texts.index)
    n_words = texts.str.split().str.len()   # nombre de mots de chaque texte
    return occurrences.div(n_words, axis=0) * idf


def save_vectors(df, vocabulary, idf):
    """Calcule le vecteur de tous les morceaux et enregistre le tableau : track_id + une colonne par mot."""
    vectors = compute_tfidf(vocabulary, idf, df["lemmas"]).astype("float32")

    # Contrôles
    sung = vectors[df["lemmas"] != ""]
    print(f"\nVecteurs : {vectors.shape[0]} morceaux x {vectors.shape[1]} mots, "
          f"{(sung > 0).to_numpy().mean():.1%} de valeurs non nulles dans les morceaux chantés")
    print(f"Lignes vides : {vectors.isna().all(axis=1).sum()}, pour {(df['lemmas'] == '').sum()} instrumentaux")
    print(f"Morceaux chantés sans aucun des mots gardés : {(sung == 0).all(axis=1).sum()}")

    vectors.insert(0, "track_id", df["track_id"])
    vectors.to_parquet(config.LYRICS_TFIDF_PATH, index=False)
    print(f"Vecteurs -> {config.LYRICS_TFIDF_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Construction des vecteurs")
    df = load_lemmas()

    # Paroles du train, sans les instrumentaux
    train_texts = df.loc[(df["split"] == "train") & (df["lemmas"] != ""), "lemmas"] #Garde les morceaux du train et et ceux ou le lemma n'est pas vide
    print(f"TF-IDF appris sur les {len(train_texts)} morceaux chantés du train")

    justify_max_features(train_texts)
    vocabulary, idf = learn_tfidf(train_texts)
    save_vectors(df, vocabulary, idf)
