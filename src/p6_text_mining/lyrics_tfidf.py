"""Partie 6, script 2 sur 2 : vecteurs TF-IDF des paroles (liste de mots -> nombres).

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
  4. save_vectors() : calcule le vecteur de tous les morceaux et l'enregistre.

Pas de fuite vers le test : les mots et leurs IDF sont appris sur le train seulement, puis
appliqués à tous les morceaux. Dans une validation croisée, il faudra appeler learn_tfidf()
sur la partie entraînement de chaque pli.

Sorties :
  - data/6_text_mining/lyrics_tfidf.parquet : track_id + une colonne tfidf_<mot> par mot gardé
  - results/6_text_mining/lyrics/
      max_features_choice.csv  ce que couvre chaque nombre de mots possible (+ image)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from p6_text_mining.lyrics_preprocessing import MAX_DF, MIN_DF  # noqa: E402

PART_TITLE = "PARTIE 6 : TF-IDF DES PAROLES"

WORD = r"\S+"   # un mot = tout ce qui est entre deux espaces (les lemmes sont déjà prêts)

# Pourquoi 1 000 mots (config.TFIDF_MAX_FEATURES) ?
# 9 159 mots passent les seuils min_df et max_df. On garde les 1 000 plus fréquents du train :
#   - ils couvrent déjà 83 % du texte (tableau max_features_choice) : les 8 000 autres mots,
#     tous plus rares, ne représentent que 17 % des occurrences ;
#   - au-delà, on gagne peu : passer de 1 000 à 2 000 mots double la taille des vecteurs pour
#     couvrir 8 points de plus, alors que passer de 500 à 1 000 en apportait plus de 10 ;
#   - chaque mot gardé apparaît au moins 275 fois dans le train : assez pour que le modèle
#     apprenne quelque chose de fiable. Avec 5 000 mots, on descendrait à 21 fois ;
#   - la prédiction n'y perd presque rien. Mesure faite à part (régression Ridge sur le TF-IDF
#     seul, validation croisée sur le train), RMSE : 0,1450 avec 300 mots, 0,1421 avec 1 000,
#     0,1416 avec 2 000 et 0,1418 avec tous les mots ;
#   - XGBoost reste rapide : son temps de calcul augmente avec le nombre de colonnes.
# C'est un compromis entre information et taille, pas un optimum exact : 1 500 se défendrait aussi.
MAX_FEATURES_TESTED = [100, 300, 500, 1000, 2000, 5000]  # valeurs comparées dans le tableau


def load_lemmas():
    """Les lemmes de chaque morceau de la table commune, avec son côté du découpage (train / test)."""
    if not config.LYRICS_LEMMAS_PATH.exists():
        raise FileNotFoundError(
            f"Lemmes introuvables : {config.LYRICS_LEMMAS_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord : uv run python src/p6_text_mining/lyrics_preprocessing.py"
        )
    common = pd.read_csv(config.COMMON_PATH, usecols=["track_id", "split"])
    lemmas = pd.read_parquet(config.LYRICS_LEMMAS_PATH)
    return common.merge(lemmas, on="track_id", how="left", validate="one_to_one")


def justify_max_features(train_texts):
    """Combien de mots garder ? On regarde quelle part du texte couvre chaque valeur (train)."""
    # Nombre d'occurrences de chaque mot qui passe min_df et max_df, du plus fréquent au plus rare
    counts = CountVectorizer(token_pattern=WORD, min_df=MIN_DF, max_df=MAX_DF).fit_transform(train_texts)
    occurrences = np.sort(np.asarray(counts.sum(axis=0))[0])[::-1]

    rows = []
    for k in MAX_FEATURES_TESTED + [len(occurrences)]:   # dernière ligne : tous les mots
        rows.append({
            "max_features": k,
            "% des occurrences couvertes": occurrences[:k].sum() / occurrences.sum() * 100,
            "occurrences du mot le plus rare gardé": occurrences[k - 1],
        })
    choice = pd.DataFrame(rows).round(1)

    print_table(choice.set_index("max_features"),
                f"Nombre de mots gardés (retenu : {config.TFIDF_MAX_FEATURES}, dernière ligne : tous)", decimals=1)
    choice.to_csv(config.TEXT_MINING_DIR / "max_features_choice.csv", index=False)
    viz.render_table(choice, config.TEXT_MINING_DIR, "max_features_choice.png")


def learn_tfidf(train_texts):
    """Apprend les mots à garder et leurs IDF, sur les textes du train.

    Formule de scikit-learn, pour un mot m, un texte d et N textes :
        TF-IDF = (occurrences de m dans d) * (ln((1 + N) / (1 + textes contenant m)) + 1)
        puis chaque texte est divisé par sa norme L2 (la longueur de son vecteur).
    Formule du cours (exercice 7) :
        TF-IDF = (occurrences de m dans d / nombre de mots de d) * ln(N / textes contenant m)
    L'idée est la même : un mot pèse lourd s'il est fréquent dans le texte et rare ailleurs.
    Trois différences :
      - l'IDF est lissé (les deux « 1 + ») : pas de division par zéro ;
      - on ajoute 1 à l'IDF : un mot présent partout garde un petit poids, au lieu de 0 ;
      - la norme L2 remplace la division par le nombre de mots. Dans les deux cas, une chanson
        longue ne pèse pas plus qu'une courte.
    Conséquence : nos scores restent entre 0 et 1, alors que ceux du cours peuvent dépasser 1
    (voir le README de la partie 6)."""
    vectorizer = TfidfVectorizer(token_pattern=WORD, min_df=MIN_DF, max_df=MAX_DF,
                                 max_features=config.TFIDF_MAX_FEATURES)
    return vectorizer.fit(train_texts)


def save_vectors(df, vectorizer):
    """Calcule le vecteur de tous les morceaux et enregistre le tableau : track_id + une colonne
    par mot. Un instrumental n'a pas de texte : sa ligne ne contient que des zéros."""
    # toarray() : tableau normal, avec tous ses zéros. Sinon, XGBoost prendrait les zéros non
    # stockés pour des valeurs manquantes (voir make_preprocessing dans outils/models.py)
    weights = vectorizer.transform(df["lemmas"]).toarray().astype("float32")
    # Préfixe tfidf_ : un mot ne peut pas être confondu avec une autre colonne (ex. « explicit »)
    columns = [f"tfidf_{word}" for word in vectorizer.get_feature_names_out()]
    vectors = pd.DataFrame(weights, columns=columns)

    # Contrôles
    print(f"\nVecteurs : {vectors.shape[0]} morceaux x {vectors.shape[1]} mots, "
          f"{(weights > 0).mean():.1%} de valeurs non nulles")
    only_zeros = (weights == 0).all(axis=1)
    print(f"Lignes entièrement à zéro : {only_zeros.sum()}, dont {(df['lemmas'] == '').sum()} instrumentaux")

    vectors.insert(0, "track_id", df["track_id"])
    vectors.to_parquet(config.LYRICS_TFIDF_PATH, index=False)
    print(f"Vecteurs -> {config.LYRICS_TFIDF_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Construction des vecteurs")
    config.TEXT_MINING_DIR.mkdir(parents=True, exist_ok=True)
    df = load_lemmas()

    # Paroles du train, sans les instrumentaux
    train_texts = df.loc[(df["split"] == "train") & (df["lemmas"] != ""), "lemmas"] #Garde les morceaux du train et et ceux ou le lemma n'est pas vide
    print(f"TF-IDF appris sur les {len(train_texts)} morceaux chantés du train")

    justify_max_features(train_texts)
    vectorizer = learn_tfidf(train_texts)
    save_vectors(df, vectorizer)
