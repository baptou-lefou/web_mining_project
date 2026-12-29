"""Partie 6, script 3 sur 5 : vecteurs Doc2Vec des paroles (liste de mots -> petit vecteur appris).

Rôle : transformer les lemmes de chaque chanson en un vecteur court (exercice 8a du cours).
Le TF-IDF compte les mots. Doc2Vec est un petit réseau de neurones : il apprend un vecteur par
chanson, en essayant de deviner les mots qu'elle contient. Deux chansons qui utilisent des mots
proches ont donc des vecteurs proches.

Lancement : uv run python src/p6_text_mining/lyrics_doc2vec.py   (environ 2 minutes)
Besoins :
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet
    (produits par p6_text_mining/lyrics_preprocessing.py) ;
  - la table commune data/4_common_dataset/common_dataset.csv, pour le découpage train / test.

Étapes :
  1. learn_doc2vec() : apprend le modèle sur le train ;
  2. compute_vectors() : calcule le vecteur de chaque texte avec le modèle appris ;
  3. save_vectors() : enregistre les vecteurs de tous les morceaux.

Pas de fuite vers le test : le modèle est appris sur le train seulement. Dans une validation
croisée, l'expérience baseline_vs_texts.py rappelle learn_doc2vec() sur la partie
entraînement de chaque pli.

Sortie :
  - data/6_text_mining/lyrics_doc2vec.parquet : track_id + les colonnes doc2vec_0, doc2vec_1...
"""
import sys
import zlib
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import doc2vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from p6_text_mining.lyrics_preprocessing import MIN_DF  # noqa: E402
from p6_text_mining.lyrics_tfidf import load_lemmas  # noqa: E402

PART_TITLE = "PARTIE 6 : DOC2VEC DES PAROLES"

# Pourquoi ces réglages ?
#   - PV-DBOW (dm=0) plutôt que PV-DM (dm=1, la version par défaut de gensim) : PV-DM devine un
#     mot à partir de ses voisins. Or on a retiré les mots vides : les voisins d'un mot ne sont
#     plus les vrais. PV-DBOW n'utilise que le vecteur de la chanson, sans l'ordre des mots.
#     p8_experiments/baseline_vs_texts.py compare les deux : PV-DBOW fait moins d'erreur ;
#   - 100 colonnes (config.DOC2VEC_SIZE) : la valeur par défaut de gensim. C'est un point de départ :
#     p8_experiments/baseline_vs_texts.py mesure si un vecteur plus court fait mieux ;
#   - 20 lectures : le train est petit pour un réseau de neurones, donc le modèle relit les textes
#     plusieurs fois ;
#   - mots vus au moins 5 fois : même seuil que le TF-IDF.
EPOCHS = 20   # nombre de lectures complètes des textes pendant l'apprentissage


def fixed_hash(text):
    """Un nombre calculé à partir du texte, toujours le même d'un lancement à l'autre."""
    return zlib.crc32(text.encode())


# Pour calculer un vecteur, gensim part d'un point tiré avec la fonction hash() de Python, dont le
# résultat change à chaque lancement, même avec une graine. On la remplace par fixed_hash() :
# relancer le script redonne ainsi exactement les mêmes vecteurs.
doc2vec.pseudorandom_weak_vector = partial(doc2vec.pseudorandom_weak_vector, hashfxn=fixed_hash)


def learn_doc2vec(train_texts, vector_size=config.DOC2VEC_SIZE, dm=0):
    """Apprend le modèle Doc2Vec sur les textes du train, avec des vecteurs de `vector_size` colonnes."""
    # Chaque chanson devient un TaggedDocument : sa liste de mots + un numéro (comme dans le cours)
    documents = [TaggedDocument(words=text.split(), tags=[i]) for i, text in enumerate(train_texts)]
    return Doc2Vec(
        documents,
        dm=dm,                              # 0 : version PV-DBOW, la nôtre. 1 : PV-DM
        vector_size=vector_size,            # nombre de colonnes du vecteur
        min_count=MIN_DF,                   # ignore les mots vus moins de 5 fois dans le train
        epochs=EPOCHS,
        seed=config.RANDOM_STATE,
        workers=1,                          # un seul calcul à la fois : même résultat à chaque lancement
    )


def compute_vectors(model, texts):
    """Le vecteur de chaque texte, calculé avec le modèle déjà appris (qui ne change plus).

    Le train passe aussi par infer_vector(), alors que le modèle garde déjà un vecteur pour chacun
    de ses textes : tous les morceaux sont ainsi traités de la même façon, train comme test."""
    return np.array([model.infer_vector(text.split()) for text in texts])


def save_vectors(df, model):
    """Calcule et enregistre les vecteurs : track_id + une colonne par dimension.

    Un instrumental n'a pas de texte, donc pas de vecteur : ses cases restent vides (NaN).
    Des zéros seraient trompeurs : pour Doc2Vec, 0 est une position comme une autre."""
    has_text = df["lemmas"] != ""
    columns = [f"doc2vec_{i}" for i in range(config.DOC2VEC_SIZE)]
    vectors = pd.DataFrame(index=df.index, columns=columns, dtype="float32")   # tableau vide
    vectors.loc[has_text] = compute_vectors(model, df.loc[has_text, "lemmas"])

    # Contrôles
    print(f"Vecteurs : {vectors.shape[0]} morceaux x {vectors.shape[1]} dimensions")
    print(f"Lignes vides : {vectors.isna().all(axis=1).sum()}, dont {(~has_text).sum()} instrumentaux")

    vectors.insert(0, "track_id", df["track_id"])
    vectors.to_parquet(config.LYRICS_DOC2VEC_PATH, index=False)
    print(f"Vecteurs -> {config.LYRICS_DOC2VEC_PATH.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Construction des vecteurs")
    df = load_lemmas()

    # Paroles du train, sans les instrumentaux
    train_texts = df.loc[(df["split"] == "train") & (df["lemmas"] != ""), "lemmas"]
    model = learn_doc2vec(train_texts)
    print(f"Doc2Vec appris sur les {len(train_texts)} morceaux chantés du train : "
          f"{len(model.wv)} mots connus")

    save_vectors(df, model)
