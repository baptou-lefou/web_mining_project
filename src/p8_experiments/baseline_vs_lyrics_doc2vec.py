"""Partie 8 : apport du Doc2Vec des paroles, sans puis avec les 12 variables.

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_doc2vec.py
Besoins :
  - l'expérience des 12 variables déjà lancée (p8_experiments/baseline_vs_lyrics_features.py) :
    les scores des modèles A et B y sont relus, sans les réentraîner ;
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet
    (produits par p6_text_mining/lyrics_preprocessing.py).

Modèles comparés :
  A : la baseline (duration_ms, explicit, track_genre)
  B : la baseline + les 12 variables des paroles
  C : la baseline + le vecteur Doc2Vec des paroles (50 nombres)
  D : la baseline + les 12 variables + le vecteur Doc2Vec
Deux questions :
  C contre A : le résumé des paroles par Doc2Vec aide-t-il à prédire la danceability ?
  D contre B : apporte-t-il encore quelque chose une fois les 12 variables présentes ?

Protocole : celui des autres expériences (comparison.py). XGBoost avec les hyperparamètres de la
baseline (aucune recherche), mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite : on ne relit pas lyrics_doc2vec.parquet, car ce modèle est appris sur tout le train.
Dans la validation croisée, les paroles du pli évalué auraient donc servi à l'entraîner.
Ici, Doc2Vec est réappris à chaque fois, sur les morceaux d'entraînement seulement.

Sorties dans results/8_experiments/baseline_vs_lyrics_doc2vec/ :
  performances.csv     une ligne par modèle : CV, test, gains par rapport à son modèle de référence
  fold_scores.csv      les scores de chaque modèle sur chaque pli
  figures/             la RMSE de chaque modèle, en CV et sur le test
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from p6_text_mining.lyrics_doc2vec import compute_vectors, learn_doc2vec  # noqa: E402
from p6_text_mining.lyrics_tfidf import load_lemmas  # noqa: E402
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, load_data  # noqa: E402
from p8_experiments.comparison import fit_and_score, make_pairs, save_comparison  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + DOC2VEC DES PAROLES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_doc2vec"

DOC2VEC_NAME = "C. Baseline + Doc2Vec"
ALL_DOC2VEC_NAME = "D. Baseline + 12 variables + Doc2Vec"
# Modèle -> modèle de référence : les mêmes variables, sans celles dont on mesure l'apport
REFERENCES = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME,
              DOC2VEC_NAME: BASELINE_NAME, ALL_DOC2VEC_NAME: ALL_NAME}

VECTOR_COLUMNS = [f"doc2vec_{i}" for i in range(config.DOC2VEC_SIZE)]   # une colonne par dimension


def add_doc2vec(df, model):
    """Ajoute à la table une colonne doc2vec_<n> par dimension. Un instrumental a des cases vides."""
    has_text = df["lemmas"] != ""
    vectors = pd.DataFrame(index=df.index, columns=VECTOR_COLUMNS, dtype="float32")   # tableau vide
    vectors.loc[has_text] = compute_vectors(model, df.loc[has_text, "lemmas"])
    return pd.concat([df, vectors], axis=1)


def train_and_score(train, evaluated):
    """Apprend Doc2Vec sur `train`, puis entraîne les modèles C et D et les mesure sur `evaluated`."""
    # Doc2Vec ne voit que les morceaux d'entraînement, sans les instrumentaux (aucun mot)
    model = learn_doc2vec(train.loc[train["lemmas"] != "", "lemmas"])
    train = add_doc2vec(train, model)
    evaluated = add_doc2vec(evaluated, model)
    return {
        DOC2VEC_NAME: fit_and_score(train, evaluated, VECTOR_COLUMNS),
        ALL_DOC2VEC_NAME: fit_and_score(train, evaluated, config.LYRICS_FEATURES + VECTOR_COLUMNS),
    }


def compare_with_doc2vec():
    """Évalue C et D sur les 5 plis et sur le test, puis les compare à A et B."""
    print_section("Données")
    df = load_data().merge(load_lemmas()[["track_id", "lemmas"]], on="track_id", how="left", validate="one_to_one")

    print_section("Évaluation des modèles C et D")
    print("Doc2Vec est réappris 6 fois en parallèle : un modèle par pli, puis un pour le test", flush=True)
    scores = Parallel(n_jobs=6)(delayed(train_and_score)(*pair) for pair in make_pairs(df))
    save_comparison(scores, REFERENCES, OUT_DIR)


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_doc2vec()
