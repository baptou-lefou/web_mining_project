"""Partie 8 : les paroles et la biographie ensemble, avec Doc2Vec pour les paroles.

Lancement : uv run python src/p8_experiments/baseline_vs_doc2vec_biographies.py
Besoins :
  - les expériences baseline_vs_lyrics_pca.py et baseline_vs_biographies.py déjà lancées : les
    modèles avec un seul des deux textes y sont relus, sans les réentraîner ;
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet
    (produits par p6_text_mining/lyrics_preprocessing.py) ;
  - les vecteurs des biographies data/6_text_mining/biographies_bert.parquet
    (produits par p6_text_mining/biographies_bert.py).

XGBoost reçoit deux textes à la fois, chacun réduit par une PCA :
  - les paroles de la chanson : leur vecteur Doc2Vec, réduit à 80 % de la variance ;
  - la biographie de l'artiste : son vecteur BERT, réduit à 90 % de la variance.
Pourquoi ces deux seuils ? Pour chaque texte, c'est la forme qui a la plus petite erreur en validation
croisée. Le choix ne regarde donc pas le test.

Modèles comparés :
  A et B : la baseline, sans puis avec les 12 variables des paroles (relus)
  C : la baseline + Doc2Vec seul (relu), + la biographie seule (relu), puis + les deux
  D : la même chose, avec les 12 variables en plus
Question : la biographie apporte-t-elle quelque chose quand Doc2Vec est déjà là ?

Protocole : celui des autres expériences (comparison.py). XGBoost avec les hyperparamètres de la
baseline (aucune recherche), mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite : Doc2Vec et les deux PCA sont réappris à chaque fois, sur les morceaux d'entraînement
seulement.

Sorties dans results/8_experiments/baseline_vs_doc2vec_biographies/ :
  performances.csv     une ligne par modèle : CV, test, gains par rapport à son modèle de référence
  fold_scores.csv      les scores de chaque modèle sur chaque pli
  figures/             la RMSE de chaque modèle, en CV et sur le test
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import sys
from pathlib import Path

from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from p6_text_mining.lyrics_doc2vec import learn_doc2vec  # noqa: E402
from p6_text_mining.lyrics_tfidf import load_lemmas  # noqa: E402
from p8_experiments.baseline_vs_biographies import BEST_SHARE as BIOGRAPHY_SHARE, VECTOR_COLUMNS as BIOGRAPHY_COLUMNS, load_biographies  # noqa: E402
from p8_experiments.baseline_vs_lyrics_doc2vec import VECTOR_COLUMNS as DOC2VEC_COLUMNS, add_doc2vec  # noqa: E402
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, load_data  # noqa: E402
from p8_experiments.comparison import make_pairs, model_names, reduce_with_pca, save_comparison, score_text  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + DOC2VEC DES PAROLES + BIOGRAPHIES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_doc2vec_biographies"
SAVED_IN = ["baseline_vs_lyrics_pca", "baseline_vs_biographies"]

DOC2VEC_SHARE = 0.80   # le meilleur des deux seuils essayés sur Doc2Vec (baseline_vs_lyrics_pca)

# Chaque texte seul, puis les deux ensemble
LYRICS = f"Doc2Vec (PCA {DOC2VEC_SHARE:.0%})"
BIOGRAPHY = f"BERT biographie (PCA {BIOGRAPHY_SHARE:.0%})"
BOTH = f"{LYRICS} + {BIOGRAPHY}"

# Modèle -> modèle de référence. Les deux textes ensemble sont comparés à Doc2Vec seul : l'écart
# vient donc de la biographie.
LYRICS_C, LYRICS_D = model_names(LYRICS)
BIOGRAPHY_C, BIOGRAPHY_D = model_names(BIOGRAPHY)
BOTH_C, BOTH_D = model_names(BOTH)
REFERENCES = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME,
              LYRICS_C: BASELINE_NAME, BIOGRAPHY_C: BASELINE_NAME, BOTH_C: LYRICS_C,
              LYRICS_D: ALL_NAME, BIOGRAPHY_D: ALL_NAME, BOTH_D: LYRICS_D}


def train_and_score(train, evaluated):
    """Apprend Doc2Vec et les deux PCA sur `train`, puis mesure sur `evaluated` les deux modèles qui ont
    les deux textes : C (sans les 12 variables) et D (avec)."""
    # Doc2Vec ne voit que les morceaux d'entraînement, sans les instrumentaux (aucun mot)
    model = learn_doc2vec(train.loc[train["lemmas"] != "", "lemmas"])
    train, evaluated = add_doc2vec(train, model), add_doc2vec(evaluated, model)

    train, evaluated, lyrics = reduce_with_pca(train, evaluated, DOC2VEC_COLUMNS, DOC2VEC_SHARE)
    train, evaluated, biography = reduce_with_pca(train, evaluated, BIOGRAPHY_COLUMNS, BIOGRAPHY_SHARE)
    return score_text(BOTH, train, evaluated, lyrics + biography)


def compare_with_doc2vec_biographies():
    """Évalue les deux modèles sur les 5 plis et sur le test, puis les compare à ceux avec un seul texte."""
    print_section("Données")
    df = load_data().merge(load_lemmas()[["track_id", "lemmas"]], on="track_id", how="left", validate="one_to_one")
    # Toutes les chansons d'un artiste reçoivent la même biographie
    df = df.merge(load_biographies(), on="main_artist", how="left", validate="many_to_one")

    print_section("Évaluation des modèles avec les deux textes")
    print("Doc2Vec est réappris 6 fois en parallèle : un modèle par pli, puis un pour le test", flush=True)
    scores = Parallel(n_jobs=6)(delayed(train_and_score)(*pair) for pair in make_pairs(df))
    save_comparison(scores, REFERENCES, OUT_DIR, SAVED_IN)


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_doc2vec_biographies()
