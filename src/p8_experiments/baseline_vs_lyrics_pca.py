"""Partie 8 : les vecteurs des paroles sont-ils plus utiles une fois réduits par une PCA ?

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_pca.py
Besoins :
  - les expériences baseline_vs_lyrics_features.py, baseline_vs_lyrics_doc2vec.py et
    baseline_vs_lyrics_bert.py déjà lancées : les modèles sans PCA y sont relus ;
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet, pour Doc2Vec ;
  - les vecteurs BERT des paroles data/6_text_mining/lyrics_bert.parquet ;
  - les vecteurs Doc2Vec data/6_text_mining/lyrics_doc2vec.parquet, pour la figure de la PCA seulement.

La PCA (analyse en composantes principales) remplace les colonnes d'un vecteur par de nouvelles
colonnes, les composantes, rangées de la plus à la moins importante. On garde les premières, jusqu'à
conserver 90 % ou 80 % de la variance, c'est-à-dire de ce qui change d'un texte à l'autre.
L'idée : moins de colonnes, donc moins de risques que XGBoost apprenne par cœur.

Modèles comparés, pour Doc2Vec puis pour BERT (non fine-tuné) :
  A et B : la baseline, sans puis avec les 12 variables des paroles (relus)
  C : la baseline + le vecteur entier (relu), puis réduit à 90 % et à 80 % de la variance
  D : la même chose, avec les 12 variables en plus
Question : un vecteur réduit fait-il mieux que le même vecteur entier ?

Pourquoi 90 % et 80 % ? Ce sont des seuils courants, mais aucun n'est « le bon ». On en essaie donc
deux, et c'est la validation croisée qui dit si la PCA aide.

Pourquoi pas de PCA sur le TF-IDF ?
  - La PCA commence par centrer les données. Les zéros du TF-IDF (« ce mot est absent ») deviennent
    alors d'autres nombres. Pour un TF-IDF, scikit-learn conseille une autre méthode, qui ne centre
    pas : la SVD tronquée, aussi appelée LSA.
  - Dans le TF-IDF, une colonne = un mot, et XGBoost peut s'en servir directement (« la chanson
    contient-elle ce mot ? »). Une composante mélange les 1 000 mots : ce n'est plus possible.
  Les colonnes de Doc2Vec et de BERT n'ont, elles, aucun sens prises une par une.
Et pas de PCA sur le BERT fine-tuné : il ne donne qu'une colonne.

Protocole : celui des autres expériences (comparison.py). Pas de fuite : Doc2Vec et la PCA sont
réappris à chaque fois, sur les morceaux d'entraînement seulement.

Sorties dans results/8_experiments/baseline_vs_lyrics_pca/ :
  performances.csv     une ligne par modèle : CV, test, gains par rapport à son modèle de référence
                       (n_features - 3 = nombre de composantes gardées, pour les modèles C)
  fold_scores.csv      les scores de chaque modèle sur chaque pli
  figures/             la RMSE de chaque modèle, en CV et sur le test (models_rmse.png), et le nombre
                       de composantes gardées à chaque seuil (pca_components.png)
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from p6_text_mining.lyrics_doc2vec import learn_doc2vec  # noqa: E402
from p6_text_mining.lyrics_tfidf import load_lemmas  # noqa: E402
from p8_experiments.baseline_vs_lyrics_bert import VECTOR_COLUMNS as BERT_COLUMNS, load_vectors  # noqa: E402
from p8_experiments.baseline_vs_lyrics_doc2vec import VECTOR_COLUMNS as DOC2VEC_COLUMNS, add_doc2vec  # noqa: E402
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, load_data  # noqa: E402
from p8_experiments.comparison import make_pairs, model_names, plot_pca, reduce_with_pca, save_comparison, score_text  # noqa: E402

PART_TITLE = "PARTIE 8 : PCA SUR LES VECTEURS DES PAROLES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_pca"
SAVED_IN = ["baseline_vs_lyrics_features", "baseline_vs_lyrics_doc2vec", "baseline_vs_lyrics_bert"]

VECTORS = {"Doc2Vec": DOC2VEC_COLUMNS, "BERT paroles": BERT_COLUMNS}


def get_references():
    """Modèle -> modèle de référence. Un modèle avec PCA est comparé au même modèle sans PCA :
    l'écart entre les deux vient donc de la PCA seule."""
    references = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME}
    for vector in VECTORS:
        full_c, full_d = model_names(vector)
        references |= {full_c: BASELINE_NAME, full_d: ALL_NAME}
        for share in config.PCA_SHARES:
            pca_c, pca_d = model_names(f"{vector} (PCA {share:.0%})")
            references |= {pca_c: full_c, pca_d: full_d}
    return references


def train_and_score(train, evaluated):
    """Réduit chaque vecteur avec chaque seuil, puis entraîne les modèles C et D et les mesure."""
    # Doc2Vec ne voit que les morceaux d'entraînement, sans les instrumentaux (aucun mot)
    model = learn_doc2vec(train.loc[train["lemmas"] != "", "lemmas"])
    train, evaluated = add_doc2vec(train, model), add_doc2vec(evaluated, model)

    scores = {}
    for vector, columns in VECTORS.items():
        for share in config.PCA_SHARES:
            small_train, small_evaluated, components = reduce_with_pca(train, evaluated, columns, share)
            scores |= score_text(f"{vector} (PCA {share:.0%})", small_train, small_evaluated, components)
    return scores


def show_components(df):
    """Dessine le nombre de composantes gardées pour Doc2Vec et pour BERT, sur tout le train."""
    # Doc2Vec : les vecteurs enregistrés par la partie 6, appris eux aussi sur tout le train
    doc2vec = pd.read_parquet(config.LYRICS_DOC2VEC_PATH)
    train = df[df["split"] == "train"].merge(doc2vec, on="track_id", how="left", validate="one_to_one")
    plot_pca(train, VECTORS, OUT_DIR)


def compare_with_pca():
    """Évalue les 8 modèles avec PCA sur les 5 plis et sur le test, puis les compare aux vecteurs entiers."""
    print_section("Données")
    df = load_data().merge(load_lemmas()[["track_id", "lemmas"]], on="track_id", how="left", validate="one_to_one")
    df = df.merge(load_vectors(), on="track_id", how="left", validate="one_to_one")

    print_section("Évaluation des modèles avec PCA")
    print("6 calculs en parallèle : un par pli, puis un pour le test", flush=True)
    scores = Parallel(n_jobs=6)(delayed(train_and_score)(*pair) for pair in make_pairs(df))
    save_comparison(scores, get_references(), OUT_DIR, SAVED_IN)
    show_components(df)


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_pca()
