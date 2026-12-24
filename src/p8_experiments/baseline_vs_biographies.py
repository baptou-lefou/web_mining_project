"""Partie 8 : apport des biographies Wikipédia des artistes, sans puis avec les 12 variables.

Lancement : uv run python src/p8_experiments/baseline_vs_biographies.py
Besoins :
  - l'expérience des 12 variables déjà lancée (p8_experiments/baseline_vs_lyrics_features.py) :
    les scores des modèles A et B y sont relus, sans les réentraîner ;
  - les vecteurs des biographies data/6_text_mining/biographies_bert.parquet
    (produits par p6_text_mining/biographies_bert.py).

BERT transforme chaque biographie en 256 nombres. On les donne à XGBoost de trois façons, comme pour
les paroles :
  BERT biographie : les 256 nombres, tels quels ;
  PCA 90 % et PCA 80 % : réduits par une PCA qui garde 90 % ou 80 % de leur variance.

Modèles comparés :
  A : la baseline (duration_ms, explicit, track_genre)
  B : la baseline + les 12 variables des paroles
  C : la baseline + la biographie, pour chacune des trois façons
  D : la baseline + les 12 variables + la biographie, pour chacune des trois façons
Deux questions :
  C contre A et D contre B : la biographie aide-t-elle à prédire la danceability ?
  entre les trois façons : la PCA aide-t-elle ?

Protocole : celui des autres expériences (comparison.py). XGBoost avec les hyperparamètres de la
baseline (aucune recherche), mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite : BERT est déjà entraîné et on ne le modifie pas, donc ses vecteurs peuvent être relus
dans tous les plis. La PCA, elle, est réapprise à chaque fois, sur les morceaux d'entraînement seulement.

Sorties dans results/8_experiments/baseline_vs_biographies/ :
  performances.csv     une ligne par modèle : CV, test, gains par rapport à son modèle de référence
                       (n_features - 3 = nombre de colonnes données par la biographie, pour les modèles C)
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
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, load_data  # noqa: E402
from p8_experiments.comparison import make_pairs, plot_pca, reduce_with_pca, save_comparison, score_text  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + BIOGRAPHIES DES ARTISTES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_biographies"

VECTOR_COLUMNS = [f"bert_{i}" for i in range(config.BERT_SIZE)]   # les 256 nombres de BERT

# La façon qui a la plus petite erreur en validation croisée : une PCA qui garde 90 % de la variance.
# Elle est reprise par les deux expériences qui réunissent les paroles et la biographie.
BEST_SHARE = 0.90


def load_biographies():
    """Le vecteur BERT de la biographie de chaque artiste."""
    if not config.BIOGRAPHIES_BERT_PATH.exists():
        raise FileNotFoundError(
            f"Vecteurs introuvables : {config.BIOGRAPHIES_BERT_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord : uv run python src/p6_text_mining/biographies_bert.py"
        )
    return pd.read_parquet(config.BIOGRAPHIES_BERT_PATH)


def train_and_score(train, evaluated):
    """Pour chaque façon de donner la biographie, entraîne les modèles C et D et les mesure."""
    scores = score_text("BERT biographie", train, evaluated, VECTOR_COLUMNS)
    for share in config.PCA_SHARES:
        small_train, small_evaluated, components = reduce_with_pca(train, evaluated, VECTOR_COLUMNS, share)
        scores |= score_text(f"BERT biographie (PCA {share:.0%})", small_train, small_evaluated, components)
    return scores


def compare_with_biographies():
    """Évalue les 6 modèles sur les 5 plis et sur le test, puis les compare à A et B."""
    print_section("Données")
    # Toutes les chansons d'un artiste reçoivent la même biographie
    df = load_data().merge(load_biographies(), on="main_artist", how="left", validate="many_to_one")
    print(f"Morceaux sans biographie : {df[VECTOR_COLUMNS[0]].isna().sum()}")

    print_section("Évaluation des modèles C et D")
    print("6 calculs en parallèle : un par pli, puis un pour le test", flush=True)
    scores = Parallel(n_jobs=6)(delayed(train_and_score)(*pair) for pair in make_pairs(df))

    # Modèle -> modèle de référence : les mêmes variables, sans la biographie
    references = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME}
    references |= {name: BASELINE_NAME if name.startswith("C.") else ALL_NAME for name in scores[0]}
    save_comparison(scores, references, OUT_DIR)
    plot_pca(df[df["split"] == "train"], {"BERT biographie": VECTOR_COLUMNS}, OUT_DIR)


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_biographies()
