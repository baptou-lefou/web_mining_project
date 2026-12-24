"""Partie 8 : apport du BERT fine-tuné sur les paroles, sans puis avec les 12 variables.

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_bert_finetuned.py
Besoins :
  - l'expérience des 12 variables déjà lancée (p8_experiments/baseline_vs_lyrics_features.py) :
    les scores des modèles A et B y sont relus, sans les réentraîner ;
  - les prédictions du BERT fine-tuné data/6_text_mining/lyrics_bert_finetuned.parquet
    (produites par p6_text_mining/lyrics_bert_finetuned.py).

Modèles comparés :
  A : la baseline (duration_ms, explicit, track_genre)
  B : la baseline + les 12 variables des paroles
  C : la baseline + la danceability devinée par BERT à partir des paroles (1 nombre)
  D : la baseline + les 12 variables + la danceability devinée par BERT
Deux questions :
  C contre A : l'avis de BERT sur les paroles aide-t-il à prédire la danceability ?
  D contre B : apporte-t-il encore quelque chose une fois les 12 variables présentes ?

Protocole : celui des autres expériences (comparison.py). XGBoost avec les hyperparamètres de la
baseline (aucune recherche), mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite vers le test : le BERT qui le prédit n'a appris que sur le train. Dans le train,
chaque chanson a été prédite par un BERT qui ne l'avait jamais vue : c'est le cross-fitting (voir
p6_text_mining/lyrics_bert_finetuned.py). XGBoost voit donc les vraies erreurs de BERT, et apprend à
quel point il peut lui faire confiance.
Une limite reste en validation croisée : les BERT qui ont prédit les chansons d'entraînement ont
appris, entre autres, sur celles du pli évalué. Le test, lui, n'est pas concerné.

Sorties dans results/8_experiments/baseline_vs_lyrics_bert_finetuned/ :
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
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, load_data  # noqa: E402
from p8_experiments.comparison import fit_and_score, make_pairs, save_comparison  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + BERT FINE-TUNÉ SUR LES PAROLES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_bert_finetuned"

BERT_NAME = "C. Baseline + BERT paroles fine-tuné"
ALL_BERT_NAME = "D. Baseline + 12 variables + BERT paroles fine-tuné"
# Modèle -> modèle de référence : les mêmes variables, sans celles dont on mesure l'apport
REFERENCES = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME,
              BERT_NAME: BASELINE_NAME, ALL_BERT_NAME: ALL_NAME}

SCORE_COLUMN = ["bert_finetuned"]   # une seule colonne : la danceability devinée par BERT


def load_predictions():
    """La danceability devinée par BERT pour chaque morceau. Un instrumental a une case vide."""
    if not config.LYRICS_BERT_FINETUNED_PATH.exists():
        raise FileNotFoundError(
            f"Prédictions introuvables : {config.LYRICS_BERT_FINETUNED_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord : uv run python src/p6_text_mining/lyrics_bert_finetuned.py"
        )
    predictions = pd.read_parquet(config.LYRICS_BERT_FINETUNED_PATH)
    if (predictions["bert"] == 0).any():   # 0 : morceau pas encore prédit
        raise ValueError("Le fine-tuning n'est pas terminé : relance p6_text_mining/lyrics_bert_finetuned.py")
    return predictions[["track_id"] + SCORE_COLUMN]


def train_and_score(train, evaluated):
    """Entraîne les modèles C et D sur `train`, et les mesure sur `evaluated`."""
    return {
        BERT_NAME: fit_and_score(train, evaluated, SCORE_COLUMN),
        ALL_BERT_NAME: fit_and_score(train, evaluated, config.LYRICS_FEATURES + SCORE_COLUMN),
    }


def compare_with_bert_finetuned():
    """Évalue C et D sur les 5 plis et sur le test, puis les compare à A et B."""
    print_section("Données")
    df = load_data().merge(load_predictions(), on="track_id", how="left", validate="one_to_one")

    print_section("Évaluation des modèles C et D")
    print("6 calculs en parallèle : un par pli, puis un pour le test", flush=True)
    scores = Parallel(n_jobs=6)(delayed(train_and_score)(*pair) for pair in make_pairs(df))
    save_comparison(scores, REFERENCES, OUT_DIR)


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_bert_finetuned()
