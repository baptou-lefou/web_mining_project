"""Partie 8 : tous les résultats des expériences sur les textes, réunis dans un seul tableau.

Lancement : uv run python src/p8_experiments/summary.py (quelques secondes, aucun modèle entraîné)
Besoins : toutes les expériences de EXPERIMENTS déjà lancées. Leurs scores sont seulement relus.

Le tableau a une ligne par texte ajouté au modèle, et deux groupes de colonnes :
  - « baseline » : la baseline + ce texte (modèle C), comparée à la baseline seule (A) ;
  - « + 12 var. » : la même chose avec les 12 variables des paroles (D), comparée à la baseline +
    12 variables (B).
« plis » = sur combien des 5 plis le texte fait baisser l'erreur.
Les modèles se comparent sur la RMSE en validation croisée (CV). Le test sert seulement à confirmer.

Sorties dans results/8_experiments/summary/ :
  summary.csv          le tableau (+ image)
  figures/summary.png  la RMSE de chaque modèle, sans puis avec les 12 variables
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_table  # noqa: E402
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME  # noqa: E402
from p8_experiments.comparison import compare_models, load_saved_scores, model_names  # noqa: E402

PART_TITLE = "PARTIE 8 : TOUS LES RÉSULTATS EN UN TABLEAU"
OUT_DIR = config.EXPERIMENTS_DIR / "summary"

# Les expériences à relire
EXPERIMENTS = [
    "baseline_vs_lyrics_features",
    "baseline_vs_lyrics_tfidf",
    "baseline_vs_lyrics_doc2vec",
    "baseline_vs_lyrics_bert",
    "baseline_vs_lyrics_bert_finetuned",
    "baseline_vs_lyrics_pca",
    "baseline_vs_biographies",
    "baseline_vs_doc2vec_biographies",
    "baseline_vs_best_texts",
]

# Les lignes du tableau : les textes, avec le nom que leur donnent les expériences
TEXTS = [
    "TF-IDF",
    "Doc2Vec", "Doc2Vec (PCA 90%)", "Doc2Vec (PCA 80%)",
    "BERT paroles", "BERT paroles (PCA 90%)", "BERT paroles (PCA 80%)",
    "BERT paroles fine-tuné",
    "BERT biographie", "BERT biographie (PCA 90%)", "BERT biographie (PCA 80%)",
    "Doc2Vec (PCA 80%) + BERT biographie (PCA 90%)",
    "BERT paroles fine-tuné + BERT biographie (PCA 90%)",
]


def load_models(texts):
    """Relit les scores de tous les modèles, et compare chacun au même modèle sans son texte."""
    references = {BASELINE_NAME: None, ALL_NAME: BASELINE_NAME}
    for name_c, name_d in texts.values():
        references |= {name_c: BASELINE_NAME, name_d: ALL_NAME}
    fold_scores, test_scores = load_saved_scores(list(references), EXPERIMENTS)
    return compare_models(fold_scores, test_scores, references).set_index("model")


def build_table(models, texts):
    """Le grand tableau : une ligne par texte, sans puis avec les 12 variables."""
    rows = []
    for text, (name_c, name_d) in ({"aucun": (BASELINE_NAME, ALL_NAME)} | texts).items():
        row = {"texte ajouté": text,
               "colonnes": models.loc[name_c, "n_features"] - models.loc[BASELINE_NAME, "n_features"]}
        for group, name in [("baseline", name_c), ("+ 12 var.", name_d)]:
            row[f"{group} : RMSE CV"] = models.loc[name, "cv_rmse_mean"]
            row[f"{group} : plis"] = f"{models.loc[name, 'folds_improved_rmse']:.0f} sur 5" if name != BASELINE_NAME else "–"
            row[f"{group} : RMSE test"] = models.loc[name, "test_rmse"]
            row[f"{group} : R² test"] = models.loc[name, "test_r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize():
    """Construit le tableau et la figure, à partir des scores déjà enregistrés."""
    texts = {text: model_names(text) for text in TEXTS}
    models = load_models(texts)
    table = build_table(models, texts)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "summary.csv", index=False)
    print_table(table.set_index("texte ajouté"), "Ce que chaque texte apporte (RMSE : plus bas = mieux)", decimals=4)
    viz.render_table(table, OUT_DIR, "summary.png", decimals=4, row_height=1.8)
    viz.plot_models_rmse(models.reset_index(), OUT_DIR / "figures", "summary.png", side_by_side=True)

    best = models["cv_rmse_mean"].idxmin()
    print(f"\nMeilleur modèle en validation croisée : {best}")
    print(f"Résultats -> {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    print_part(PART_TITLE)
    summarize()
