"""Partie 8 : apport des 12 variables des paroles à la baseline.

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_features.py   (environ 3 minutes)
Besoins :
  - la baseline déjà lancée (p8_experiments/baseline.py), pour ses hyperparamètres ;
  - la table commune data/4_common_dataset/common_dataset.csv ;
  - les métriques des paroles data/5_features/lyrics_features.csv.

Modèles comparés, tous avec XGBoost et les hyperparamètres de la baseline (aucune recherche) :
  A : la baseline (duration_ms, explicit, track_genre)
  B : la baseline + les 12 variables des paroles
  C : la baseline + une seule variable, pour chacune des 12

Protocole : celui de baseline.py. Mêmes morceaux, même découpage train / test, mêmes 5 plis
groupés par artiste. Un gain est toujours calculé par rapport à A, sur le même pli.
Un gain positif veut dire « mieux », pour les trois mesures (R², MAE, RMSE).
Le classement des variables se fait sur la validation croisée, jamais sur le test.

Étapes :
  1. evaluate_models() : mesure les 14 modèles sur les 5 plis, puis sur le test ;
  2. add_gains() : compare chaque modèle à la baseline, pli par pli ;
  3. build_performances() : résume chaque modèle en une ligne ;
  4. rank_features() : classe les 12 variables.

Sorties dans results/8_experiments/baseline_vs_lyrics_features/ :
  performances.csv     une ligne par modèle : CV, test, gains
  ranking.csv          les 12 variables classées sur leur gain moyen de RMSE en CV
  fold_scores.csv      les scores et les gains de chaque modèle sur chaque pli
  figures/             comparaison des modèles, classement des gains
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from outils.evaluation import FOLDS, fit_and_score, load_table, make_pairs  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + VARIABLES DES PAROLES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_features"

# Les 14 modèles : leur nom -> les variables ajoutées à la baseline
BASELINE_NAME = "A. Baseline"
ALL_NAME = "B. Baseline + 12 variables"
MODELS = {BASELINE_NAME: [], ALL_NAME: config.LYRICS_FEATURES}
for feature in config.LYRICS_FEATURES:
    MODELS[f"C. + {feature}"] = [feature]

METRICS = ["rmse", "mae", "r2"]
MIN_FOLDS_IMPROVED = 4   # « stable » : gain moyen positif et au moins 4 plis améliorés sur 5


# --- Évaluation ----------------------------------------------------------------
def evaluate_models(df):
    """Mesure les 14 modèles sur les 5 plis, puis sur le test. Une ligne par modèle et par pli."""
    pairs = make_pairs(df)
    rows = []
    for model, features in MODELS.items():
        # 6 calculs à la fois : un par pli, puis un pour le test
        results = Parallel(n_jobs=6)(delayed(fit_and_score)(*pair, features) for pair in pairs)
        for fold, scores in zip(FOLDS, results):
            rows.append({"model": model, "fold": fold, **scores})
        print(f"{model} : évalué", flush=True)
    return pd.DataFrame(rows)


def add_gains(scores):
    """Ajoute le gain de chaque modèle par rapport à la baseline, mesurée sur les mêmes morceaux.
    Il est positif quand c'est mieux : l'erreur (RMSE, MAE) doit baisser, le R² doit monter."""
    baseline = scores[scores["model"] == BASELINE_NAME].set_index("fold")
    for metric in METRICS:
        reference = scores["fold"].map(baseline[metric])   # le score de la baseline sur le même pli
        if metric == "r2":
            scores[f"gain_{metric}"] = scores[metric] - reference
        else:
            scores[f"gain_{metric}"] = reference - scores[metric]
    return scores


def build_performances(scores):
    """Une ligne par modèle : ses scores en validation croisée et sur le test, et ses gains."""
    rows = []
    for model in MODELS:
        model_scores = scores[scores["model"] == model]
        folds = model_scores[model_scores["fold"] != "test"]
        test = model_scores[model_scores["fold"] == "test"].iloc[0]

        row = {"model": model, "n_features": test["n_features"]}
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = folds[metric].mean()
            row[f"cv_{metric}_std"] = folds[metric].std()
            row[f"test_{metric}"] = test[metric]
            row[f"gain_cv_{metric}_mean"] = folds[f"gain_{metric}"].mean()
            row[f"gain_cv_{metric}_std"] = folds[f"gain_{metric}"].std()
            row[f"folds_improved_{metric}"] = (folds[f"gain_{metric}"] > 0).sum()
            row[f"gain_test_{metric}"] = test[f"gain_{metric}"]
        rows.append(row)
    return pd.DataFrame(rows)


# --- Classement ----------------------------------------------------------------
def rank_features(fold_scores, performances):
    """Les 12 variables, classées sur leur gain moyen de RMSE en CV (jamais sur le test).
    Chaque gain est aussi comparé à celui d'is_instrumental seule : les métriques valent 0
    ou NaN pour un instrumental, donc elles révèlent en partie cette information."""
    gains = fold_scores.pivot(index="fold", columns="model", values="gain_rmse")
    performances = performances.set_index("model")
    rows = []

    for feature in config.LYRICS_FEATURES:
        scores = performances.loc[f"C. + {feature}"]
        difference = gains[f"C. + {feature}"] - gains["C. + is_instrumental"]
        stable = scores["gain_cv_rmse_mean"] > 0 and scores["folds_improved_rmse"] >= MIN_FOLDS_IMPROVED
        rows.append({
            "feature": feature,
            "gain_cv_rmse_mean": scores["gain_cv_rmse_mean"],
            "gain_cv_rmse_std": scores["gain_cv_rmse_std"],
            "folds_improved": int(scores["folds_improved_rmse"]),
            "status": "stable" if stable else "non concluant",
            "gain_cv_mae_mean": scores["gain_cv_mae_mean"],
            "gain_cv_r2_mean": scores["gain_cv_r2_mean"],
            "gain_test_rmse": scores["gain_test_rmse"],  # pour information : ne sert pas au classement
            "gain_vs_is_instrumental": difference.mean(),
            "folds_better_than_is_instrumental": int((difference > 0).sum()),
        })

    ranking = pd.DataFrame(rows).sort_values("gain_cv_rmse_mean", ascending=False)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking.reset_index(drop=True)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    df = load_table()

    print_section("Évaluation des 14 modèles")
    scores = add_gains(evaluate_models(df))
    performances = build_performances(scores)
    fold_scores = scores[scores["fold"] != "test"].drop(columns="n_features")
    ranking = rank_features(fold_scores, performances)

    print_section("Résultats")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    performances.to_csv(OUT_DIR / "performances.csv", index=False)
    ranking.to_csv(OUT_DIR / "ranking.csv", index=False)
    fold_scores.to_csv(OUT_DIR / "fold_scores.csv", index=False)
    viz.plot_enriched_models(performances, OUT_DIR / "figures")
    viz.plot_feature_gains(ranking, fold_scores, OUT_DIR / "figures")

    shown = performances.set_index("model")
    print_table(shown[["cv_rmse_mean", "cv_mae_mean", "cv_r2_mean", "test_rmse", "test_mae", "test_r2"]],
                "Performances (CV sur le train, puis test)", decimals=4)
    print_table(ranking.set_index("rank")[["feature", "gain_cv_rmse_mean", "folds_improved", "status", "gain_vs_is_instrumental"]],
                "Classement des 12 variables (gain moyen de RMSE en CV)", decimals=5)

    # Les gains ne s'additionnent pas : les variables se recoupent
    print(f"\nSomme des 12 gains individuels : {ranking['gain_cv_rmse_mean'].sum():.5f}, "
          f"gain des 12 variables ensemble : {shown.loc[ALL_NAME, 'gain_cv_rmse_mean']:.5f}")
