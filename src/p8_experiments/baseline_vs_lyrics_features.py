"""Partie 8 : apport des 12 variables des paroles à la baseline.

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_features.py
Besoins :
  - la baseline déjà lancée (p8_experiments/baseline.py) : results/8_experiments/baseline/ ;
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

Sorties dans results/8_experiments/baseline_vs_lyrics_features/ :
  performances.csv     une ligne par modèle : CV, test, gains
  ranking.csv          les 12 variables classées sur leur gain moyen de RMSE en CV
  fold_scores.csv      les scores et les gains de chaque modèle sur chaque pli
  figures/             comparaison des modèles, classement des gains
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, cross_validate

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from outils.models import xgboost  # noqa: E402
from p8_experiments.baseline import load_dataset, make_split  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + VARIABLES DES PAROLES"
BASELINE_DIR = config.EXPERIMENTS_DIR / "baseline"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_features"

BASELINE_NAME = "A. Baseline"
ALL_NAME = "B. Baseline + 12 variables"
METRICS = ["rmse", "mae", "r2"]
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

TOLERANCE = 1e-5         # écart maximum accepté avec la RMSE en CV enregistrée par baseline.py
MIN_FOLDS_IMPROVED = 4   # « stable » : gain moyen positif et au moins 4 plis améliorés sur 5


# --- Données -------------------------------------------------------------------
def load_data():
    """Table commune + les 12 variables des paroles, dans le même ordre de lignes."""
    df = load_dataset()
    lyrics = pd.read_csv(config.LYRICS_FEATURES_PATH)

    # is_instrumental est dans les deux fichiers : on garde celle de la table commune,
    # et l'autre sert seulement à vérifier qu'elles sont égales
    lyrics = lyrics.rename(columns={"is_instrumental": "is_instrumental_lyrics"})
    merged = df.merge(lyrics, on="track_id", how="left", validate="one_to_one")

    if list(merged["track_id"]) != list(df["track_id"]):
        raise ValueError("La jointure a changé le nombre ou l'ordre des lignes.")
    if not (merged["is_instrumental"] == merged["is_instrumental_lyrics"]).all():
        raise ValueError("is_instrumental n'est pas identique dans les deux fichiers.")
    merged = merged.drop(columns="is_instrumental_lyrics")

    # Mêmes morceaux de test que la baseline, dans le même ordre
    baseline_test = pd.read_csv(BASELINE_DIR / "predictions.csv")["track_id"]
    if list(merged.loc[merged["split"] == "test", "track_id"]) != list(baseline_test):
        raise ValueError("Les morceaux du test ne sont pas ceux de la baseline.")

    print(f"{len(merged)} morceaux, dont {len(baseline_test)} dans le test : les mêmes que la baseline")
    return merged


# --- Évaluation ----------------------------------------------------------------
def build_model(extra_features):
    """XGBoost de la baseline (mêmes hyperparamètres), avec des variables en plus.
    Renvoie le pipeline et la liste de ses variables."""
    with open(BASELINE_DIR / "run_info.json", encoding="utf-8") as f:
        best_params = json.load(f)["best_params"]

    baseline = config.FEATURE_SETS["baseline"]
    numeric = baseline["numeric"] + extra_features
    pipeline, _ = xgboost(numeric, baseline["categorical"])  # la grille ne sert pas : aucune recherche
    return pipeline.set_params(**best_params), baseline["categorical"] + numeric


def cv_scores(df, model_name, extra_features):
    """Scores du modèle sur les 5 plis du train (une ligne par pli)."""
    pipeline, features = build_model(extra_features)
    X_train, _, y_train, _, artists_train = make_split(df, features)

    # Les mêmes plis que baseline.py
    folds = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_validate(pipeline, X_train, y_train, groups=artists_train, cv=folds,
                            scoring=SCORING, n_jobs=-1, error_score="raise")
    return pd.DataFrame({
        "model": model_name,
        "fold": range(1, config.CV_FOLDS + 1),
        "rmse": -scores["test_rmse"],  # scikit-learn donne les erreurs en négatif
        "mae": -scores["test_mae"],
        "r2": scores["test_r2"],
    })


def test_scores(df, extra_features):
    """Entraîne le modèle sur tout le train, puis le mesure sur le test."""
    pipeline, features = build_model(extra_features)
    X_train, X_test, y_train, y_test, _ = make_split(df, features)
    y_pred = pipeline.fit(X_train, y_train).predict(X_test)
    return {
        "rmse": root_mean_squared_error(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }


def baseline_scores(df):
    """Modèle A : scores par pli recalculés (baseline.py ne les enregistre pas), et scores
    de test relus dans models_summary.csv, sans réentraîner sur tout le train."""
    saved = pd.read_csv(BASELINE_DIR / "models_summary.csv").set_index("model").loc["XGBoost"]
    folds = cv_scores(df, BASELINE_NAME, [])

    # Contrôle : on doit retrouver la RMSE en CV de la baseline, sinon rien n'est comparable
    difference = abs(folds["rmse"].mean() - saved["cv_rmse_mean"])
    print(f"RMSE en CV de la baseline : {folds['rmse'].mean():.6f} recalculée, "
          f"{saved['cv_rmse_mean']:.6f} enregistrée (écart {difference:.1e})")
    if difference > TOLERANCE:
        raise ValueError(f"La baseline n'est pas reproduite : écart de {difference:.6f} sur la RMSE en CV.")

    return folds, {metric: saved[f"test_{metric}"] for metric in METRICS}


def gain(metric, reference, value):
    """Gain par rapport à la baseline, positif quand c'est mieux : l'erreur (RMSE, MAE)
    doit baisser, le R² doit monter."""
    return value - reference if metric == "r2" else reference - value


def evaluate_all(df):
    """Évalue A, B et les 12 modèles C.
    Renvoie les scores par pli (avec les gains) et le tableau des performances."""
    models = {BASELINE_NAME: [], ALL_NAME: config.LYRICS_FEATURES}
    for feature in config.LYRICS_FEATURES:
        models[f"C. + {feature}"] = [feature]

    baseline_folds, baseline_test = baseline_scores(df)
    all_folds, rows = [], []

    for model_name, extra_features in models.items():
        if model_name == BASELINE_NAME:
            folds, test = baseline_folds.copy(), baseline_test
        else:
            folds, test = cv_scores(df, model_name, extra_features), test_scores(df, extra_features)

        row = {"model": model_name, "n_features": 3 + len(extra_features)}
        for metric in METRICS:
            # Gain pli par pli : le modèle et la baseline sont mesurés sur les mêmes morceaux
            folds[f"gain_{metric}"] = gain(metric, baseline_folds[metric], folds[metric])
            row[f"cv_{metric}_mean"] = folds[metric].mean()
            row[f"cv_{metric}_std"] = folds[metric].std(ddof=1)
            row[f"test_{metric}"] = test[metric]
            row[f"gain_cv_{metric}_mean"] = folds[f"gain_{metric}"].mean()
            row[f"gain_cv_{metric}_std"] = folds[f"gain_{metric}"].std(ddof=1)
            row[f"folds_improved_{metric}"] = (folds[f"gain_{metric}"] > 0).sum()
            row[f"gain_test_{metric}"] = gain(metric, baseline_test[metric], test[metric])

        all_folds.append(folds)
        rows.append(row)
        print(f"{model_name} : évalué", flush=True)

    return pd.concat(all_folds, ignore_index=True), pd.DataFrame(rows)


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


# --- Enchaînement ----------------------------------------------------------------
def compare_with_lyrics():
    """Évalue les 14 modèles, classe les variables, puis enregistre tableaux et figures."""
    print_section("Données")
    df = load_data()

    print_section("Évaluation des 14 modèles")
    fold_scores, performances = evaluate_all(df)
    ranking = rank_features(fold_scores, performances)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    performances.to_csv(OUT_DIR / "performances.csv", index=False)
    ranking.to_csv(OUT_DIR / "ranking.csv", index=False)
    fold_scores.to_csv(OUT_DIR / "fold_scores.csv", index=False)

    viz.plot_enriched_models(performances, OUT_DIR / "figures")
    viz.plot_feature_gains(ranking, fold_scores, OUT_DIR / "figures")

    print_section("Résultats")
    shown = performances.set_index("model")
    print_table(shown[["cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean", "test_rmse", "test_mae", "test_r2"]],
                "Performances (CV sur le train, puis test)", decimals=4)
    print_table(shown[["gain_cv_rmse_mean", "folds_improved_rmse", "gain_cv_mae_mean", "gain_cv_r2_mean",
                       "gain_test_rmse", "gain_test_mae", "gain_test_r2"]].iloc[1:],
                "Gains par rapport à la baseline (positif = mieux)", decimals=5)
    print_table(ranking.set_index("rank")[["feature", "gain_cv_rmse_mean", "gain_cv_rmse_std", "folds_improved", "status",
                                           "gain_vs_is_instrumental", "folds_better_than_is_instrumental"]],
                "Classement des 12 variables (gain moyen de RMSE en CV)", decimals=5)

    # Les gains ne s'additionnent pas : les variables se recoupent
    total = ranking["gain_cv_rmse_mean"].sum()
    gain_all = shown.loc[ALL_NAME, "gain_cv_rmse_mean"]
    print(f"\nSomme des 12 gains individuels : {total:.5f}, gain des 12 variables ensemble : {gain_all:.5f}")
    print(f"Résultats -> {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_lyrics()
