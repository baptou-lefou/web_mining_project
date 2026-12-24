"""Partie 8 : protocole commun aux expériences sur les vecteurs de paroles.

Rôle : évaluer le TF-IDF, Doc2Vec et BERT exactement de la même façon. Chacun de leurs scripts
baseline_vs_lyrics_... ne contient que ce qui lui est propre : comment il obtient ses variables.
Le reste est ici.
Ce fichier ne se lance pas seul.

Étapes :
  1. make_pairs() : découpe les morceaux en 5 plis, plus le test ;
  2. fit_and_score() : entraîne XGBoost, puis le mesure sur des morceaux jamais vus ;
  3. compare_models() : calcule le gain de chaque modèle par rapport à son modèle de référence ;
  4. save_comparison() : enregistre et affiche les résultats.
"""
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from outils import config, viz
from outils.display import print_section, print_table
from p8_experiments.baseline_vs_lyrics_features import ALL_NAME, BASELINE_NAME, METRICS, build_model, gain
from p8_experiments.baseline_vs_lyrics_features import OUT_DIR as PREVIOUS_DIR


# --- Évaluation ------------------------------------------------------------------
def make_pairs(df):
    """Les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    # Les mêmes plis que les autres expériences, groupés par artiste
    folds = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pairs = [(train.iloc[fit_rows], train.iloc[valid_rows])
             for fit_rows, valid_rows in folds.split(train, groups=train[config.GROUP_COLUMN])]
    # Mesure finale : on réapprend sur tout le train, et le test ne sert qu'une fois
    return pairs + [(train, test)]


def fit_and_score(train, evaluated, extra_features):
    """Entraîne XGBoost sur `train` (baseline + extra_features), et le mesure sur `evaluated`.

    Les hyperparamètres sont ceux de la baseline. Le modèle utilise un seul cœur, comme dans les
    autres expériences : avec plusieurs, XGBoost donne des scores légèrement différents."""
    pipeline, features = build_model(extra_features)
    y_pred = pipeline.fit(train[features], train[config.TARGET]).predict(evaluated[features])

    y_true = evaluated[config.TARGET]
    return {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


# --- Comparaison -----------------------------------------------------------------
def load_saved_scores():
    """Scores des modèles A et B, déjà enregistrés par baseline_vs_lyrics_features.py."""
    names = [BASELINE_NAME, ALL_NAME]
    fold_scores = pd.read_csv(PREVIOUS_DIR / "fold_scores.csv")
    fold_scores = fold_scores.loc[fold_scores["model"].isin(names), ["model", "fold"] + METRICS]
    saved = pd.read_csv(PREVIOUS_DIR / "performances.csv").set_index("model")
    test_scores = {name: {metric: saved.loc[name, f"test_{metric}"] for metric in METRICS} for name in names}
    return fold_scores, test_scores


def compare_models(fold_scores, test_scores, references):
    """Une ligne par modèle : moyenne et écart-type en CV, test, et gain par rapport à son modèle
    de référence (positif = mieux), mesuré pli par pli sur les mêmes morceaux."""
    rows = []
    for name, reference in references.items():
        folds = fold_scores[fold_scores["model"] == name].set_index("fold")
        row = {"model": name, "reference": reference}
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = folds[metric].mean()
            row[f"cv_{metric}_std"] = folds[metric].std(ddof=1)
            row[f"test_{metric}"] = test_scores[name][metric]
            if reference:  # aucune référence pour la baseline
                reference_folds = fold_scores[fold_scores["model"] == reference].set_index("fold")
                gains = gain(metric, reference_folds[metric], folds[metric])
                row[f"gain_cv_{metric}"] = gains.mean()
                row[f"folds_improved_{metric}"] = (gains > 0).sum()
                row[f"gain_test_{metric}"] = gain(metric, test_scores[reference][metric], test_scores[name][metric])
        rows.append(row)
    return pd.DataFrame(rows)


def save_comparison(scores, references, out_dir):
    """Compare les nouveaux modèles à A et B, puis enregistre les tableaux et la figure.

    scores : un dictionnaire {modèle: ses mesures} par couple de make_pairs(), le test en dernier.
    references : modèle -> modèle de référence, dans l'ordre d'affichage."""
    fold_scores, test_scores = load_saved_scores()
    new_folds = pd.DataFrame([{"model": name, "fold": fold, **scores[fold - 1][name]}
                              for name in scores[0] for fold in range(1, config.CV_FOLDS + 1)])
    fold_scores = pd.concat([fold_scores, new_folds], ignore_index=True)
    performances = compare_models(fold_scores, test_scores | scores[-1], references)

    out_dir.mkdir(parents=True, exist_ok=True)
    performances.to_csv(out_dir / "performances.csv", index=False)
    fold_scores.to_csv(out_dir / "fold_scores.csv", index=False)
    viz.plot_models_rmse(fold_scores, performances, out_dir / "figures")

    print_section("Résultats")
    shown = performances.set_index("model")
    print_table(shown[["cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean", "test_rmse", "test_mae", "test_r2"]],
                "Performances (CV sur le train, puis test)", decimals=4)
    print_table(shown[["reference", "gain_cv_rmse", "folds_improved_rmse", "gain_cv_mae", "gain_cv_r2",
                       "gain_test_rmse", "gain_test_mae", "gain_test_r2"]].iloc[1:].astype({"folds_improved_rmse": int}),
                "Gains par rapport au modèle de référence (positif = mieux)", decimals=5)
    print(f"\nRésultats -> {out_dir.relative_to(config.ROOT)}")
