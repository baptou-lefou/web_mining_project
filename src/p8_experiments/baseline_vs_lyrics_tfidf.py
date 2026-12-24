"""Partie 8 : apport du TF-IDF des paroles, sans puis avec les 12 variables.

Lancement : uv run python src/p8_experiments/baseline_vs_lyrics_tfidf.py
Besoins :
  - l'expérience des 12 variables déjà lancée (p8_experiments/baseline_vs_lyrics_features.py) :
    les scores des modèles A et B y sont relus, sans les réentraîner ;
  - les lemmes des paroles data/6_text_mining/lyrics_lemmas.parquet
    (produits par p6_text_mining/lyrics_preprocessing.py).

Modèles comparés :
  A : la baseline (duration_ms, explicit, track_genre)
  B : la baseline + les 12 variables des paroles
  C : la baseline + le TF-IDF des paroles (1 000 mots)
  D : la baseline + les 12 variables + le TF-IDF
Deux questions :
  C contre A : les mots des paroles aident-ils à prédire la danceability ?
  D contre B : apportent-ils encore quelque chose une fois les 12 variables présentes ?

Protocole : celui des autres expériences. XGBoost avec les hyperparamètres de la baseline (aucune
recherche), mêmes morceaux, même test, mêmes 5 plis groupés par artiste.

Pas de fuite : on ne relit pas lyrics_tfidf.parquet, car ce fichier est appris sur tout le train.
Dans la validation croisée, le pli évalué aurait donc aidé à choisir les mots et leurs IDF.
Ici, le TF-IDF est réappris à chaque fois, sur les morceaux d'entraînement seulement.

Sorties dans results/8_experiments/baseline_vs_lyrics_tfidf/ :
  performances.csv     une ligne par modèle : CV, test, gains par rapport à son modèle de référence
  fold_scores.csv      les scores de chaque modèle sur chaque pli
  figures/             RMSE des quatre modèles, pli par pli
interpretation.md (même dossier) est écrit à la main à partir de ces CSV : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section, print_table  # noqa: E402
from p6_text_mining.lyrics_tfidf import learn_tfidf, load_lemmas  # noqa: E402
from p8_experiments.baseline_vs_lyrics_features import (  # noqa: E402
    ALL_NAME, BASELINE_NAME, METRICS, build_model, gain, load_data)
from p8_experiments.baseline_vs_lyrics_features import OUT_DIR as PREVIOUS_DIR  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + TF-IDF DES PAROLES"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_lyrics_tfidf"

TFIDF_NAME = "C. Baseline + TF-IDF"
ALL_TFIDF_NAME = "D. Baseline + 12 variables + TF-IDF"
MODELS = [BASELINE_NAME, ALL_NAME, TFIDF_NAME, ALL_TFIDF_NAME]
# Modèle -> modèle de référence : les mêmes variables, sans celles dont on mesure l'apport
REFERENCES = {ALL_NAME: BASELINE_NAME, TFIDF_NAME: BASELINE_NAME, ALL_TFIDF_NAME: ALL_NAME}


# --- Entraînement ----------------------------------------------------------------
def add_tfidf(df, vectorizer):
    """Ajoute à la table une colonne tfidf_<mot> par mot. Un instrumental a des zéros partout."""
    columns = [f"tfidf_{word}" for word in vectorizer.get_feature_names_out()]
    weights = vectorizer.transform(df["lemmas"]).toarray()
    return pd.concat([df, pd.DataFrame(weights, columns=columns, index=df.index)], axis=1), columns


def train_and_score(train, evaluated, extra_features):
    """Apprend le TF-IDF puis XGBoost sur `train`, et mesure le modèle sur `evaluated`.
    extra_features : les variables ajoutées en plus de la baseline et du TF-IDF."""
    # Le TF-IDF ne voit que les morceaux d'entraînement, sans les instrumentaux (aucun mot)
    vectorizer = learn_tfidf(train.loc[train["lemmas"] != "", "lemmas"])
    train, words = add_tfidf(train, vectorizer)
    evaluated, _ = add_tfidf(evaluated, vectorizer)

    pipeline, features = build_model(extra_features + words)
    y_pred = pipeline.fit(train[features], train[config.TARGET]).predict(evaluated[features])

    y_true = evaluated[config.TARGET]
    return {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def evaluate_tfidf_model(df, model_name, extra_features):
    """Scores d'un modèle avec TF-IDF sur les 5 plis du train, puis sur le test."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    # Les mêmes plis que les autres expériences : (morceaux d'entraînement, morceaux évalués)
    folds = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pairs = [(train.iloc[fit_rows], train.iloc[valid_rows])
             for fit_rows, valid_rows in folds.split(train, groups=train[config.GROUP_COLUMN])]
    # Mesure finale : on réapprend sur tout le train, et le test ne sert qu'une fois
    pairs.append((train, test))

    # 3 calculs à la fois, pour ne pas saturer la mémoire. Chaque modèle garde un seul cœur, comme
    # dans les autres expériences : avec plusieurs, XGBoost donne des scores légèrement différents
    scores = Parallel(n_jobs=3)(delayed(train_and_score)(*pair, extra_features) for pair in pairs)

    fold_scores = pd.DataFrame(scores[:-1])
    fold_scores.insert(0, "fold", range(1, config.CV_FOLDS + 1))
    fold_scores.insert(0, "model", model_name)
    print(f"{model_name} : évalué", flush=True)
    return fold_scores, scores[-1]


# --- Comparaison -----------------------------------------------------------------
def compare_models(fold_scores, test_scores):
    """Une ligne par modèle : moyenne et écart-type en CV, test, et gain par rapport à son modèle
    de référence (positif = mieux), mesuré pli par pli sur les mêmes morceaux."""
    rows = []
    for name in MODELS:
        reference = REFERENCES.get(name)  # aucun pour la baseline
        folds = fold_scores[fold_scores["model"] == name].set_index("fold")
        row = {"model": name, "reference": reference}
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = folds[metric].mean()
            row[f"cv_{metric}_std"] = folds[metric].std(ddof=1)
            row[f"test_{metric}"] = test_scores[name][metric]
            if reference:
                reference_folds = fold_scores[fold_scores["model"] == reference].set_index("fold")
                gains = gain(metric, reference_folds[metric], folds[metric])
                row[f"gain_cv_{metric}"] = gains.mean()
                row[f"folds_improved_{metric}"] = (gains > 0).sum()
                row[f"gain_test_{metric}"] = gain(metric, test_scores[reference][metric], test_scores[name][metric])
        rows.append(row)
    return pd.DataFrame(rows)


# --- Enchaînement ----------------------------------------------------------------
def compare_with_tfidf():
    """Évalue C et D, les compare à A et B, puis enregistre les tableaux et la figure."""
    print_section("Données")
    df = load_data().merge(load_lemmas()[["track_id", "lemmas"]], on="track_id", how="left", validate="one_to_one")

    print_section("Évaluation des modèles C et D")
    c_folds, c_test = evaluate_tfidf_model(df, TFIDF_NAME, [])
    d_folds, d_test = evaluate_tfidf_model(df, ALL_TFIDF_NAME, config.LYRICS_FEATURES)

    # A et B : scores déjà enregistrés par l'expérience précédente
    saved_folds = pd.read_csv(PREVIOUS_DIR / "fold_scores.csv")
    saved_folds = saved_folds.loc[saved_folds["model"].isin([BASELINE_NAME, ALL_NAME]), ["model", "fold"] + METRICS]
    saved = pd.read_csv(PREVIOUS_DIR / "performances.csv").set_index("model")
    test_scores = {name: {metric: saved.loc[name, f"test_{metric}"] for metric in METRICS}
                   for name in [BASELINE_NAME, ALL_NAME]}
    test_scores[TFIDF_NAME] = c_test
    test_scores[ALL_TFIDF_NAME] = d_test

    fold_scores = pd.concat([saved_folds, c_folds, d_folds], ignore_index=True)
    performances = compare_models(fold_scores, test_scores)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    performances.to_csv(OUT_DIR / "performances.csv", index=False)
    fold_scores.to_csv(OUT_DIR / "fold_scores.csv", index=False)
    viz.plot_tfidf_models(fold_scores, performances, OUT_DIR / "figures")

    print_section("Résultats")
    shown = performances.set_index("model")
    print_table(shown[["cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_r2_mean", "test_rmse", "test_mae", "test_r2"]],
                "Performances (CV sur le train, puis test)", decimals=4)
    print_table(shown[["reference", "gain_cv_rmse", "folds_improved_rmse", "gain_cv_mae", "gain_cv_r2",
                       "gain_test_rmse", "gain_test_mae", "gain_test_r2"]].iloc[1:].astype({"folds_improved_rmse": int}),
                "Gains par rapport au modèle de référence (positif = mieux)", decimals=5)
    print(f"\nRésultats -> {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    print_part(PART_TITLE)
    compare_with_tfidf()
