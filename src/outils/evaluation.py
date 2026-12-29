"""La façon d'évaluer un modèle, la même pour toutes les expériences de la partie 8.
Ce fichier ne se lance pas seul.

  1. load_table() : lit la table commune, avec les 10 variables des paroles ;
  2. make_pairs() : prépare les 5 plis du train, puis le test, réservé au modèle final ;
  3. train_and_predict() : entraîne XGBoost, puis prédit des morceaux qu'il n'a jamais vus ;
  4. fit_and_score() : fait la même chose, et mesure les erreurs.
"""
import json

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from outils import config
from outils.files import check_file
from outils.models import xgboost

FOLDS = ["1", "2", "3", "4", "5"]   # le nom des 5 plis, dans l'ordre de make_pairs()


def load_table():
    """La table commune (p4_common_dataset), avec les 10 variables des paroles (p5_features)."""
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py")
    check_file(config.LYRICS_FEATURES_PATH, "p5_features/lyrics_features.py")
    df = pd.read_csv(config.COMMON_PATH)
    lyrics = pd.read_csv(config.LYRICS_FEATURES_PATH).drop(columns="is_instrumental")   # déjà dans la table commune
    return df.merge(lyrics, on="track_id", how="left", validate="one_to_one")


def make_pairs(df):
    """Les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test.

    Pour comparer des modèles, on ne prend que les 5 plis : make_pairs(df)[:5]. Le test ne sert qu'au modèle final."""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    # Les mêmes plis que baseline.py, groupés par artiste
    folds = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pairs = [(train.iloc[fit_rows], train.iloc[valid_rows])
             for fit_rows, valid_rows in folds.split(train, groups=train[config.GROUP_COLUMN])]
    # Le dernier couple : on réapprend sur tout le train, puis on prédit le test
    return pairs + [(train, test)]


def train_model(train, extra_features):
    """Entraîne XGBoost sur `train`, avec la baseline + `extra_features`. Renvoie le modèle et ses colonnes.

    Les hyperparamètres sont ceux trouvés par baseline.py, sans nouvelle recherche : un écart entre
    deux modèles vient donc de leurs variables, et de rien d'autre."""
    path = config.BASELINE_DIR / "run_info.json"
    check_file(path, "p8_experiments/baseline.py")
    with open(path, encoding="utf-8") as f:
        best_params = json.load(f)["best_params"]

    numeric = config.BASELINE_NUMERIC + extra_features
    features = config.BASELINE_CATEGORICAL + numeric
    pipeline, _ = xgboost(numeric, config.BASELINE_CATEGORICAL)   # les plages ne servent pas : aucune recherche
    pipeline.set_params(**best_params).fit(train[features], train[config.TARGET])

    return pipeline, features


def train_and_predict(train, evaluated, extra_features):
    """Entraîne le modèle sur `train`, puis prédit `evaluated`."""
    pipeline, features = train_model(train, extra_features)
    return pipeline.predict(evaluated[features])


def fit_and_score(train, evaluated, extra_features):
    """Entraîne XGBoost avec train_and_predict(), puis mesure ses erreurs sur `evaluated`."""
    y_true, y_pred = evaluated[config.TARGET], train_and_predict(train, evaluated, extra_features)
    return {
        "n_features": len(config.BASELINE_CATEGORICAL + config.BASELINE_NUMERIC + extra_features),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }
