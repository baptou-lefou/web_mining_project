"""Partie 3 : expériences (comparaison de modèles sur un jeu de variables).

Besoins : la table nettoyée data/2_clean_data/clean_dataset_spotify.csv, produite par p2_clean.py.

Protocole, le même pour toutes les expériences :
  - partition train / test (80 % / 20 %) fixée par la graine, groupée par artiste (un artiste
    est soit dans le train, soit dans le test) et stratifiée sur la danceability ;
  - sur le train, validation croisée en 5 plis, groupée par artiste elle aussi, pour régler les
    hyperparamètres de chaque modèle par recherche aléatoire (N_ITER combinaisons tirées dans
    les plages de outils/models.py) ;
  - le meilleur modèle est choisi sur la RMSE moyenne en CV, jamais sur le test ;
  - le test ne sert qu'à mesurer l'erreur finale (RMSE, MAE, R²).

Modèles (outils/models.py) : Dummy (moyenne), Random Forest, XGBoost.

Sorties dans results/3_experiments/<nom>/ (le dossier est écrasé à chaque relance) :
  models_summary.csv  une ligne par modèle (CV, test, meilleurs hyperparamètres)
  predictions.csv     prédictions de chaque modèle sur le test
  run_info.json       ce que l'expérience a utilisé (variables, graine, date...) et le
                      meilleur modèle (choisi sur la RMSE en CV) avec ses hyperparamètres
  figures/            comparaison des modèles, diagnostic du meilleur modèle
et une ligne par expérience dans results/3_experiments/experiments_table.csv.
"""
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedGroupKFold

from outils import config, viz
from outils.display import print_part, print_section, print_table
from outils.models import dummy, random_forest, xgboost

PART_TITLE = "PARTIE 3 : EXPÉRIENCES"


# --- Données -------------------------------------------------------------------
def load_dataset():

    """Lit la table nettoyée par p2_clean.py."""
    if not config.CLEAN_PATH.exists():
        raise FileNotFoundError( #Erreur si la table n'est pas trouvée
            f"Table nettoyée introuvable : {config.CLEAN_PATH.relative_to(config.ROOT)}. "
            "Lance d'abord la partie 2 : uv run python src/p2_clean.py"
        )
    return pd.read_csv(config.CLEAN_PATH)


def make_split(df, features):
    """Partition train/test identique pour toutes les expériences (graine fixe),
    groupée par artiste et stratifiée sur 50 groupes de danceability.
    Renvoie X_train, X_test, y_train, y_test et les artistes du train (pour la CV)."""
    # Groupée : tous les morceaux d'un artiste vont du même côté. Le test ne contient
    # donc que des artistes jamais vus à l'entraînement : le modèle ne peut pas
    # "reconnaître" un artiste et redonner sa danceability habituelle.
    artists = df[config.GROUP_COLUMN]
    # Stratifiée : le test garde la même répartition de danceability que le train
    bins = pd.qcut(df[config.TARGET], q=config.N_BINS, labels=False, duplicates="drop")

    # On découpe en 5 parts (1 / TEST_SIZE) d'artistes différents et on garde la 1re comme test
    splitter = StratifiedGroupKFold(n_splits=round(1 / config.TEST_SIZE), shuffle=True, random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, bins, groups=artists))
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    return train[features], test[features], train[config.TARGET], test[config.TARGET], train[config.GROUP_COLUMN]


# --- Évaluation ----------------------------------------------------------------
def evaluate_models(df, numeric, categorical, models):
    """Règle chaque modèle par validation croisée sur le train, puis le mesure sur le test.
    Renvoie :
      - summary : une ligne par modèle, triée du meilleur au moins bon (RMSE en CV)
      - predictions : une ligne par morceau du test (track_id, vraie valeur, une colonne par modèle)"""
    features = categorical + numeric #Ensemble des features
    X_train, X_test, y_train, y_test, artists_train = make_split(df, features)
    print(f"Train : {len(X_train)} morceaux, test : {len(X_test)} morceaux")
    print(f"Artistes : {artists_train.nunique()} dans le train, {df.loc[X_test.index, config.GROUP_COLUMN].nunique()} dans le test, aucun en commun")
    print(f"Variables : {features}")

    # Les mêmes 5 plis pour tous les modèles, groupés par artiste comme le test
    # (shuffle pour mélanger les artistes avant le découpage)
    cross_validation = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    rows = [] #Pour contenir les résultats globaux du modèle
    predictions = pd.DataFrame({"track_id": df.loc[X_test.index, "track_id"], "y_true": y_test}) 
    #Crée un dataframe avec les track_id du test et les valeurs vraies du test

    #PArcoure les clés du dictionnaire
    for model_name in models:

        pipeline, grid = models[model_name]

        # Tire N_ITER combinaisons au hasard dans les plages, les évalue en CV, puis réentraîne
        # la meilleure sur tout le train. random_state : mêmes tirages à chaque relance.
        # Il maximise l'opposé de la RMSE (donc minimise la RMSE) et n_jobs=-1 signifie que tous les coeurs du pc sont utilisés
        search = RandomizedSearchCV(pipeline, param_distributions=grid, n_iter=config.N_ITER, cv=cross_validation,
                                    scoring="neg_root_mean_squared_error", random_state=config.RANDOM_STATE, n_jobs=-1)
        search.fit(X_train, y_train, groups=artists_train) #LAnce l'entrainement du modèle (groups : plis par artiste)

        # RMSE des 5 plis pour la meilleure combinaison (scikit-learn les donne en négatif)
        best = search.best_index_
        fold_rmse = []

        for i in range(config.CV_FOLDS):
            split_name = f"split{i}_test_score"
            score = search.cv_results_[split_name][best]# Récupère le score de la meilleure combinaison
            rmse = -score # Transforme le score négatif en RMSE positif
            fold_rmse.append(rmse)

        # Prédictions sur le test du meilleur modèle
        y_pred = search.predict(X_test)

        rows.append({
            "model": model_name,
            "cv_rmse_mean": np.mean(fold_rmse), #Moyenne des plis 
            "cv_rmse_std": np.std(fold_rmse, ddof=1), #Calcule l'écart type
            "test_rmse": root_mean_squared_error(y_test, y_pred),
            "test_mae": mean_absolute_error(y_test, y_pred),
            "test_r2": r2_score(y_test, y_pred),
            # .item() : nombres numpy -> nombres Python (sinon le JSON ne peut pas les écrire)
            "best_params": {key: (value.item() if hasattr(value, "item") else value) for key, value in search.best_params_.items()},
        })

        predictions[model_name] = y_pred
        print(f"{model_name} : réglé et évalué")

    summary = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    return summary, predictions


# --- Sauvegarde ----------------------------------------------------------------
def update_experiments_table(row):
    """Une ligne par expérience dans experiments_table.csv (remplacée si on relance)."""
    path = config.EXPERIMENTS_TABLE_PATH
    new_line = pd.DataFrame([row])

    if not path.exists():
        new_line.to_csv(path, index=False)
        return

    experiments_table = pd.read_csv(path)
    is_same_experiment = experiments_table["experiment"] == row["experiment"]
    experiments_table = experiments_table[~is_same_experiment] #Retire les lignes avec la même expérience. Attention pas donner 2 fois le même nom à 2 expériences
    experiments_table = pd.concat([experiments_table, new_line], ignore_index=True) #Rajoute la nouvelle ligne
    experiments_table.to_csv(path, index=False) #Écrase le fichier d'origine


def save_experiment(name, feature_set, summary, predictions):
    """Enregistre les résultats d'une expérience dans results/3_experiments/<nom>/."""
    out_dir = config.EXPERIMENTS_DIR / name #Lien du dossier de l'expérience

    if out_dir.exists():
        shutil.rmtree(out_dir)  #On supprime le dossier entièrement avec tout son contenu
    out_dir.mkdir(parents=True)

    best = summary.loc[0]  # meilleur modèle : 1re ligne, classé dans l'ordre des cv_rmse_mean
    features = feature_set["categorical"] + feature_set["numeric"]
    date = datetime.now().strftime("%Y-%m-%d %H:%M")

    summary.to_csv(out_dir / "models_summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    run_info = {
        "experiment": name,
        "date": date,
        "numeric": feature_set["numeric"],
        "categorical": feature_set["categorical"],
        "models": list(summary["model"]),  # du meilleur au moins bon
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "cv_folds": config.CV_FOLDS,
        "group_column": config.GROUP_COLUMN,
        "n_iter": config.N_ITER,
        "n_test": len(predictions),
        "selected_on": "cv_rmse_mean",
        "best_model": best["model"],
        "best_params": best["best_params"],
    }

    # indent=2 : un champ par ligne ; ensure_ascii=False : accents écrits tels quels
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False) #Écriture du dictionnaire dans le fichier run_info.json

    fig_dir = out_dir / "figures"
    viz.plot_model_comparison(summary, fig_dir)
    viz.plot_best_model_diagnostics(predictions, best["model"], fig_dir)

    update_experiments_table({
        "experiment": name,
        "date": date,
        "n_features": len(features),
        "best_model": best["model"],
        "cv_rmse_mean": round(best["cv_rmse_mean"], 4),
        "cv_rmse_std": round(best["cv_rmse_std"], 4),
        "test_rmse": round(best["test_rmse"], 4),
        "test_r2": round(best["test_r2"], 4),
    })
    print(f"Résultats -> {out_dir.relative_to(config.ROOT)}")


# Appel par un fichier extérieur
def run_experiment(name):
    """Lance une expérience de config.FEATURE_SETS et affiche ses résultats."""
    feature_set = config.FEATURE_SETS[name]
    numeric, categorical = feature_set["numeric"], feature_set["categorical"]

    # Modèles entraînés : {nom affiché: (pipeline, grille)}
    if name == "baseline":
        # Baseline : on compare les 3 modèles
        models = {
            "Dummy (moyenne)": dummy(numeric, categorical),
            "Random Forest": random_forest(numeric, categorical),
            "XGBoost": xgboost(numeric, categorical),
        }
    else:
        # Enrichissement : seulement XGBoost (meilleur en CV sur la baseline), comparé ensuite à la baseline
        models = {
            "XGBoost": xgboost(numeric, categorical),
        }

    df = load_dataset()
    summary, predictions = evaluate_models(df, numeric, categorical, models)

    print_table(summary.drop(columns="best_params"),
                f"Résultats de l'expérience '{name}' (triés sur la RMSE en CV)", decimals=4)
    # Le meilleur modèle est choisi sur la CV, jamais sur le test
    print(f"Meilleur modèle (RMSE en CV) : {summary.loc[0, 'model']}")
    print(f"Hyperparamètres : {summary.loc[0, 'best_params']}")
    save_experiment(name, feature_set, summary, predictions)


def run_all_experiments():
    """Toutes les expériences de config.FEATURE_SETS, dans l'ordre (la baseline en premier)."""
    for name in config.FEATURE_SETS:
        print_section(f"Expérience : {name}")
        run_experiment(name)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    run_all_experiments()
