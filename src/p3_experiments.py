"""Partie 3 : expériences (comparaison de modèles sur un jeu de variables).

Besoins : la table nettoyée data/clean_data/clean_dataset_spotify.csv, produite par p2_clean.py.

Protocole, le même pour toutes les expériences :
  - partition train / test (80 % / 20 %) fixée par la graine, stratifiée sur la danceability ;
  - sur le train, validation croisée en 5 plis pour régler les hyperparamètres de chaque modèle ;
  - le meilleur modèle est choisi sur la RMSE moyenne en CV, jamais sur le test ;
  - le test ne sert qu'à mesurer l'erreur finale (RMSE, MAE, R²).

Modèles (outils/models.py) : Dummy (moyenne), Random Forest, XGBoost.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from outils import config
from outils.display import print_part, print_table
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
    stratifiée sur 50 groupes de danceability."""
    # Le split est stratifié pour que le test soit représentatif
    # (test avec la même répartition de danceability que le train)
    groups = pd.qcut(df[config.TARGET], q=config.N_BINS, labels=False, duplicates="drop")

    return train_test_split(df[features], df[config.TARGET], test_size=config.TEST_SIZE, stratify=groups, random_state=config.RANDOM_STATE)


# --- Évaluation ----------------------------------------------------------------
def evaluate_models(df, numeric, categorical, models):
    """Règle chaque modèle par validation croisée sur le train, puis le mesure sur le test.
    Renvoie une ligne par modèle, triée du meilleur au moins bon (RMSE en CV)."""
    features = categorical + numeric #Ensemble des features
    X_train, X_test, y_train, y_test = make_split(df, features)
    print(f"Train : {len(X_train)} morceaux, test : {len(X_test)} morceaux")
    print(f"Variables : {features}")

    # Les mêmes 5 plis pour tous les modèles (shuffle pour mélanger les lignes avant le découpage)
    cross_validation = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    rows = []
    #PArcoure les clés du dictionnaire
    for model_name in models:

        pipeline, grid = models[model_name]

        # Essaie chaque combinaison de la grille en CV, puis réentraîne la meilleure sur tout le train
        # Il essaye de maximiser le maximiser l'inverse dela RMSE et njobs -1 signifie que tous les coeurs du pc sont utilisés 
        search = GridSearchCV(pipeline, param_grid=grid, cv=cross_validation, scoring="neg_root_mean_squared_error", n_jobs=-1)
        search.fit(X_train, y_train) #LAnce l'entrainement du modèle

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
            "best_params": search.best_params_,
        })
        print(f"{model_name} : réglé et évalué")

    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)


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
        # Enrichissement : seulement XGBoost (meilleur en CV sur la baseline), nouvelle baseline
        models = {
            "XGBoost": xgboost(numeric, categorical),
        }

    df = load_dataset()
    summary = evaluate_models(df, numeric, categorical, models)

    print_table(summary.drop(columns="best_params"),
                f"Résultats de l'expérience '{name}' (triés sur la RMSE en CV)", decimals=4)
    # Le meilleur modèle est choisi sur la CV, jamais sur le test
    print(f"Meilleur modèle (RMSE en CV) : {summary.loc[0, 'model']}")
    print(f"Hyperparamètres : {summary.loc[0, 'best_params']}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    run_experiment("baseline")
