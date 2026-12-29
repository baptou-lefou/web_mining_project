"""Partie 8 : la baseline, le modèle de départ (seulement les métadonnées du morceau).

Lancement : uv run python src/p8_experiments/baseline.py   (environ 5 minutes)
Besoins : la table commune data/4_common_dataset/common_dataset.csv (morceaux présents dans toutes les
sources, avec leur découpage train / test), produite par p4_common_dataset/common_dataset.py.

Protocole, le même pour toutes les expériences :
  - partition train / test (80 % / 20 %) lue dans la table commune : groupée par artiste (un artiste
    est soit dans le train, soit dans le test) et stratifiée sur la danceability ;
  - sur le train, validation croisée en 5 plis, groupée par artiste elle aussi, pour régler les
    hyperparamètres de chaque modèle par recherche aléatoire (N_ITER combinaisons tirées dans
    les plages de outils/models.py) ;
  - les modèles sont comparés en CV (RMSE, MAE, R²), et le meilleur est choisi sur la RMSE ;
  - le test ne sert qu'à mesurer le modèle choisi.

Modèles (outils/models.py) : Dummy (moyenne), Random Forest, XGBoost.

Sorties dans results/8_experiments/baseline/ (le dossier est écrasé à chaque relance) :
  models_summary.csv  une ligne par modèle (scores en CV, meilleurs hyperparamètres)
  test_scores.csv     les scores du meilleur modèle sur le test
  predictions.csv     les prédictions du meilleur modèle sur le test
  run_info.json       ce que l'expérience a utilisé (variables, graine, date...) et le
                      meilleur modèle (choisi sur la RMSE en CV) avec ses hyperparamètres.
                      Les autres expériences relisent ces hyperparamètres
  figures/            comparaison des modèles, diagnostic du meilleur modèle
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_table  # noqa: E402
from outils.files import check_file  # noqa: E402
from outils.models import dummy, random_forest, xgboost  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE"

# Les trois mesures, et leur nom dans scikit-learn (« neg » : l'erreur y est donnée en négatif)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


# --- Évaluation ----------------------------------------------------------------
def evaluate_models(df, models):
    """Règle chaque modèle par validation croisée sur le train, puis mesure le meilleur sur le test.
    Renvoie :
      - summary : une ligne par modèle, triée du meilleur au moins bon (RMSE en CV)
      - test_scores : les scores du meilleur modèle sur le test
      - predictions : une ligne par morceau du test (track_id, vraie valeur, prédiction du meilleur modèle)"""
    features = config.BASELINE_CATEGORICAL + config.BASELINE_NUMERIC #Ensemble des features

    # Le découpage train / test est fait une seule fois, par p4_common_dataset/common_dataset.py : on le relit
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    X_train, y_train, artists_train = train[features], train[config.TARGET], train[config.GROUP_COLUMN]
    X_test, y_test = test[features], test[config.TARGET]
    print(f"Train : {len(train)} morceaux, test : {len(test)} morceaux")
    print(f"Artistes : {artists_train.nunique()} dans le train, {test[config.GROUP_COLUMN].nunique()} dans le test, aucun en commun")
    print(f"Variables : {features}")

    # Les mêmes 5 plis pour tous les modèles, groupés par artiste comme le test
    # (shuffle pour mélanger les artistes avant le découpage)
    cross_validation = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    rows = [] #Pour contenir les résultats globaux du modèle
    searches = {} #Pour garder chaque modèle réglé

    #PArcoure les clés du dictionnaire
    for model_name in models:

        pipeline, grid = models[model_name]

        # Tire N_ITER combinaisons au hasard dans les plages, les évalue en CV, puis réentraîne
        # la meilleure sur tout le train. random_state : mêmes tirages à chaque relance.
        # refit="rmse" : la meilleure combinaison est celle qui a la plus petite RMSE. Et n_jobs=-1 signifie que tous les coeurs du pc sont utilisés
        search = RandomizedSearchCV(pipeline, param_distributions=grid, n_iter=config.N_ITER, cv=cross_validation,
                                    scoring=SCORING, refit="rmse", random_state=config.RANDOM_STATE, n_jobs=-1)
        search.fit(X_train, y_train, groups=artists_train) #LAnce l'entrainement du modèle (groups : plis par artiste)

        # RMSE des 5 plis pour la meilleure combinaison (scikit-learn les donne en négatif). Dans ces noms,
        # « test » veut dire le pli évalué, et non notre jeu de test
        best = search.best_index_
        fold_rmse = []

        for i in range(config.CV_FOLDS):
            split_name = f"split{i}_test_rmse"
            score = search.cv_results_[split_name][best]# Récupère le score de la meilleure combinaison
            rmse = -score # Transforme le score négatif en RMSE positif
            fold_rmse.append(rmse)

        rows.append({
            "model": model_name,
            "cv_rmse_mean": np.mean(fold_rmse), #Moyenne des plis 
            "cv_rmse_std": np.std(fold_rmse, ddof=1), #Calcule l'écart type
            "cv_mae_mean": -search.cv_results_["mean_test_mae"][best],
            "cv_r2_mean": search.cv_results_["mean_test_r2"][best],
            # .item() : nombres numpy -> nombres Python (sinon le JSON ne peut pas les écrire)
            "best_params": {key: (value.item() if hasattr(value, "item") else value) for key, value in search.best_params_.items()},
        })

        searches[model_name] = search
        print(f"{model_name} : réglé et évalué")

    summary = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)

    # Le test : seulement pour le meilleur modèle, déjà choisi sur la CV
    best_name = summary.loc[0, "model"]
    y_pred = searches[best_name].predict(X_test)
    test_scores = pd.DataFrame([{"modèle": best_name, "RMSE": root_mean_squared_error(y_test, y_pred),
                                 "MAE": mean_absolute_error(y_test, y_pred), "R²": r2_score(y_test, y_pred)}])
    #Crée un dataframe avec les track_id du test, les valeurs vraies du test et les prédictions
    predictions = pd.DataFrame({"track_id": test["track_id"], "y_true": y_test, best_name: y_pred})
    return summary, test_scores, predictions


# --- Sauvegarde ----------------------------------------------------------------
def save_results(summary, test_scores, predictions):
    """Enregistre les résultats dans results/8_experiments/baseline/."""
    out_dir = config.BASELINE_DIR #Lien du dossier de l'expérience

    if out_dir.exists():
        shutil.rmtree(out_dir)  #On supprime le dossier entièrement avec tout son contenu
    out_dir.mkdir(parents=True)

    best = summary.loc[0]  # meilleur modèle : 1re ligne, classé dans l'ordre des cv_rmse_mean

    summary.to_csv(out_dir / "models_summary.csv", index=False)
    test_scores.to_csv(out_dir / "test_scores.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    run_info = {
        "experiment": "baseline",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "numeric": config.BASELINE_NUMERIC,
        "categorical": config.BASELINE_CATEGORICAL,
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
    print(f"Résultats -> {out_dir.relative_to(config.ROOT)}")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py") #Erreur si la table n'est pas trouvée
    df = pd.read_csv(config.COMMON_PATH)

    # On compare 3 modèles : {nom affiché: (pipeline, grille)}
    numeric, categorical = config.BASELINE_NUMERIC, config.BASELINE_CATEGORICAL
    models = {
        "Dummy (moyenne)": dummy(numeric, categorical),
        "Random Forest": random_forest(numeric, categorical),
        "XGBoost": xgboost(numeric, categorical),
    }
    summary, test_scores, predictions = evaluate_models(df, models)

    print_table(summary.drop(columns="best_params"), "Les 3 modèles en validation croisée (triés sur la RMSE)", decimals=4)
    # Le meilleur modèle est choisi sur la CV, jamais sur le test
    print(f"Meilleur modèle (RMSE en CV) : {summary.loc[0, 'model']}")
    print(f"Hyperparamètres : {summary.loc[0, 'best_params']}")
    print_table(test_scores.set_index("modèle"), "Le meilleur modèle sur le test", decimals=4)
    save_results(summary, test_scores, predictions)
