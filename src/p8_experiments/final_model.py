"""Partie 8 (étape 5) : les prédictions finales sur le test.

Lancement : uv run python src/p8_experiments/final_model.py   (environ 3 min)

Le meilleur modèle a été choisi en validation croisée par les scripts précédents : la baseline, les 10 variables
des paroles, Doc2Vec (6 colonnes) et DeepWalk (25 colonnes). Ici, rien n'est choisi : on l'entraîne sur tout le
train, puis on prédit la danceability des chansons du test. La baseline est ajoutée pour comparer.

Le script regarde aussi quelles variables comptent le plus. C'est XGBoost qui le calcule : à chaque question posée
par ses arbres (« le débit dépasse-t-il 90 ? »), il note de combien l'erreur baisse. L'importance d'une variable
est sa part dans toutes ces baisses.

Sorties dans results/8_experiments/final_model/ :
  predictions.csv   une ligne par chanson du test : la vraie danceability, les deux prédictions et l'erreur
  scores.csv        la RMSE, la MAE et le R² des deux modèles sur le test (+ image)
  error_by_level.csv   la MAE des deux modèles selon la danceability de la chanson (+ image)
  importance.csv    l'importance de chaque variable dans le modèle final, en % (+ image)
  figures/          best_model_diagnostics : les prédictions comparées aux vraies valeurs
                    variable_importance : les variables, de la plus importante à la moins importante
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.evaluation import make_pairs, train_model  # noqa: E402
from outils.files import save_table  # noqa: E402
from p8_experiments.baseline_vs_graph import DOC2VEC_SIZE, MODELS, load_graph_data  # noqa: E402
from p8_experiments.baseline_vs_texts import add_doc2vec  # noqa: E402

PART_TITLE = "PARTIE 8 : MODÈLE FINAL"
OUT_DIR = config.EXPERIMENTS_DIR / "final_model"
DEEPWALK = "DeepWalk (25 colonnes)"   # la taille choisie par baseline_vs_graph.py

LEVELS = [0, 0.3, 0.5, 0.7, 1]   # niveaux de danceability : jusqu'à 0,3, de 0,3 à 0,5, de 0,5 à 0,7, plus de 0,7

# Nom affiché -> (source, début du nom des colonnes). Le genre a une colonne par genre, et un vecteur en a
# plusieurs : leurs importances sont additionnées
VARIABLES = {
    "Genre Spotify": ("Baseline", "track_genre"),
    "Durée": ("Baseline", "duration_ms"),
    "Contenu explicite": ("Baseline", "explicit"),
    "Nombre de mots": ("Paroles", "n_words"),
    "Débit (mots par minute)": ("Paroles", "words_per_minute"),
    "Diversité lexicale": ("Paroles", "lexical_diversity"),
    "Part de lignes répétées": ("Paroles", "repeated_line_ratio"),
    "Sentiment global": ("Paroles", "sentiment_compound"),
    "Sentiment positif": ("Paroles", "sentiment_pos"),
    "Sentiment négatif": ("Paroles", "sentiment_neg"),
    "Début du chant": ("Paroles", "intro_s"),
    "Part du morceau chantée": ("Paroles", "vocal_coverage"),
    "Instrumental": ("Paroles", "is_instrumental"),
    "Doc2Vec (6 colonnes)": ("Paroles", "doc2vec"),
    "DeepWalk (25 colonnes)": ("Graphe", "deepwalk25"),
}


def variable_importance(model):
    """L'importance de chaque variable, calculée par XGBoost pendant l'entraînement. Le total fait 100 %."""
    xgboost = model["model"]
    xgboost.importance_type = "total_gain"   # le total des baisses, et non leur moyenne : on peut les additionner
    columns = [column.split("__")[1] for column in model["pre"].get_feature_names_out()]   # sans « num__ » ni « cat__ »
    importance = pd.Series(xgboost.feature_importances_, index=columns) * 100

    rows = []
    for name, (source, start) in VARIABLES.items():
        rows.append({"variable": name, "source": source,
                     "importance (%)": importance[importance.index.str.startswith(start)].sum()})
    return pd.DataFrame(rows).sort_values("importance (%)", ascending=False)


def error_by_level(predictions):
    """L'erreur moyenne (MAE) des deux modèles selon la vraie danceability : où le modèle final progresse-t-il ?"""
    rows = []
    for level, songs in predictions.groupby(pd.cut(predictions["y_true"], LEVELS)):
        baseline = mean_absolute_error(songs["y_true"], songs["baseline"])
        final = mean_absolute_error(songs["y_true"], songs["modèle final"])
        rows.append({"danceability": f"de {level.left} à {level.right}", "chansons": len(songs), "MAE baseline": baseline,
                     "MAE modèle final": final, "baisse de la MAE (%)": (baseline - final) / baseline * 100})
    return pd.DataFrame(rows)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, graphs = load_graph_data()

    # Le dernier couple de make_pairs() : tout le train, et le test
    train, test, _ = add_doc2vec(*make_pairs(df)[-1], DOC2VEC_SIZE)
    models = {"baseline": [], "modèle final": MODELS["+ textes"] + graphs[DEEPWALK]}

    print_section("Prédictions sur le test")
    predictions = test[["track_id", "track_name", "main_artist", "track_genre"]].copy()
    predictions["y_true"] = test[config.TARGET]
    scores = []
    for name, features in models.items():
        model, columns = train_model(train, features)   # le modèle final passe en dernier : il sert encore plus bas
        predictions[name] = model.predict(test[columns])
        errors = (predictions["y_true"], predictions[name])
        scores.append({"modèle": name, "RMSE": root_mean_squared_error(*errors),
                       "MAE": mean_absolute_error(*errors), "R²": r2_score(*errors)})
    predictions["erreur"] = predictions["y_true"] - predictions["modèle final"]   # positive : plus dansant que prédit

    predictions.to_csv(OUT_DIR / "predictions.csv", index=False)
    print(f"{len(predictions)} chansons prédites : predictions.csv")
    save_table(pd.DataFrame(scores), "Le modèle final sur le test", OUT_DIR, "scores", decimals=4)
    save_table(error_by_level(predictions), "L'erreur moyenne (MAE) selon la danceability de la chanson", OUT_DIR, "error_by_level", decimals=3)
    viz.plot_best_model_diagnostics(predictions, "modèle final", OUT_DIR / "figures")

    print_section("Quelles variables comptent le plus ?")
    importance = variable_importance(model)
    save_table(importance, "Importance des variables du modèle final", OUT_DIR, "importance", decimals=1)
    viz.plot_importance(importance, OUT_DIR / "figures")
