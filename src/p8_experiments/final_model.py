"""Partie 8 (étape 5) : les prédictions finales sur le test.

Lancement : uv run python src/p8_experiments/final_model.py   (environ 1 min)

Le meilleur modèle a été choisi en validation croisée par les scripts précédents : la baseline, les 10 variables
des paroles, Doc2Vec (6 colonnes) et DeepWalk (25 colonnes). Ici, rien n'est choisi : on l'entraîne sur tout le
train, puis on prédit la danceability des chansons du test. La baseline est ajoutée pour comparer.

Sorties dans results/8_experiments/final_model/ :
  predictions.csv   une ligne par chanson du test : la vraie danceability, les deux prédictions et l'erreur
  scores.csv        la RMSE, la MAE et le R² des deux modèles sur le test (+ image)
  figures/          best_model_diagnostics : les prédictions comparées aux vraies valeurs
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.evaluation import make_pairs, train_and_predict  # noqa: E402
from outils.files import save_table  # noqa: E402
from p8_experiments.baseline_vs_graph import DOC2VEC_SIZE, MODELS, load_graph_data  # noqa: E402
from p8_experiments.baseline_vs_texts import add_doc2vec  # noqa: E402

PART_TITLE = "PARTIE 8 : MODÈLE FINAL"
OUT_DIR = config.EXPERIMENTS_DIR / "final_model"
DEEPWALK = "DeepWalk (25 colonnes)"   # la taille choisie par baseline_vs_graph.py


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
        predictions[name] = train_and_predict(train, test, features)
        errors = (predictions["y_true"], predictions[name])
        scores.append({"modèle": name, "RMSE": root_mean_squared_error(*errors),
                       "MAE": mean_absolute_error(*errors), "R²": r2_score(*errors)})
    predictions["erreur"] = predictions["y_true"] - predictions["modèle final"]   # positive : plus dansant que prédit

    predictions.to_csv(OUT_DIR / "predictions.csv", index=False)
    print(f"{len(predictions)} chansons prédites : predictions.csv")
    save_table(pd.DataFrame(scores), "Le modèle final sur le test", OUT_DIR, "scores", decimals=4)
    viz.plot_best_model_diagnostics(predictions, "modèle final", OUT_DIR / "figures")
