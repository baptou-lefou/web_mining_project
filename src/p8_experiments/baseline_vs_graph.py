"""Partie 8 : ce que le graphe des artistes apporte au modèle.

Lancement : uv run python src/p8_experiments/baseline_vs_graph.py   (environ 7 min)
Besoins :
  - la baseline déjà lancée (p8_experiments/baseline.py), pour ses hyperparamètres ;
  - les 10 variables et les lemmes des paroles (parties 5 et 6) ;
  - les cinq mesures et les vecteurs DeepWalk de data/7_link_analysis/ (partie 7).

Le principe : chaque groupe de variables du graphe est essayé à part, puis tous ensemble :
  - centralités : degree, closeness et betweenness. La notoriété d'un artiste aide-t-elle ?
  - clustering : ses voisins se ressemblent-ils entre eux ?
  - communautés et DeepWalk : de quels artistes est-il proche ?
On les ajoute :
  - à la baseline : qu'apporte le graphe tout seul ?
  - à la baseline + textes, le meilleur modèle de baseline_vs_texts.py : ajoute-t-il encore quelque chose ?

Étapes :
  1. load_graph_data() : la table commune, les lemmes, les cinq mesures et DeepWalk ;
  2. evaluate() : mesure chaque version du graphe, sur chaque pli ;
  3. on garde la meilleure taille de DeepWalk ;
  4. build_table() : le tableau des modèles (deux départs x six versions du graphe).
Le test ne sert pas ici : il est réservé à la baseline et au modèle final.

Protocole : celui de baseline.py. XGBoost avec les hyperparamètres de la baseline (aucune recherche),
mêmes morceaux d'entraînement, mêmes 5 plis groupés par artiste.

Pas de fuite : le graphe vient de ListenBrainz et n'utilise jamais la danceability. Seul Doc2Vec apprend sur
les chansons : il est réappris à chaque fois, sur les morceaux d'entraînement seulement.

Sorties dans results/8_experiments/baseline_vs_graph/ :
  fold_scores.csv   les scores de chaque modèle sur chaque pli
  versions.csv      toutes les tailles de DeepWalk (+ image)
  summary.csv       les six versions du graphe (+ image)
  figures/          graph_rmse (les modèles de summary) et deepwalk_sizes (le choix de la taille)
interpretation.md (même dossier) est écrit à la main à partir de ces tableaux : à relire si on relance.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config, viz  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.evaluation import FOLDS, fit_and_score, load_table, make_pairs  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402
from p7_link_analysis.deepwalk import SIZES  # noqa: E402
from p8_experiments.baseline_vs_texts import add_doc2vec  # noqa: E402

PART_TITLE = "PARTIE 8 : BASELINE + GRAPHE"
OUT_DIR = config.EXPERIMENTS_DIR / "baseline_vs_graph"

# Les deux modèles de départ : leur nom -> les variables ajoutées à la baseline
DOC2VEC_SIZE = 6   # la taille choisie par baseline_vs_texts.py
MODELS = {
    "baseline": [],
    "+ textes": config.LYRICS_FEATURES + [f"doc2vec_{i}" for i in range(DOC2VEC_SIZE)],
}
FINAL_MODEL = "+ textes"   # la taille de DeepWalk est choisie sur ce modèle, comme celle de Doc2Vec


# --- 1. Les données ----------------------------------------------------------------
def load_graph_data():
    """La table commune, et le nom des colonnes de chaque version du graphe."""
    for path, script in [(config.LYRICS_LEMMAS_PATH, "p6_text_mining/lyrics_preprocessing.py"),
                         (config.ARTIST_MEASURES_PATH, "p7_link_analysis/graph_measures.py"),
                         (config.DEEPWALK_PATH, "p7_link_analysis/deepwalk.py")]:
        check_file(path, script)

    # Le numéro d'une communauté n'est pas une quantité : il devient une colonne 0/1 par communauté
    measures = pd.read_csv(config.ARTIST_MEASURES_PATH)
    measures = pd.get_dummies(measures, columns=["community"], dtype=int)
    deepwalk = pd.read_parquet(config.DEEPWALK_PATH)

    # Toutes les chansons d'un artiste reçoivent les mêmes valeurs. Un artiste sans lien a des cases vides
    df = load_table().merge(pd.read_parquet(config.LYRICS_LEMMAS_PATH), on="track_id", how="left", validate="one_to_one")
    df = df.merge(measures, on="artist_mbid", how="left").merge(deepwalk, on="artist_mbid", how="left")

    graphs = {
        "sans graphe": [],
        "centralités": ["degree", "closeness", "betweenness"],
        "clustering": ["clustering"],
        "communautés": [column for column in measures.columns if column.startswith("community_")],
    }
    for size in SIZES:
        graphs[f"DeepWalk ({size} colonnes)"] = [f"deepwalk{size}_{i}" for i in range(size)]
    return df, graphs


# --- 2. Évaluation -----------------------------------------------------------------
def evaluate(graphs, pairs):
    """Mesure chaque version du graphe, avec chaque modèle de départ, sur chaque couple de `pairs`."""
    tasks = [(graph, model, fold) for graph in graphs for model in MODELS for fold in pairs]
    results = Parallel(n_jobs=6)(   # 6 calculs à la fois
        delayed(fit_and_score)(*pairs[fold], MODELS[model] + graphs[graph]) for graph, model, fold in tasks)
    return pd.DataFrame([{"graph": graph, "model": model, "fold": fold, **scores}
                         for (graph, model, fold), scores in zip(tasks, results)])


def cv_rmse(scores, graphs):
    """La RMSE moyenne des 5 plis : une ligne par version du graphe, une colonne par modèle."""
    return scores.pivot_table(index="graph", columns="model", values="rmse").loc[list(graphs)]


# --- 3. Les tableaux ---------------------------------------------------------------
def count_variables(columns):
    """Le nombre de variables. La communauté compte pour une seule, même si elle donne 15 colonnes 0/1."""
    return len({"community" if column.startswith("community_") else column for column in columns})


def build_table(scores, graphs):
    """Une ligne par version du graphe. « écart-type » = de combien la RMSE change d'un pli à l'autre.
    « plis gagnés » = sur combien des 5 plis l'erreur est plus petite que « sans graphe »."""
    table = pd.DataFrame({"variables": [count_variables(columns) for columns in graphs.values()]},
                         index=pd.Index(graphs, name="graphe ajouté"))
    for model in MODELS:
        folds = scores[scores["model"] == model].pivot(index="graph", columns="fold", values="rmse")
        table[f"{model} : RMSE CV"] = folds.mean(axis=1)
        table[f"{model} : écart-type"] = folds.std(axis=1)
        table[f"{model} : plis gagnés"] = (folds < folds.loc["sans graphe"]).sum(axis=1).astype(str) + " sur 5"
        table.loc["sans graphe", f"{model} : plis gagnés"] = "–"   # rien à comparer : c'est la référence
    return table.reset_index()


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, graphs = load_graph_data()

    print_section("Doc2Vec, réappris sur chaque pli")
    pairs = Parallel(n_jobs=5)(delayed(add_doc2vec)(*pair, DOC2VEC_SIZE) for pair in make_pairs(df)[:5])   # sans le test
    folds = {fold: (train, evaluated) for fold, (train, evaluated, _) in zip(FOLDS, pairs)}

    print_section("Les versions du graphe")
    scores = evaluate(graphs, folds)
    save_table(build_table(scores, graphs), "Toutes les versions essayées (RMSE : plus bas = mieux)",
               OUT_DIR, "versions", decimals=4)

    # La meilleure taille de DeepWalk
    sizes = cv_rmse(scores, [graph for graph in graphs if graph.startswith("DeepWalk")])
    best = sizes[FINAL_MODEL].idxmin()
    print(f"Taille gardée : {best}")

    # Les versions gardées pour le tableau final, puis toutes leurs colonnes ensemble
    final = {graph: graphs[graph] for graph in ["sans graphe", "centralités", "clustering", "communautés", best]}
    together = {"tout le graphe": sum(final.values(), [])}
    final.update(together)

    print_section("Tout le graphe ensemble")
    scores = pd.concat([scores, evaluate(together, folds)], ignore_index=True)
    scores.to_csv(OUT_DIR / "fold_scores.csv", index=False)
    summary = build_table(scores, final)
    save_table(summary, "Ce que le graphe apporte (RMSE : plus bas = mieux)", OUT_DIR, "summary", decimals=4, row_height=1.8)

    panels = {"baseline": "Baseline", "+ textes": "Baseline + textes (10 variables et Doc2Vec)"}
    viz.plot_texts_rmse(summary, OUT_DIR / "figures", "graph_rmse.png", panels)
    viz.plot_versions(sizes, cv_rmse(scores, ["sans graphe"]), best, "DeepWalk", "deepwalk_sizes.png",
                      OUT_DIR / "figures", panels=panels, kind="graphe")
