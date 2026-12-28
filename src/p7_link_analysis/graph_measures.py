"""Partie 7, script 2 sur 3 : cinq mesures par artiste, calculées sur le graphe.

Lancement : uv run python src/p7_link_analysis/graph_measures.py   (environ 5 minutes)
Besoin : le graphe (p7_link_analysis/artist_graph.py).

Étapes :
  1. compute_measures() : cinq mesures par artiste ;
  2. describe_graph() : la description du graphe, puis show_top_artists() : les 10 premiers de chaque mesure ;
  3. describe_communities() : les artistes, les genres et la danceability moyenne de chaque communauté.

Les mesures n'utilisent jamais la danceability : il n'y a donc aucune fuite. Elle n'est lue qu'à l'étape 3, pour
décrire les groupes, et seulement sur le train.

Sorties : data/7_link_analysis/artist_measures.csv (une ligne par artiste, pour XGBoost),
          results/7_link_analysis/ (graph_summary, top_artists et communities)
"""
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import save_table  # noqa: E402
from p7_link_analysis.artist_graph import load_graph, load_names  # noqa: E402

PART_TITLE = "PARTIE 7 : MESURES DU GRAPHE"


def compute_measures(graph):
    """Étape 1 : une ligne par artiste, une colonne par mesure. Renvoie aussi la modularité."""
    measures = pd.DataFrame({
        "in_degree": dict(graph.in_degree()),              # combien de liens reçoit-il ?
        "pagerank": nx.pagerank(graph),                    # ces liens viennent-ils d'artistes importants ?
        "betweenness": nx.betweenness_centrality(graph),   # est-il sur les plus courts chemins entre les autres ?
        "closeness": nx.closeness_centrality(graph),       # les autres arrivent-ils à lui en peu de pas ?
    })

    # Communautés (méthode de Louvain) : des groupes d'artistes très reliés entre eux. Le n° 1 est le plus grand
    communities = nx.community.louvain_communities(graph, seed=config.RANDOM_STATE)
    for number, artists in enumerate(sorted(communities, key=len, reverse=True), start=1):
        measures.loc[list(artists), "community"] = number
    measures["community"] = measures["community"].astype(int)

    modularity = nx.community.modularity(graph, communities)   # les groupes sont-ils bien séparés ?
    return measures.rename_axis("artist_mbid"), modularity


def describe_graph(graph, measures, modularity, songs):
    """Étape 2 : la carte d'identité du graphe."""
    without_links = songs[~songs["artist_mbid"].isin(measures.index)]
    # La distance = le plus petit nombre de flèches entre deux artistes, pour toutes les paires reliées par un chemin
    distances = [distance for _, reached in nx.all_pairs_shortest_path_length(graph)
                 for distance in reached.values() if distance > 0]
    summary = {
        "Artistes dans le graphe": graph.number_of_nodes(),
        "Artistes sans aucun lien": without_links["artist_mbid"].nunique(),
        "Chansons de ces artistes sans lien": len(without_links),
        "Flèches": graph.number_of_edges(),
        "Densité (part des flèches possibles)": nx.density(graph),
        "in_degree par artiste (médiane)": measures["in_degree"].median(),
        "Artistes avec un in_degree d'au moins 100": (measures["in_degree"] >= 100).sum(),
        "Distance moyenne (en flèches)": sum(distances) / len(distances),
        "Distance la plus longue (en flèches)": max(distances),
        "Communautés": measures["community"].nunique(),
        "Artistes dans la plus grande communauté": (measures["community"] == 1).sum(),
        "Modularité": modularity,
    }
    summary = pd.DataFrame({"mesure": summary.keys(), "valeur": pd.Series(summary.values(), dtype=object)})
    save_table(summary, "Le graphe des artistes", config.LINK_ANALYSIS_DIR, "graph_summary", decimals=4)


def show_top_artists(measures):
    """Étape 2, suite : les 10 premiers artistes de chaque mesure, avec leur valeur."""
    names = load_names()
    table = pd.DataFrame({"rang": range(1, 11)})
    for measure in ["in_degree", "pagerank", "betweenness", "closeness"]:
        top = measures[measure].nlargest(10)
        table[measure] = names[top.index].values
        table[f"{measure} : valeur"] = top.values
    save_table(table, "Les 10 premiers artistes de chaque mesure", config.LINK_ANALYSIS_DIR, "top_artists", decimals=4)


def describe_communities(measures, songs):
    """Étape 3 : une ligne par communauté. Rien d'ici n'est donné à XGBoost."""
    songs = songs[songs["split"] == "train"].merge(measures.reset_index(), on="artist_mbid")
    names = load_names()

    rows = []
    for number, artists in measures.groupby("community"):
        train = songs[songs["community"] == number]
        rows.append({
            "communauté": number,
            "artistes": len(artists),
            "plus grands in_degree": ", ".join(names[artists["in_degree"].nlargest(3).index]),
            "genres les plus fréquents": ", ".join(train["track_genre"].value_counts().index[:3]),
            "danceability moyenne": train[config.TARGET].mean(),
        })
    save_table(pd.DataFrame(rows), "Les communautés d'artistes (danceability moyenne du train)",
               config.LINK_ANALYSIS_DIR, "communities", decimals=2)


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    print_section("Les cinq mesures")
    graph = load_graph()
    measures, modularity = compute_measures(graph)
    measures.to_csv(config.ARTIST_MEASURES_PATH)

    songs = pd.read_csv(config.COMMON_PATH, usecols=["artist_mbid", "track_genre", config.TARGET, "split"])
    describe_graph(graph, measures, modularity, songs)
    show_top_artists(measures)
    describe_communities(measures, songs)
