"""Partie 7, script 2 sur 3 : cinq mesures par artiste, calculées sur le graphe non orienté.

Lancement : uv run python src/p7_link_analysis/graph_measures.py   (environ 12 minutes)
Besoin : le graphe (p7_link_analysis/artist_graph.py).

Étapes :
  1. compute_measures() : cinq mesures par artiste ;
  2. describe_graph() : la description du graphe entier ;
  3. show_top_artists() : les 10 premiers artistes de chaque centralité ;
  4. describe_communities() : les artistes, les genres et la danceability moyenne de chaque communauté ;
  5. add_communities_to_gephi() : la communauté de chaque artiste, pour les couleurs de l'image.

Les mesures n'utilisent jamais la danceability : il n'y a donc aucune fuite. Elle n'est lue qu'à l'étape 4, pour
décrire les groupes, et seulement sur le train.

Sorties : data/7_link_analysis/artist_measures.csv (une ligne par artiste, pour XGBoost),
          results/7_link_analysis/ (graph_summary, top_artists et communities),
          gephi/nodes.csv (une colonne Community en plus)
          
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


def compute_measures(graph):
    """Étape 1 : une ligne par artiste, une colonne par mesure. Renvoie aussi la modularité."""
    measures = pd.DataFrame({
        "degree": dict(graph.degree()),                    # à combien d'artistes est-il relié ?
        "closeness": nx.closeness_centrality(graph),       # est-il à peu de pas de tous les autres ?
        "betweenness": nx.betweenness_centrality(graph),   # est-il sur les plus courts chemins entre les autres ?
        "clustering": nx.clustering(graph),                # ses voisins sont-ils aussi reliés entre eux ?
    })

    #Communautés (méthode de Louvain) : des groupes d'artistes très reliés entre eux. Le n° 1 est le plus grand
    communities = nx.community.louvain_communities(graph, seed=config.RANDOM_STATE)
    for number, artists in enumerate(sorted(communities, key=len, reverse=True), start=1):
        measures.loc[list(artists), "community"] = number
    measures["community"] = measures["community"].astype(int)

    modularity = nx.community.modularity(graph, communities)   # les groupes sont-ils bien séparés ?
    return measures.rename_axis("artist_mbid"), modularity


def describe_graph(graph, measures, modularity, songs):
    """Étape 2 : la carte d'identité du graphe."""
    without_links = songs[~songs["artist_mbid"].isin(measures.index)]
    summary = {
        "Artistes dans le graphe": graph.number_of_nodes(),
        "Artistes sans aucun lien": without_links["artist_mbid"].nunique(),
        "Chansons de ces artistes sans lien": len(without_links),
        "Liens": graph.number_of_edges(),
        "Densité (part des liens possibles)": nx.density(graph),
        "Composantes connexes": nx.number_connected_components(graph),   # 1 = un chemin existe entre tous les artistes
        "Degree (médiane)": int(measures["degree"].median()),
        "Degree (maximum)": measures["degree"].max(),
        "Artistes avec au moins 100 liens": (measures["degree"] >= 100).sum(),
        "Distance moyenne entre deux artistes": nx.average_shortest_path_length(graph),
        "Diamètre (la plus longue distance)": nx.diameter(graph),
        "Clustering moyen": measures["clustering"].mean(),
        "Communautés": measures["community"].nunique(),
        "Artistes dans la plus grande communauté": (measures["community"] == 1).sum(),
        "Modularité": modularity,
    }
    summary = pd.DataFrame({"mesure": summary.keys(), "valeur": pd.Series(summary.values(), dtype=object)})
    save_table(summary, "Le graphe des artistes", config.LINK_ANALYSIS_DIR, "graph_summary", decimals=4)


def show_top_artists(measures):
    """Étape 3 : les 10 premiers artistes de chaque centralité, avec leur valeur."""
    names = load_names()
    table = pd.DataFrame({"rang": range(1, 11)})
    for measure in ["degree", "closeness", "betweenness"]:
        top = measures[measure].nlargest(10)
        table[measure] = names[top.index].values
        table[f"{measure} : valeur"] = top.values
    save_table(table, "Les 10 premiers artistes de chaque centralité", config.LINK_ANALYSIS_DIR, "top_artists", decimals=4)


def describe_communities(measures, songs):
    """Étape 4 : une ligne par communauté. Rien d'ici n'est donné à XGBoost."""
    songs = songs[songs["split"] == "train"].merge(measures.reset_index(), on="artist_mbid")
    names = load_names()

    rows = []
    for number, artists in measures.groupby("community"):
        train = songs[songs["community"] == number]
        rows.append({
            "communauté": number,
            "artistes": len(artists),
            "artistes les plus reliés": ", ".join(names[artists["degree"].nlargest(3).index]),
            "genres les plus fréquents": ", ".join(train["track_genre"].value_counts().index[:3]),
            "clustering moyen": artists["clustering"].mean(),
            "danceability moyenne": train[config.TARGET].mean(),
        })
    save_table(pd.DataFrame(rows), "Les communautés d'artistes (danceability moyenne du train)",
               config.LINK_ANALYSIS_DIR, "communities", decimals=2)


def add_communities_to_gephi(measures):
    """Étape 5 : ajoute la communauté de chaque artiste au fichier de Gephi, pour les couleurs de l'image.
    Gephi sait aussi chercher des communautés, mais il part d'un ordre au hasard : ses groupes seraient différents."""
    nodes = pd.read_csv(config.GEPHI_DIR / "nodes.csv")
    nodes["Community"] = "C" + nodes["Id"].map(measures["community"]).astype(str)   # C1, C2... : un nom, pas un nombre
    nodes.to_csv(config.GEPHI_DIR / "nodes.csv", index=False)


#Appel par le fichier lui-même
if __name__ == "__main__":
    print_part("PARTIE 7 : MESURES DU GRAPHE")
    print_section("Les cinq mesures")
    graph = load_graph()
    measures, modularity = compute_measures(graph)
    measures.to_csv(config.ARTIST_MEASURES_PATH)

    songs = pd.read_csv(config.COMMON_PATH, usecols=["artist_mbid", "track_genre", config.TARGET, "split"])
    describe_graph(graph, measures, modularity, songs)
    show_top_artists(measures)
    describe_communities(measures, songs)
    add_communities_to_gephi(measures)
