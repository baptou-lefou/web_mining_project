"""Partie 7, script 1 sur 3 : création du graphe des artistes qui se ressemblent.

Lancement : uv run python src/p7_link_analysis/artist_graph.py   (quelques secondes)
Besoins : la table commune (p4_common_dataset/common_dataset.py)
          et les artistes similaires (p3_scraping/listenbrainz.py).

Le graphe est non orienté. Un nœud = un artiste. Un lien entre A et B = A est l'un des 20 artistes les plus
proches de B, ou B est l'un des 20 plus proches de A, selon ListenBrainz (écoutés par les mêmes personnes).

Étapes :
  1. load_similar_artists() : lit les artistes similaires ;
  2. make_graph() : garde les 20 plus proches de chaque artiste et crée le graphe ;
  3. check_symmetry() : compte les paires, et vérifie que le score est le même dans les deux sens ;
  4. save_graph() : enregistre les nœuds et les liens.

Sorties : gephi/nodes.csv et gephi/edges.csv (le graphe, pour Gephi et pour les deux scripts suivants),
          results/7_link_analysis/symmetry (tableau)
"""
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils
from outils import config  # noqa: E402
from outils.display import print_part  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402

LINKS_PER_ARTIST = 20   # pour ne pas saturer le graphe


def load_similar_artists(songs):
    """Étape 1 : une ligne = un artiste A, un artiste similaire B et leur score."""
    links = pd.read_csv(config.SIMILAR_ARTISTS_PATH)[["artist_mbid", "similar_mbid", "score"]]
    links.columns = ["A", "B", "score"]
    links = links[links["A"].isin(songs["artist_mbid"]) & links["B"].isin(songs["artist_mbid"])]
    links = links[links["A"] != links["B"]]   # quelques artistes sont reliés à eux-mêmes
    # Du plus proche au moins proche (à égalité de score, par identifiant)
    return links.sort_values(["score", "B"], ascending=[False, True]).drop_duplicates(["A", "B"])


def make_graph(links):
    """Étape 2 : nx.Graph() est non orienté. Si A choisit B et que B choisit A, il ne garde qu'un seul lien."""
    closest = links.groupby("A").head(LINKS_PER_ARTIST)
    return nx.from_pandas_edgelist(closest, "A", "B", "score", create_using=nx.Graph)


def check_symmetry(links, graph):
    """Étape 3 : compte les paires d'artistes, et compare le score de A vers B avec celui de B vers A."""
    reverse = links.rename(columns={"A": "B", "B": "A"})
    both = links.merge(reverse, on=["A", "B"])   # score_x = de A vers B, score_y = de B vers A
    same = both["score_x"] == both["score_y"]
    pairs_both = len(both) // 2   # // 2, car chaque paire apparaît deux fois : A-B et B-A
    table = pd.DataFrame([
        ("Toutes les paires d'artistes similaires", len(links) - pairs_both),
        ("- score donné dans un seul sens", len(links) - len(both)),
        ("- score donné dans les deux sens", pairs_both),
        ("   dont le score est identique", same.sum() // 2),
        (f"Paires gardées dans le graphe ({LINKS_PER_ARTIST} plus proches)", graph.number_of_edges()),
    ], columns=["paires d'artistes", "nombre"])
    save_table(table, "Des paires d'artistes aux liens du graphe", config.LINK_ANALYSIS_DIR, "symmetry")


def save_graph(graph, songs):
    """Étape 4 : les deux fichiers du graphe, avec les noms de colonnes attendus par Gephi."""
    # Le nom et le genre les plus fréquents de chaque artiste
    nodes = songs.groupby("artist_mbid")[["main_artist", "track_genre"]].agg(lambda values: values.mode()[0])
    nodes = nodes.loc[list(graph.nodes)].reset_index()
    nodes.columns = ["Id", "Label", "Genre"]

    edges = nx.to_pandas_edgelist(graph)
    edges.columns = ["Source", "Target", "Weight"]   # Weight = le score, seulement pour l'image
    edges["Type"] = "Undirected"

    config.GEPHI_DIR.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(config.GEPHI_DIR / "nodes.csv", index=False)
    edges.to_csv(config.GEPHI_DIR / "edges.csv", index=False)
    print(f"{len(nodes)} artistes et {len(edges)} liens -> dossier gephi/")


# --- Fonctions appelées par graph_measures.py et deepwalk.py ---
def load_graph():
    """Relit le graphe, sans les scores : tous les liens comptent autant."""
    check_file(config.GEPHI_DIR / "edges.csv", "p7_link_analysis/artist_graph.py")
    return nx.from_pandas_edgelist(pd.read_csv(config.GEPHI_DIR / "edges.csv"), "Source", "Target")


def load_names():
    """Le nom de chaque artiste du graphe : identifiant -> nom."""
    return pd.read_csv(config.GEPHI_DIR / "nodes.csv").set_index("Id")["Label"]


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part("PARTIE 7 : CRÉATION DU GRAPHE")
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py")
    check_file(config.SIMILAR_ARTISTS_PATH, "p3_scraping/listenbrainz.py")
    songs = pd.read_csv(config.COMMON_PATH, usecols=["artist_mbid", "main_artist", "track_genre"])

    links = load_similar_artists(songs)
    graph = make_graph(links)
    check_symmetry(links, graph)
    save_graph(graph, songs)
