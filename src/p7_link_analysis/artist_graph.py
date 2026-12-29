"""Partie 7, script 1 sur 3 : création du graphe des artistes qui se ressemblent.

Lancement : uv run python src/p7_link_analysis/artist_graph.py   (quelques secondes)
Besoins :
  - la table commune data/4_common_dataset/common_dataset.csv (p4_common_dataset/common_dataset.py) ;
  - les artistes similaires data/3_scraped/listenbrainz/similar_artists.csv (p3_scraping/listenbrainz.py).

Le graphe : un nœud = un artiste du jeu commun. Une flèche A -> B = B est l'un des 20 artistes les plus
proches de A selon ListenBrainz, c'est-à-dire écoutés par les mêmes personnes.

Étapes :
  1. choose_links() : les liens gardés entre les artistes du jeu commun ;
  2. describe_limit() : le nombre de liens avant et après la limite de 20 par artiste ;
  3. save_for_gephi() : les nœuds, et les flèches avec leur score. Aucune mesure : Gephi calcule les siennes.
Les deux scripts suivants relisent le graphe avec load_graph(), et le nom des artistes avec load_names().

Sorties : data/7_link_analysis/artist_links.csv (une ligne par flèche),
          results/7_link_analysis/links_choice (les liens avant et après la limite),
          gephi/ (nodes.csv et edges.csv, à importer dans Gephi)
"""
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import check_file, save_table  # noqa: E402

PART_TITLE = "PARTIE 7 : CRÉATION DU GRAPHE"
LINKS_PER_ARTIST = 20   # pour ne pas saturer le graphe


def choose_links(songs):
    """Étape 1 : une ligne par lien, entre deux artistes du jeu commun. Renvoie tous ces liens, puis les liens gardés."""
    links = pd.read_csv(config.SIMILAR_ARTISTS_PATH)
    artists = songs["artist_mbid"].unique()
    links = links[links["artist_mbid"].isin(artists) & links["similar_mbid"].isin(artists)]
    links = links[links["artist_mbid"] != links["similar_mbid"]]   # quelques artistes sont reliés à eux-mêmes

    # Pour chaque artiste, du plus proche au moins proche (à égalité, par identifiant), puis les 20 premiers
    links = links.sort_values(["artist_mbid", "score", "similar_mbid"], ascending=[True, False, True])
    links = links.drop_duplicates(["artist_mbid", "similar_mbid"])
    links = links[["artist_mbid", "similar_mbid", "score"]]
    return links, links.groupby("artist_mbid").head(LINKS_PER_ARTIST)


def describe_limit(all_links, links):
    """Étape 2 : ce que change la limite de 20 liens par artiste."""
    per_artist = all_links.groupby("artist_mbid").size()   # nombre de liens de chaque artiste, avant la limite
    # Le score est le même dans les deux sens. Mais B peut être dans les 20 de A sans que A soit dans les 20 de B
    pairs = set(zip(links["artist_mbid"], links["similar_mbid"]))
    one_way = sum((b, a) not in pairs for a, b in pairs)
    table = pd.DataFrame([
        ("Liens entre deux artistes du jeu commun", len(all_links)),
        ("Liens par artiste (médiane)", per_artist.median()),
        ("Liens par artiste (maximum)", per_artist.max()),
        (f"Liens gardés ({LINKS_PER_ARTIST} par artiste au maximum)", len(links)),
        ("Liens gardés dans un seul sens", one_way),
        (f"Artistes qui gardent {LINKS_PER_ARTIST} liens", (per_artist >= LINKS_PER_ARTIST).sum()),
        (f"Artistes qui en ont moins de {LINKS_PER_ARTIST}", (per_artist < LINKS_PER_ARTIST).sum()),
    ], columns=["mesure", "valeur"])
    save_table(table, "Les liens avant et après la limite", config.LINK_ANALYSIS_DIR, "links_choice", decimals=0)


def save_for_gephi(songs, links):
    """Étape 3 : les deux fichiers à importer dans Gephi."""
    # Le nom et le genre les plus fréquents de chaque artiste. Le genre sert à nommer les communautés
    nodes = songs.groupby("artist_mbid")[["main_artist", "track_genre"]].agg(lambda values: values.mode()[0])
    nodes = nodes.loc[list(load_graph().nodes)].reset_index()   # seulement les artistes qui ont un lien
    nodes.columns = ["Id", "Label", "Genre"]

    edges = links[["artist_mbid", "similar_mbid"]].set_axis(["Source", "Target"], axis=1)
    edges["Type"] = "Directed"
    edges["Weight"] = links["score"].astype(int)   # force de la ressemblance, seulement pour l'image

    config.GEPHI_DIR.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(config.GEPHI_DIR / "nodes.csv", index=False)
    edges.to_csv(config.GEPHI_DIR / "edges.csv", index=False)
    print(f"{len(nodes)} artistes et {len(edges)} flèches -> dossier gephi/")


# --- Fonctions appelées aussi par graph_measures.py et deepwalk.py ---------------
def load_graph():
    """Le graphe enregistré par ce script. Il est orienté, car A peut être relié à B sans que B soit relié à A."""
    check_file(config.ARTIST_LINKS_PATH, "p7_link_analysis/artist_graph.py")
    links = pd.read_csv(config.ARTIST_LINKS_PATH)
    graph = nx.DiGraph()
    graph.add_edges_from(links[["artist_mbid", "similar_mbid"]].values)
    return graph


def load_names():
    """Le nom de chaque artiste du graphe : identifiant -> nom."""
    return pd.read_csv(config.GEPHI_DIR / "nodes.csv").set_index("Id")["Label"]


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    check_file(config.COMMON_PATH, "p4_common_dataset/common_dataset.py")
    check_file(config.SIMILAR_ARTISTS_PATH, "p3_scraping/listenbrainz.py")
    songs = pd.read_csv(config.COMMON_PATH, usecols=["artist_mbid", "main_artist", "track_genre"])

    print_section("Les liens entre artistes")
    all_links, links = choose_links(songs)
    config.LINK_ANALYSIS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    links.to_csv(config.ARTIST_LINKS_PATH, index=False)
    describe_limit(all_links, links)
    save_for_gephi(songs, links)
