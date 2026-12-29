"""Partie 7, script 3 sur 3 : DeepWalk (graphe -> un petit vecteur par artiste).

Rôle : résumer la place de chaque artiste dans le graphe (cours 4b ; Perozzi, Al-Rfou et Skiena, 2014).
  - On se promène au hasard dans le graphe, en suivant les liens : Slayer -> Metallica -> Megadeth...
  - Chaque promenade ressemble à une phrase, dont les mots sont des artistes.
  - Word2Vec apprend un vecteur par « mot ». Deux artistes qui reviennent dans les mêmes promenades ont
    donc des vecteurs proches. C'est la même famille de modèles que Doc2Vec (partie 6).

Lancement : uv run python src/p7_link_analysis/deepwalk.py   (environ 5 minutes)
Besoin : le graphe (p7_link_analysis/artist_graph.py).

Étapes :
  1. make_walks() : les promenades au hasard ;
  2. learn_vectors() : apprend un vecteur par artiste, pour chaque taille de SIZES ;
  3. show_nearest() : contrôle, les artistes les plus proches de quelques artistes connus.

La danceability n'est jamais lue : il n'y a donc aucune fuite vers le test, et les vecteurs sont calculés
une seule fois, sans les réapprendre dans chaque pli.

Sorties : data/7_link_analysis/artist_deepwalk.parquet (artist_mbid + les colonnes deepwalk6_0, deepwalk6_1...),
          results/7_link_analysis/deepwalk_nearest (tableau)
"""
import random
import sys
from pathlib import Path

import pandas as pd
from gensim.models import Word2Vec

sys.path.append(str(Path(__file__).resolve().parents[1]))  # dossier src/, pour importer outils et les autres parties
from outils import config  # noqa: E402
from outils.display import print_part, print_section  # noqa: E402
from outils.files import save_table  # noqa: E402
from p7_link_analysis.artist_graph import load_graph, load_names  # noqa: E402

PART_TITLE = "PARTIE 7 : DEEPWALK"

WALKS_PER_ARTIST = 10   # promenades qui partent de chaque artiste
WALK_LENGTH = 40        # artistes dans une promenade
WINDOW = 5              # Word2Vec regarde les 5 artistes avant et les 5 après

# Les tailles de vecteur à essayer, divisées environ par 2 comme pour Doc2Vec.
# p8_experiments/baseline_vs_graph.py garde la meilleure
SIZES = [100, 50, 25, 12, 6, 3]

EXAMPLES = ["Slayer", "Radiohead", "Taylor Swift", "Daft Punk", "Eminem"]   # pour le contrôle
EXAMPLES_SIZE = 6   # la taille choisie par baseline_vs_graph.py


def make_walks(graph):
    """Étape 1 : les promenades. Chacune est une liste d'artistes."""
    generator = random.Random(config.RANDOM_STATE)   # graine fixe : mêmes promenades à chaque lancement
    similar = {artist: list(graph.neighbors(artist)) for artist in sorted(graph.nodes)}   # jamais vide ici

    walks = []
    for _ in range(WALKS_PER_ARTIST):
        for artist in similar:
            walk = [artist]
            while len(walk) < WALK_LENGTH:
                walk.append(generator.choice(similar[walk[-1]]))   # un voisin au hasard
            walks.append(walk)
    return walks


def learn_vectors(walks, size):
    """Étape 2 : Word2Vec apprend un vecteur de `size` colonnes par artiste."""
    return Word2Vec(
        walks,
        vector_size=size,
        window=WINDOW,
        sg=1,                       # skip-gram : à partir d'un artiste, deviner ceux qui l'entourent
        min_count=1,                # garde tous les artistes
        seed=config.RANDOM_STATE,
        workers=1,                  # un seul calcul à la fois : même résultat à chaque lancement
    ).wv


def show_nearest(vectors, names):
    """Étape 3 : les 5 artistes les plus proches de chaque exemple."""
    rows = []
    for example in EXAMPLES:
        artist = names[names == example].index[0]
        nearest = [names[other] for other, _ in vectors.most_similar(artist, topn=5)]
        rows.append({"artiste": example, "les 5 plus proches selon DeepWalk": ", ".join(nearest)})
    save_table(pd.DataFrame(rows), "Contrôle de DeepWalk", config.LINK_ANALYSIS_DIR, "deepwalk_nearest")


# Appel par le fichier lui-même
if __name__ == "__main__":
    print_part(PART_TITLE)
    graph = load_graph()

    print_section("Les promenades")
    walks = make_walks(graph)
    print(f"{len(walks)} promenades de {WALK_LENGTH} artistes")

    print_section("Les vecteurs")
    artists = sorted(graph.nodes)
    tables = []
    for size in SIZES:
        vectors = learn_vectors(walks, size)
        columns = [f"deepwalk{size}_{i}" for i in range(size)]
        tables.append(pd.DataFrame(vectors[artists], index=artists, columns=columns))
        print(f"{size} colonnes : fait", flush=True)
        if size == EXAMPLES_SIZE:
            show_nearest(vectors, load_names())

    table = pd.concat(tables, axis=1).rename_axis("artist_mbid").reset_index()
    table.to_parquet(config.DEEPWALK_PATH, index=False)
    print(f"Vecteurs -> {config.DEEPWALK_PATH.relative_to(config.ROOT)}")
