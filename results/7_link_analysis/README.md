# Partie 7 : le graphe des artistes

> **En bref** : on relie les artistes qui se ressemblent, puis on calcule la place de chacun dans ce réseau. Le graphe est **non orienté** et compte **4 734 artistes et 80 577 liens**. On en tire **cinq mesures** et **un vecteur DeepWalk** par artiste, ajoutés au modèle dans la [partie 8](../8_experiments/README.md).

| | |
|---|---|
| **Scripts** | Dans `src/p7_link_analysis/`, à lancer dans l'ordre du tableau suivant : `uv run python src/p7_link_analysis/<script>` |
| **Besoins** | Le jeu commun (partie 4) et les artistes similaires de ListenBrainz (partie 3) |
| **Sorties** | `data/7_link_analysis/` pour XGBoost, les tableaux de ce dossier, et le dossier `gephi/` à la racine du projet |

| Script | Son rôle | Durée |
|---|---|---|
| 1. `artist_graph.py` | Vérifie que le score est le même dans les deux sens, puis crée le graphe | Quelques secondes |
| 2. `graph_measures.py` | Calcule cinq mesures par artiste | 12 min |
| 3. `deepwalk.py` | Apprend un vecteur par artiste, à partir de promenades dans le graphe | 5 min |

## Le graphe est-il orienté ?

Pour chaque artiste, ListenBrainz donne jusqu'à 100 artistes similaires, avec un score. Avant de créer le graphe, on compare le score de A vers B avec celui de B vers A :

![Les paires d'artistes et leur score](symmetry.png)

- Quand le score est donné dans les deux sens (48 465 paires), il est **identique dans 99,98 % des cas** (48 456 paires).
- Les autres paires n'apparaissent que dans une des deux listes, car chaque liste s'arrête à 100 artistes.

La ressemblance n'a donc pas de sens de lecture : si A ressemble à B, B ressemble autant à A. **Le graphe est non orienté.**

## Le graphe

| | Choix | Pourquoi |
|---|---|---|
| **Un nœud** | Un artiste du jeu commun | Chaque chanson recevra les mesures de son artiste |
| **Un lien entre A et B** | A est l'un des 20 artistes les plus proches de B, ou B l'un des 20 plus proches de A | Deux artistes sont proches quand les mêmes personnes les écoutent |
| **20 artistes** | ListenBrainz en donne jusqu'à 100 | Pour ne pas saturer le graphe et garder les ressemblances les plus fortes : 80 577 liens au lieu de 203 444 |

**Un artiste peut avoir plus de 20 liens** : il en choisit 20, mais d'autres peuvent le choisir aussi. Slayer, par exemple, a 210 liens : Metallica, Megadeth, Iron Maiden, Pantera, Black Sabbath…

Le **score** sert à choisir ces 20 artistes. Dans les mesures de Python, chaque lien compte ensuite pareil. Le score est gardé dans `gephi/edges.csv`, pour l'image de Gephi.

L'artiste est repéré par son identifiant (`artist_mbid`), et non par son nom, à cause des homonymes.

## Les cinq mesures

| Colonne | Ce qu'elle calcule | Pourquoi on l'a choisie |
|---|---|---|
| `degree` | Le nombre d'artistes auxquels il est relié | C'est la mesure la plus simple de la notoriété dans le réseau |
| `closeness` | S'il est à peu de liens de tous les autres. De 0 à 1 : plus c'est grand, plus il est proche | Le degré ne regarde que les voisins directs, elle regarde tout le réseau |
| `betweenness` | La part des plus courts chemins qui passent par lui | Elle repère les artistes qui relient plusieurs groupes |
| `clustering` | La part des paires de ses voisins qui sont elles-mêmes reliées. De 0 à 1 | Elle distingue un artiste ancré dans un style d'un artiste situé entre plusieurs |
| `community` | Le numéro de son groupe. Le groupe 1 est le plus grand | Elle teste directement l'idée que des artistes proches font une musique proche |

Un **plus court chemin** est le plus petit nombre de liens à suivre pour aller d'un artiste à un autre.

**Les communautés** sont des groupes d'artistes très reliés entre eux et peu reliés aux autres. Elles sont trouvées par la méthode de Louvain, qui ne demande pas de choisir le nombre de groupes à l'avance. Elle a une part de hasard : la graine est fixée à 42, pour toujours obtenir les mêmes.

**Pourquoi pas PageRank ?** Il mesure le prestige dans un graphe orienté. Sans direction, il ressemble beaucoup au degré. Le clustering le remplace, car il apporte une information différente :

| Artiste | Degree | Clustering | Ce qu'on voit |
|---|---:|---:|---|
| Radiohead | 940 | 0,03 | Relié à des artistes très variés, qui se ressemblent peu entre eux |
| TWICE | 59 | 0,35 | Relié à peu d'artistes, souvent proches entre eux |

## DeepWalk : un vecteur par artiste

Les quatre premières mesures disent où se trouve un artiste, mais presque rien sur **ceux qui l'entourent**. La communauté le dit, mais elle peut réunir des centaines d'artistes. DeepWalk (Perozzi, Al-Rfou et Skiena, 2014) est plus précis :

1. **On se promène au hasard** dans le graphe, en suivant les liens : Slayer, Metallica, Megadeth…
2. **Chaque promenade ressemble à une phrase**, dont les mots sont des artistes.
3. **Word2Vec apprend un vecteur par artiste.** Deux artistes qui reviennent dans les mêmes promenades ont des vecteurs proches. C'est la même famille de modèles que Doc2Vec, utilisé pour les paroles.

| Réglage | Valeur |
|---|---|
| Promenades | 10 par artiste, de 40 artistes chacune, soit 47 340 au total |
| Fenêtre | 5 artistes avant et 5 après |
| Méthode | Skip-gram : à partir d'un artiste, deviner ceux qui l'entourent |
| Colonnes du vecteur | 100, 50, 25, 12, 6 et 3. La partie 8 garde la meilleure taille : 6 |

**Contrôle** (vecteurs de 6 colonnes) : les voisins sont cohérents pour un style bien défini, comme le rap (Eminem) ou le metal (Slayer). Ils le sont moins pour Radiohead et Daft Punk, reliés à beaucoup de styles.

![Les artistes les plus proches selon DeepWalk](deepwalk_nearest.png)

Une colonne de DeepWalk n'a pas de sens toute seule : c'est l'ensemble du vecteur qui situe l'artiste.

## Les fonctions des scripts

| Script | Fonction | Rôle |
|---|---|---|
| `artist_graph.py` | `load_similar_artists(songs)` | Lit les artistes similaires et garde les paires dont les deux artistes sont dans le jeu commun |
| | `make_graph(links)` | Garde les 20 plus proches de chaque artiste et crée le graphe non orienté |
| | `check_symmetry(links, graph)` | Compte les paires, et compare le score dans les deux sens |
| | `save_graph(graph, songs)` | Écrit les deux fichiers du graphe : les artistes et les liens |
| | `load_graph()`, `load_names()` | Relisent le graphe et le nom des artistes, pour les deux scripts suivants |
| `graph_measures.py` | `compute_measures(graph)` | Calcule les cinq mesures avec `networkx`, une ligne par artiste |
| | `describe_graph(…)` | Écrit la description du graphe, distances comprises |
| | `show_top_artists(measures)` | Écrit les 10 premiers artistes de chaque centralité, avec leur valeur |
| | `describe_communities(measures, songs)` | Décrit chaque communauté : ses artistes, ses genres, son clustering et sa danceability moyenne sur le train |
| | `add_communities_to_gephi(measures)` | Ajoute la communauté de chaque artiste à `gephi/nodes.csv`, pour les couleurs de l'image |
| `deepwalk.py` | `make_walks(graph)` | Fait les promenades. La graine est fixée à 42 : ce sont toujours les mêmes |
| | `learn_vectors(walks, size)` | Word2Vec apprend un vecteur de `size` colonnes par artiste |
| | `show_nearest(vectors, names)` | Écrit le tableau de contrôle |

**Pas de fuite de données** : les mesures et les vecteurs n'utilisent jamais la danceability. Elle sert seulement à décrire les communautés, une fois les mesures calculées. Les mesures et les vecteurs peuvent donc être calculés une seule fois, sur tous les artistes.

## Les résultats

![Le graphe en chiffres](graph_summary.png)

- **Le graphe est peu dense** : seulement 0,72 % des liens possibles existent.
- **Quelques artistes ont beaucoup de liens** : 170 en ont au moins 100, alors que la moitié des artistes en a 23 ou moins.
- **Le graphe est connexe** : une seule composante, donc un chemin existe entre tous les artistes.
- **Les artistes sont proches les uns des autres** : 2,9 liens en moyenne entre deux artistes, et 7 au maximum.
- **Les groupes sont bien séparés** : la modularité vaut 0,648. Elle serait proche de 0 si les liens étaient placés au hasard.

Les 10 premiers artistes de chaque centralité, avec leur valeur :

![Les 10 premiers artistes de chaque centralité](top_artists.png)

| Mesure | Exemple | Ce que ça veut dire |
|---|---|---|
| Degree | The Beatles : 1 028 | Ils sont reliés à 1 028 artistes |
| Closeness | Radiohead : 0,5164 | C'est 1 divisé par la distance moyenne : les autres artistes sont en moyenne à 1,94 lien de Radiohead (1 / 0,5164) |
| Betweenness | Linkin Park : 0,1332 | 13,3 % des plus courts chemins entre deux autres artistes passent par Linkin Park |

**Les trois centralités se ressemblent** : The Beatles, Coldplay, Radiohead et Linkin Park sont chaque fois les quatre premiers, dans un ordre différent. Elles reflètent surtout la notoriété.

**Les communautés correspondent à des styles**, et leur danceability moyenne change beaucoup : 0,35 pour le new age (Enigma), 0,40 pour le metal (Linkin Park) et 0,74 pour le rap (Eminem). Cette moyenne est calculée sur les chansons du train. Elle sert seulement à décrire les groupes : elle n'est pas donnée au modèle.

![Les 15 communautés](communities.png)

## Dans Gephi

Tout ce qui concerne Gephi est dans le dossier [`gephi/`](../../gephi/), à la racine du projet.

| Fichier | Colonnes | Rôle |
|---|---|---|
| `nodes.csv` | `Id`, `Label` (le nom), `Genre`, `Community` | Les artistes. Le genre est le plus fréquent de leurs chansons. La communauté est celle calculée par Python |
| `edges.csv` | `Source`, `Target`, `Weight` (le score de ListenBrainz), `Type` | Les liens. Plus `Weight` est grand, plus la ressemblance est forte |

Les étapes :
1. **Importer** `nodes.csv` (table des nœuds), puis `edges.csv` (table des liens) dans le même espace de travail, en graphe **non orienté**.
2. **Calculer** le degré dans l'onglet « Statistiques ».
3. **Placer** les nœuds avec la disposition ForceAtlas 2, en mettant l'influence du poids des liens à 0 : les scores sont très grands et pourraient coller les artistes connus ensemble.
4. **Régler** la taille sur le degré et la couleur sur la colonne `Community`. Les couleurs montrent ainsi les mêmes groupes que ceux donnés au modèle.
5. **Filtrer** sur le degré, pour ne garder que les artistes qui ont au moins 100 liens : avec 4 734 noms, l'image serait illisible.
6. **Exporter** depuis la prévisualisation, en remettant les poids à l'échelle, sinon les traits seraient trop épais.

### Les deux images

**1. Les 170 artistes qui ont au moins 100 liens dans le graphe complet.** On peut lire les noms, et les groupes correspondent à des styles : rock classique en orange, rock alternatif en vert, metal en bleu clair, pop en rose, électronique en mauve. La taille montre le nombre de liens avec les autres artistes affichés.

![Les 170 artistes les plus reliés](../../gephi/artist_graph_top170.png)

**2. Le graphe complet**, avec les 4 734 artistes, sans les noms : [`artist_graph_full.png`](../../gephi/artist_graph_full.png). Il montre la forme du réseau et tous les groupes. La taille montre le degré.

## Limites

- **Le score dépend aussi de la popularité** : deux artistes très écoutés ont forcément plus d'auditeurs en commun. Un trait épais ne veut donc pas toujours dire une plus grande ressemblance.
- **Le goût des utilisateurs de ListenBrainz** : le rock domine les classements. Un artiste peut avoir peu de liens parce que ses auditeurs utilisent peu ce site.
- **Les mêmes valeurs pour toutes les chansons d'un artiste** : le graphe décrit l'artiste, pas la chanson.
- **110 artistes sans lien** (276 chansons) : leurs mesures et leur vecteur sont vides.
- **Être central ne veut pas dire être dansant** : la partie 8 montre que les centralités n'aident pas le modèle.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/7_link_analysis/artist_measures.csv` | Une ligne par artiste : `artist_mbid` et les cinq mesures |
| `data/7_link_analysis/artist_deepwalk.parquet` | Une ligne par artiste : `artist_mbid` et les vecteurs, une série de colonnes par taille (`deepwalk6_0`, `deepwalk6_1`…) |
| `gephi/nodes.csv`, `gephi/edges.csv` | Le graphe : les artistes et les liens |
| `gephi/graph_visualisation_global.gephi` | Le projet Gephi du graphe complet, fait à la main à partir de ces deux fichiers |
| `gephi/graph_visualisation_top_170.gephi` | Le même projet, avec seulement les 170 artistes les plus reliés |
| `gephi/artist_graph_full.png` | L'image du graphe complet |
| `gephi/artist_graph_top170.pdf` et `.png` | L'image des 170 artistes, avec les noms |
| `symmetry.csv` (+ image) | Les paires d'artistes, et la comparaison du score dans les deux sens |
| `graph_summary.csv` (+ image) | La description du graphe |
| `top_artists.csv` (+ image) | Les 10 premiers artistes de chaque centralité, avec leur valeur |
| `communities.csv` (+ image) | Les 15 communautés : taille, artistes les plus reliés, genres, clustering et danceability moyenne |
| `deepwalk_nearest.csv` (+ image) | Les 5 artistes les plus proches de cinq exemples, selon DeepWalk |
