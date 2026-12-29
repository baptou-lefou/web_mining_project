# Partie 7 : le graphe des artistes

> **En bref** : on relie les artistes qui se ressemblent, puis on calcule la place de chacun dans ce réseau. Le graphe compte **4 734 artistes et 89 777 flèches**. On en tire **cinq mesures** et **un vecteur DeepWalk** par artiste, ajoutés au modèle dans la [partie 8](../8_experiments/README.md).

| | |
|---|---|
| **Scripts** | Dans `src/p7_link_analysis/`, à lancer dans l'ordre du tableau suivant : `uv run python src/p7_link_analysis/<script>` |
| **Besoins** | Le jeu commun (partie 4) et les artistes similaires de ListenBrainz (partie 3) |
| **Sorties** | `data/7_link_analysis/` pour XGBoost, les tableaux de ce dossier, et le dossier `gephi/` à la racine du projet |

| Script | Son rôle | Durée |
|---|---|---|
| 1. `artist_graph.py` | Crée le graphe, et les deux fichiers pour Gephi | Quelques secondes |
| 2. `graph_measures.py` | Calcule cinq mesures par artiste | 5 min |
| 3. `deepwalk.py` | Apprend un vecteur par artiste, à partir de promenades dans le graphe | 3 min |

## Le graphe

| | Choix | Pourquoi |
|---|---|---|
| **Un nœud** | Un artiste du jeu commun | Chaque chanson recevra les mesures de son artiste |
| **Une flèche A → B** | B est l'un des 20 artistes les plus proches de A, selon ListenBrainz | Deux artistes sont proches quand les mêmes personnes les écoutent |
| **20 liens par artiste** | ListenBrainz en donne jusqu'à 100 | Pour ne pas saturer le graphe : 89 777 liens au lieu de 251 909 |
| **Graphe orienté** | Les flèches ont un sens | Le score est le même dans les deux sens, mais B peut être dans les 20 de A sans que A soit dans les 20 de B : c'est le cas de 71 377 flèches (80 %) |

**Un exemple** : Slayer → Metallica, Megadeth, Iron Maiden, Pantera, Black Sabbath, Judas Priest… (20 flèches).

La limite de 20 concerne les flèches qui **partent** d'un artiste. Il peut en recevoir beaucoup plus : The Beatles reçoivent 1 028 liens. Avant la limite, un artiste a 56 liens vers le jeu commun (médiane). Après, **4 261 artistes sur 4 734 en gardent 20** : c'est pourquoi le nombre de flèches qui partent ne sert pas de mesure.

![Les liens avant et après la limite](links_choice.png)

Le **score** de ListenBrainz sert à choisir ces 20 artistes. Dans les mesures de Python, chaque flèche compte ensuite pareil. Le score est gardé dans `gephi/edges.csv`, pour l'image de Gephi.

L'artiste est repéré par son identifiant (`artist_mbid`), et non par son nom, à cause des homonymes.

## Les cinq mesures

| Colonne | La question posée | Comment la lire |
|---|---|---|
| `in_degree` | Combien d'artistes sont reliés à lui ? | Le nombre de flèches reçues |
| `pagerank` | Ses liens viennent-ils d'artistes eux-mêmes importants ? | La somme sur tous les artistes vaut 1 |
| `betweenness` | Fait-il le pont entre des groupes ? | La part des plus courts chemins qui passent par lui |
| `closeness` | Les autres arrivent-ils à lui en peu de flèches ? | De 0 à 1. Plus c'est grand, plus il est proche des autres |
| `community` | À quel groupe appartient-il ? | Un numéro. Le groupe 1 est le plus grand |

Un **plus court chemin** est le plus petit nombre de flèches à suivre pour aller d'un artiste à un autre.

**Les communautés** sont des groupes d'artistes très reliés entre eux et peu reliés aux autres. Elles sont trouvées par la méthode de Louvain, qui a une part de hasard : la graine est fixée à 42, pour toujours obtenir les mêmes.

**In-degree et PageRank ne disent pas la même chose**, comme le montrent deux artistes :

| Artiste | Liens reçus | Rang de l'in-degree | Rang du PageRank |
|---|---:|---:|---:|
| Ariana Grande | 577 | 5 | 34 |
| Queen | 83 | 186 | 7 |

Queen reçoit peu de liens, mais d'artistes très importants dans le graphe : The Beatles, Nirvana, Coldplay, Red Hot Chili Peppers.

## DeepWalk : un vecteur par artiste

Les cinq mesures disent si un artiste est central, mais presque rien sur **ceux qui l'entourent**. DeepWalk (Perozzi, Al-Rfou et Skiena, 2014) résume cette information en quelques nombres :

1. **On se promène au hasard** dans le graphe, en suivant les flèches : Slayer → Metallica → Megadeth → …
2. **Chaque promenade ressemble à une phrase**, dont les mots sont des artistes.
3. **Word2Vec apprend un vecteur par artiste.** Deux artistes qui reviennent dans les mêmes promenades ont des vecteurs proches. C'est la même famille de modèles que Doc2Vec, utilisé pour les paroles.

| Réglage | Valeur |
|---|---|
| Promenades | 10 par artiste, de 40 artistes chacune, soit 47 340 au total |
| Fenêtre | 5 artistes avant et 5 après |
| Méthode | Skip-gram : à partir d'un artiste, deviner ceux qui l'entourent |
| Colonnes du vecteur | 100, 50, 25, 12, 6 et 3. La partie 8 garde la meilleure taille |

**Contrôle** : les artistes les plus proches sont bien du même style (vecteurs de 25 colonnes).

![Les artistes les plus proches selon DeepWalk](deepwalk_nearest.png)

Une colonne de DeepWalk n'a pas de sens toute seule : c'est l'ensemble du vecteur qui situe l'artiste.

## Les fonctions des scripts

| Script | Fonction | Rôle |
|---|---|---|
| `artist_graph.py` | `choose_links(songs)` | Lit les liens, garde ceux entre deux artistes du jeu commun, puis les 20 plus proches de chacun |
| | `describe_limit(all_links, links)` | Compte les liens avant et après la limite de 20 |
| | `save_for_gephi(songs, links)` | Écrit les deux fichiers pour Gephi : les artistes, et les flèches avec leur score |
| | `load_graph()`, `load_names()` | Relisent le graphe et le nom des artistes, pour les deux scripts suivants |
| `graph_measures.py` | `compute_measures(graph)` | Calcule les cinq mesures avec `networkx`, une ligne par artiste |
| | `describe_graph(…)` | Écrit la description du graphe, distances comprises |
| | `show_top_artists(measures)` | Écrit les 10 premiers artistes de chaque mesure, avec leur valeur |
| | `describe_communities(measures, songs)` | Décrit chaque communauté : ses artistes, ses genres et sa danceability moyenne sur le train |
| `deepwalk.py` | `make_walks(graph)` | Fait les promenades. La graine est fixée à 42 : ce sont toujours les mêmes |
| | `learn_vectors(walks, size)` | Word2Vec apprend un vecteur de `size` colonnes par artiste |
| | `show_nearest(vectors, names)` | Écrit le tableau de contrôle |

**Pas de fuite de données** : les mesures et les vecteurs n'utilisent jamais la danceability. Elle sert seulement à décrire les communautés, une fois les mesures calculées. Les mesures et les vecteurs peuvent donc être calculés une seule fois, sur tous les artistes.

## Les résultats

| Mesure | Valeur |
|---|---:|
| Artistes dans le graphe | 4 734 |
| Artistes sans aucun lien | 110 (276 chansons) |
| Flèches | 89 777 |
| Densité | 0,40 % |
| In-degree par artiste (médiane) | 7 |
| Artistes avec un in-degree d'au moins 100 | 145 |
| Distance moyenne | 7,39 flèches |
| Distance la plus longue | 22 flèches |
| Communautés | 18 |
| Artistes dans la plus grande communauté | 848 |
| Modularité | 0,67 |

- **Le graphe est peu dense** : seulement 0,40 % des flèches possibles existent. C'est normal, puisque chaque artiste en envoie 20 au maximum.
- **Quelques artistes reçoivent presque tous les liens** : 145 en reçoivent au moins 100, alors que la moitié des artistes en reçoit 7 ou moins.
- **Les groupes sont bien séparés** : la modularité vaut 0,67. Elle serait proche de 0 si les liens étaient placés au hasard.

Les 10 premiers artistes de chaque mesure, avec leur valeur :

![Les 10 premiers artistes de chaque mesure](top_artists.png)

**Comment lire ces valeurs**, avec les premiers du tableau :

| Mesure | Exemple | Ce que ça veut dire |
|---|---|---|
| In-degree | The Beatles : 1 028 | 1 028 artistes les ont parmi leurs 20 plus proches |
| PageRank | Radiohead : 0,0211 | Le total vaut 1 pour 4 734 artistes, soit 0,0002 en moyenne. Radiohead pèse donc 100 fois plus qu'un artiste moyen |
| Betweenness | Pendulum : 0,0686 | 6,9 % des plus courts chemins entre deux autres artistes passent par Pendulum |
| Closeness | Radiohead : 0,5134 | C'est 1 divisé par la distance moyenne, quand tous les autres peuvent l'atteindre, comme ici : ils sont en moyenne à 1,95 flèche de Radiohead (1 / 0,5134) |

**Les communautés correspondent à des styles**, et leur danceability moyenne change beaucoup : de 0,34 pour le groupe du metal (Iron Maiden, Slayer) à 0,74 pour ceux du rap (Eminem, Snoop Dogg) et du reggae (Bob Marley). Cette moyenne est calculée sur les chansons du train. Elle sert seulement à décrire les groupes : elle n'est pas donnée au modèle.

![Les 18 communautés](communities.png)

- **In-degree, PageRank et closeness** mettent en avant des artistes très connus, surtout rock et pop : The Beatles, Radiohead, Coldplay.
- **La betweenness est différente** : Pendulum, Mos Def ou Daft Punk sont devant. Ils ne sont pas ceux qui reçoivent le plus de liens, mais beaucoup de chemins passent par eux.

## Dans Gephi

Tout ce qui concerne Gephi est dans le dossier [`gephi/`](../../gephi/), à la racine du projet. Le script y écrit deux fichiers. Ils ne contiennent aucune mesure : **Gephi calcule les siennes**, et celles de Python restent dans `artist_measures.csv`.

| Fichier | Colonnes | Rôle |
|---|---|---|
| `nodes.csv` | `Id`, `Label` (le nom), `Genre` | Les artistes. Le genre est le plus fréquent de leurs chansons : il aide à donner un nom aux communautés |
| `edges.csv` | `Source`, `Target`, `Type`, `Weight` (le score de ListenBrainz) | Les flèches. Plus `Weight` est grand, plus la ressemblance est forte |

Les étapes :
1. **Importer** `nodes.csv` (table des nœuds), puis `edges.csv` (table des liens) dans le même espace de travail, en graphe orienté.
2. **Calculer** dans l'onglet « Statistiques » : degré (qui donne l'in-degree), PageRank, diamètre (qui donne aussi la betweenness et la closeness) et modularité. La modularité peut utiliser le poids des liens ou non : il faut noter ce choix.
3. **Placer** les nœuds avec la disposition ForceAtlas 2, en mettant l'influence du poids des liens à 0 : les scores sont très grands et pourraient coller les artistes connus ensemble.
4. **Régler** la taille sur le PageRank et la couleur sur la modularité.
5. **Filtrer** sur l'in-degree, pour ne garder que les artistes qui reçoivent le plus de liens : avec 4 734 noms, l'image serait illisible.
6. **Exporter** depuis la prévisualisation, en remettant les poids à l'échelle, sinon les traits seraient trop épais.

L'in-degree doit être le même qu'avec Python. Les communautés sont un peu différentes : 14 groupes dans Gephi (modularité de 0,652) et 18 avec Python (0,672). La méthode a une part de hasard, et Gephi ne semble pas tenir compte du sens des flèches. **Les images montrent les groupes de Gephi, le modèle utilise ceux de Python.**

### Les deux images

Dans les deux, la couleur montre la communauté et la taille montre le PageRank.

**1. Les 145 artistes qui reçoivent au moins 100 liens.** On peut lire les noms, et les groupes correspondent à des styles : pop en vert, rock alternatif en bleu clair, rock classique en rouge, metal en bleu, électronique en rose.

![Les 145 artistes les plus reliés](../../gephi/artist_graph_top145.png)

**2. Le graphe complet**, avec les 4 734 artistes, sans les noms : [`artist_graph_full.png`](../../gephi/artist_graph_full.png). Il montre la forme du réseau et tous les groupes. Les pointes des flèches sont masquées.

## Limites

- **Le score dépend aussi de la popularité** : deux artistes très écoutés ont forcément plus d'auditeurs en commun. Un trait épais ne veut donc pas toujours dire une plus grande ressemblance.
- **Le goût des utilisateurs de ListenBrainz** : le rock domine les classements. Un artiste peut recevoir peu de liens parce que ses auditeurs utilisent peu ce site.
- **Les mêmes valeurs pour toutes les chansons d'un artiste** : le graphe décrit l'artiste, pas la chanson.
- **110 artistes sans lien** (276 chansons) : leurs mesures et leur vecteur sont vides.
- **Être central ne veut pas dire être dansant** : la partie 8 mesure ce que le graphe apporte vraiment.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/7_link_analysis/artist_links.csv` | Le graphe : une ligne par flèche, avec le score de ListenBrainz |
| `data/7_link_analysis/artist_measures.csv` | Une ligne par artiste : `artist_mbid` et les cinq mesures |
| `data/7_link_analysis/artist_deepwalk.parquet` | Une ligne par artiste : `artist_mbid` et les vecteurs, une série de colonnes par taille (`deepwalk25_0`, `deepwalk25_1`…) |
| `gephi/nodes.csv`, `gephi/edges.csv` | Les artistes et les flèches, à importer dans Gephi |
| `gephi/graph_visualisation.gephi` | Le projet Gephi du graphe complet, fait à la main à partir de ces deux fichiers |
| `gephi/graph_visualisation_145.gephi` | Le même projet, avec seulement les 145 artistes les plus reliés |
| `gephi/artist_graph_full.png` | L'image du graphe complet |
| `gephi/artist_graph_top145.pdf` et `.png` | L'image des 145 artistes, avec les noms |
| `links_choice.csv` (+ image) | Le nombre de liens avant et après la limite de 20, et combien ne vont que dans un sens |
| `graph_summary.csv` (+ image) | La description du graphe |
| `top_artists.csv` (+ image) | Les 10 premiers artistes de chaque mesure, avec leur valeur |
| `communities.csv` (+ image) | Les 18 communautés : taille, artistes au plus grand in-degree, genres et danceability moyenne |
| `deepwalk_nearest.csv` (+ image) | Les 5 artistes les plus proches de cinq exemples, selon DeepWalk |
