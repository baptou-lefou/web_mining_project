# Étude de l'apport des données du web à la prédiction de la danceability d'un morceau de musique

### Projet Web Mining (MLSMM2153)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Statut](https://img.shields.io/badge/Statut-termin%C3%A9-brightgreen)
![Cours](https://img.shields.io/badge/Cours-Web_Mining_%28MLSMM2153%29-orange)
![Licence](https://img.shields.io/badge/Licence_du_code-MIT-lightgrey)

**Cours :** Web Mining (MLSMM2153)<br>
**Institution :** Louvain School of Management, UCLouvain<br>
**Année académique :** 2026-2027

**Auteurs (groupe 11) :** Jean Cloet, Martin Goelen et Baptiste Lefebvre<br>
**Professeurs :** Corentin Vande Kerckhove et Sylvain Courtain

📄 **[Lire le rapport](rapport_MLSMM2153_group_11.pdf)** · 📊 **[Voir tous les résultats](results/8_experiments/README.md)** · 🎵 **[Jeu de données Spotify (Kaggle)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)**

---

## Sommaire

- [Le projet](#le-projet)
- [Questions de recherche](#questions-de-recherche)
- [Résultats](#résultats)
- [Données](#données)
- [Méthode](#méthode)
- [Lancer le projet](#lancer-le-projet)
- [Index des scripts](#index-des-scripts)
- [Structure du dépôt](#structure-du-dépôt)
- [Documentation](#documentation)
- [Limites](#limites)
- [Licence et cadre académique](#licence-et-cadre-académique)

---

## Le projet

La **danceability** est un score de Spotify, entre 0 et 1, qui dit si une chanson donne envie de danser. Depuis novembre 2024, Spotify ne le fournit plus aux nouvelles applications. Ce projet cherche à le **prédire avec des informations accessibles à tous**.

On part d'un modèle simple, la **baseline**, qui ne connaît que trois métadonnées : le genre, la durée et la mention *explicit*. On lui ajoute ensuite des données collectées sur le web, et on mesure ce que chacune apporte. Le projet suit les trois piliers du cours :

1. **Scraping** : collecter les paroles, les biographies et les artistes similaires ;
2. **Text Mining** : transformer les textes en variables ;
3. **Link Analysis** : relier les artistes qui se ressemblent dans un graphe.

---

## Questions de recherche

| Question | Réponse |
|---|---|
| Les données du web améliorent-elles la prédiction ? | **Oui** : l'erreur sur le test baisse de 11,6 % |
| Que faut-il retenir des paroles ? | Surtout leur **forme** : 10 variables simples, comme le débit, font aussi bien qu'un BERT fine-tuné |
| Les liens entre artistes aident-ils ? | **Oui**, quand on sait de quels artistes un artiste est proche. Savoir s'il est connu n'aide pas |

---

## Résultats

Les modèles se comparent en validation croisée (CV), avec les mêmes chansons, les mêmes 5 plis et les mêmes réglages :

| Variables du modèle | RMSE en CV (écart-type) | Plis gagnés |
|---|---:|---:|
| Baseline (genre, durée, *explicit*) | 0,1326 (0,0022) | – |
| + 10 variables des paroles | 0,1250 (0,0014) | 5 sur 5 |
| + Doc2Vec (6 colonnes) | 0,1233 (0,0015) | 5 sur 5 |
| **+ DeepWalk (6 colonnes) : le modèle final** | **0,1208** (0,0015) | **5 sur 5** |

*La RMSE mesure l'erreur : plus elle est basse, mieux c'est. Écart-type : de combien elle change d'un pli à l'autre. Plis gagnés : sur combien des 5 plis l'erreur baisse, par rapport à la ligne du dessus.*

Le test est réservé à la baseline et au modèle final :

| Modèle, sur le test | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline | 0,1369 | 0,1085 | 0,365 |
| **Modèle final** | **0,1210** | **0,0965** | **0,504** |

- **Les paroles apportent la plus grande part du gain.** Ajouté aux 10 variables, un simple Doc2Vec de 6 colonnes fait aussi bien qu'un BERT fine-tuné.
- **Le graphe les complète** : DeepWalk est la variable que le modèle utilise le plus (46 %).
- **Les biographies Wikipédia n'aident pas**, et les centralités du graphe non plus.
- **Le web corrige surtout les extrêmes**, c'est-à-dire les chansons très peu ou très dansantes.

![Importance de chaque variable dans le modèle final](results/8_experiments/final_model/figures/variable_importance.png)

---

## Données

Le point de départ est le [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) de Kaggle (114 000 lignes). Quatre sources du web le complètent :

| Source | Ce qu'elle apporte | Accès |
|---|---|---|
| **LRCLIB** | Les paroles, avec le moment où chaque ligne est chantée | API |
| **ListenBrainz** | L'identifiant de chaque artiste et ses artistes similaires | API |
| **Wikidata** | Le lien entre cet identifiant et la bonne page Wikipédia | SPARQL |
| **Wikipédia** | La biographie de l'artiste | Page HTML |

L'analyse porte sur les chansons présentes dans toutes les sources :

| Étape | Morceaux restants |
|---|---:|
| Jeu de données nettoyé | 81 186 |
| Paroles en anglais, ou instrumental | 35 958 |
| Artiste identifié dans ListenBrainz | 31 644 |
| Page Wikipédia de l'artiste : **le jeu commun** | **26 319** |

Les données ne sont pas dans le dépôt, mais dans un seul fichier à télécharger : **[data.zip](https://github.com/baptou-lefou/web_mining_project/releases/latest/download/data.zip)** (1,1 Go). Son contenu est décrit dans le [README des données](data/README.md).

---

## Méthode

### Scraping

- `requests` pour interroger les API, `BeautifulSoup` pour lire les pages Wikipédia ;
- un artiste est retrouvé **grâce à une de ses chansons** (titre, artiste et durée), car plusieurs artistes peuvent porter le même nom ;
- dans le doute, le morceau est laissé de côté ;
- des pauses entre les requêtes, et une collecte interrompue reprend où elle en était.

### Text Mining

- **10 variables directes** : débit, nombre de mots, répétitions, sentiment, place du chant… ;
- **prétraitement** avec NLTK : nettoyage, tokenisation, mots vides, lemmatisation, filtrage par fréquence ;
- **trois représentations comparées** : TF-IDF (réduit par SVD), Doc2Vec et BERT, avec et sans fine-tuning.

### Link Analysis

- **graphe non orienté** : 4 734 artistes, reliés à leurs 20 artistes les plus similaires, soit 80 577 liens ;
- **cinq mesures** : degree, closeness, betweenness, clustering et communautés (Louvain) ;
- **DeepWalk** : un vecteur par artiste, appris sur des promenades au hasard dans le graphe ;
- visualisation avec **Gephi**.

### Modélisation

- trois modèles comparés pour la baseline : la moyenne, Random Forest et **XGBoost**, le meilleur ;
- 80 % des chansons pour l'entraînement et 20 % pour le test, **sans artiste principal commun aux deux** ;
- validation croisée en 5 plis pour tous les choix, et test réservé à la baseline et au modèle final ;
- TF-IDF et Doc2Vec réappris dans chaque pli, pour éviter toute fuite de données.

---

## Lancer le projet

### Installation

Il faut [Git](https://git-scm.com/) et [uv](https://docs.astral.sh/uv/), qui installe lui-même Python 3.11 et les bibliothèques.

```bash
git clone https://github.com/baptou-lefou/web_mining_project.git
cd web_mining_project
uv sync
```

Télécharger ensuite les données, **[data.zip](https://github.com/baptou-lefou/web_mining_project/releases/latest/download/data.zip)** (1,1 Go), les placer à la racine du projet, puis les décompresser dans `data/` :

```bash
uv run python -m zipfile -e data.zip data
```

Le dossier `data/` doit alors contenir `1_raw/`, `2_clean/`, `3_scraped/`, etc.

### Tout relancer

```bash
uv run python src/main.py          # toutes les étapes, sauf les collectes : environ 50 min
uv run python src/main.py clean    # une seule étape
```

Trois calculs longs ne sont pas refaits, car leurs résultats sont fournis : les vecteurs de BERT, son fine-tuning (environ 2 h sur une carte graphique de 6 Go) et les scores des textes (environ 40 min).

<details>
<summary>Refaire aussi ces trois calculs</summary>

Supprimer d'abord ces fichiers, puis relancer `src/main.py` :
- `lyrics_bert.parquet`, `biographies_bert.parquet` et `lyrics_bert_finetuned.parquet` dans `data/6_text_mining/` ;
- `fold_scores.csv` dans `results/8_experiments/baseline_vs_texts/`.

</details>

<details>
<summary>Refaire les collectes sur le web (environ 22 h)</summary>

Ce n'est pas nécessaire : les fichiers collectés sont déjà dans `data.zip`. Sinon, copier `api_keys.example.txt` sous le nom `api_keys.txt`, le remplir, puis lancer dans cet ordre :

```bash
uv run python src/main.py lrclib          # 13 à 14 h
uv run python src/main.py lyrics_filter   # 1 à 2 min : choix des chansons
uv run python src/main.py listenbrainz    # environ 4 h
uv run python src/main.py wikipedia       # environ 4 h
```

</details>

---

## Index des scripts

| Partie | Script | Rôle |
|---|---|---|
| 1. Exploration | `explore.py` | Télécharge et décrit le jeu de données Spotify |
| 2. Nettoyage | `clean.py` | Retire les doublons et les lignes inutilisables |
| 3. Scraping | `lrclib.py` | Collecte les paroles |
| | `lyrics_filter.py` | Garde les paroles en anglais et les instrumentaux |
| | `listenbrainz.py` | Identifie les artistes et collecte leurs artistes similaires |
| | `wikipedia.py` | Collecte les pages Wikipédia, trouvées grâce à Wikidata |
| 4. Jeu commun | `common_dataset.py` | Garde les chansons présentes partout et fixe le train et le test |
| 5. Variables | `lyrics_features.py` | Nettoie les paroles et calcule les 10 variables |
| 6. Text Mining | `lyrics_preprocessing.py` | Prétraite les paroles |
| | `lyrics_tfidf.py`, `lyrics_doc2vec.py` | Créent les vecteurs TF-IDF et Doc2Vec |
| | `bert_vectors.py` | Crée les vecteurs BERT des paroles et des biographies |
| | `lyrics_bert_finetuned.py` | Fine-tune BERT sur la danceability |
| 7. Link Analysis | `artist_graph.py` | Crée le graphe des artistes |
| | `graph_measures.py` | Calcule les cinq mesures |
| | `deepwalk.py` | Apprend un vecteur par artiste |
| 8. Expériences | `baseline.py` | Entraîne et règle la baseline |
| | `baseline_vs_lyrics_features.py` | Mesure l'apport des 10 variables |
| | `baseline_vs_texts.py` | Compare TF-IDF, Doc2Vec et BERT |
| | `baseline_vs_graph.py` | Mesure l'apport du graphe |
| | `final_model.py` | Prédit les chansons du test et classe les variables |

---

## Structure du dépôt

Les dossiers de `src/`, `data/` et `results/` portent les mêmes numéros.

```text
web_mining_project/
│
├── src/
│   ├── main.py                 # lance une étape, ou tout
│   ├── p1_load_explore/        # exploration du jeu de données Spotify
│   ├── p2_clean/               # nettoyage
│   ├── p3_scraping/            # collectes sur le web
│   ├── p4_common_dataset/      # morceaux communs à toutes les sources
│   ├── p5_features/            # 10 variables des paroles
│   ├── p6_text_mining/         # TF-IDF, Doc2Vec et BERT
│   ├── p7_link_analysis/       # graphe, mesures et DeepWalk
│   ├── p8_experiments/         # baseline, comparaisons et modèle final
│   └── outils/                 # fonctions communes : configuration, évaluation, figures…
│
├── data/                       # données de chaque partie, à installer avec data.zip
├── results/                    # tableaux, figures et explications de chaque partie
├── gephi/                      # nœuds, liens, projets et images du graphe
│
├── rapport_MLSMM2153_group_11.pdf
├── pyproject.toml              # version de Python et bibliothèques
├── uv.lock                     # versions exactes des bibliothèques
└── LICENSE
```

---

## Documentation

Chaque partie a son propre README, avec les choix, les fonctions, les fichiers et les résultats :

[1. Exploration](results/1_exploration/README.md) ·
[2. Nettoyage](results/2_cleaning/README.md) ·
[3. Scraping](results/3_scraping/README.md) ·
[4. Jeu commun](results/4_common_dataset/README.md) ·
[5. Variables des paroles](results/5_features/lyrics/README.md) ·
[6. Paroles](results/6_text_mining/lyrics/README.md) et [biographies](results/6_text_mining/biographies/README.md) ·
[7. Link Analysis](results/7_link_analysis/README.md) ·
[8. Expériences](results/8_experiments/README.md)

---

## Limites

- **La danceability vient du son**, que ni les paroles ni les liens entre artistes ne décrivent directement.
- **Le jeu commun favorise les artistes connus et anglophones**, car il faut des paroles en anglais et une page Wikipédia en anglais.
- **Le graphe décrit l'artiste, pas la chanson** : toutes les chansons d'un artiste reçoivent les mêmes valeurs.
- **Les réglages de XGBoost sont ceux de la baseline** : une nouvelle recherche aurait pu améliorer les modèles enrichis.

---

## Licence et cadre académique

Ce dépôt a été réalisé **dans un but uniquement académique**, pour le cours de Web Mining de l'UCLouvain.

La licence MIT ([LICENSE](LICENSE)) ne couvre que le code. Les paroles et les textes de Wikipédia appartiennent à leurs auteurs : voir le [README des données](data/README.md).

Notre usage de l'IA générative est décrit dans la déclaration placée au début du [rapport](rapport_MLSMM2153_group_11.pdf).
