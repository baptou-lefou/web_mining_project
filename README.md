# Web Mining Project — Prédiction de la danceability

Projet de Web Mining réalisé par Baptiste, Jean et Martin.

## 1. Objectif

L'objectif est de prédire la **danceability** d'un morceau Spotify (score compris entre 0 et 1) à partir de ses métadonnées, puis de mesurer si des informations collectées sur le Web améliorent cette prédiction.

La variable cible est `danceability`. Les autres variables audio calculées par Spotify (tempo, énergie, valence, etc.) ainsi que `popularity` sont volontairement exclues des variables explicatives de référence.

## 2. Déroulement du projet

| Étape | Description | État |
|---|---|---|
| 1. Exploration | Télécharger et analyser le dataset Spotify de Kaggle. | Réalisé |
| 2. Nettoyage | Supprimer les observations manquantes, les durées aberrantes et les doublons ; identifier l'artiste principal. | Réalisé |
| 3. Scraping | Collecter les paroles (LRCLIB), l'identité des artistes et les artistes similaires (ListenBrainz), puis leurs pages Wikipédia, trouvées grâce à Wikidata. | Réalisé |
| 4. Jeu commun | Garder les 26 319 morceaux présents dans toutes les sources et fixer le découpage train / test. | Réalisé |
| 5. Variables | Calculer des métriques directement sur les données collectées (paroles : volume, répétition, sentiment, rythme…). | Paroles réalisées |
| 6. Text Mining | Préparer les textes, puis les transformer en variables explicatives (paroles, biographies Wikipédia). | Paroles : prétraitement, TF-IDF, Doc2Vec, BERT et BERT fine-tuné réalisés. Biographies : BERT réalisé |
| 7. Link Analysis | Relier les artistes qui se ressemblent dans un graphe, calculer la place de chacun (in-degree, PageRank, betweenness, closeness, communautés), puis apprendre un vecteur par artiste avec DeepWalk. | Réalisé : [le graphe et ses mesures](results/7_link_analysis/README.md) |
| 8. Expériences | Entraîner la baseline (durée, genre Spotify, caractère explicite), puis lui comparer les modèles enrichis selon le même protocole, et prédire enfin les chansons du test avec le meilleur modèle. | Réalisé pour les paroles, les biographies et le graphe : [tous les résultats](results/8_experiments/README.md) |

Ces numéros sont ceux des dossiers de `src/`, `data/` et `results/`.

## 3. Dataset et préparation

Source : [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).

Le dataset brut contient 114 000 lignes. Le nettoyage conserve 81 186 morceaux et 17 647 noms d'artistes principaux distincts. Le fichier nettoyé contient notamment `track_id`, `artists`, `main_artist`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre` et `danceability`.

Les scripts correspondants sont `src/p1_load_explore/explore.py` et `src/p2_clean/clean.py`.

La modélisation porte sur les **26 319 morceaux présents dans toutes les sources** (paroles anglaises ou instrumental, page Wikipédia de l'artiste, artiste identifié dans ListenBrainz). Voir [le jeu commun](results/4_common_dataset/README.md).

## 4. Modèle de référence (baseline)

Les trois variables explicatives initiales sont `duration_ms`, `explicit` et `track_genre`. Trois modèles sont comparés : Dummy Regressor (moyenne du train), Random Forest et XGBoost.

La séparation train/test est groupée par artiste principal (environ 80/20) et stratifiée sur la cible. Une validation croisée groupée en cinq plis sur le train sert à sélectionner les hyperparamètres et le modèle selon la RMSE moyenne. Le test reste réservé à l'évaluation finale.

Indicateurs :
- **MAE** : moyenne des erreurs absolues ; plus faible = meilleur.
- **RMSE** : racine de la moyenne des erreurs au carré ; pénalise davantage les grandes erreurs.
- **R²** : coefficient de détermination ; plus élevé = meilleur, avec 1 pour une prédiction parfaite.

Les résultats et paramètres sont enregistrés dans `results/8_experiments/baseline/`. Le script est `src/p8_experiments/baseline.py`.

## 5. Les données collectées sur le web

| Source | Ce qu'elle apporte | Comment on l'interroge |
|---|---|---|
| **LRCLIB** | Les paroles, avec le moment où chaque ligne est chantée | API |
| **ListenBrainz** | L'identifiant unique de chaque artiste, sa fiche, ses écoutes et les artistes similaires | API |
| **Wikidata** | Le lien entre cet identifiant et la bonne page Wikipédia | Requête SPARQL |
| **Wikipédia** | La biographie, les genres, l'origine et les catégories de l'artiste | Page HTML, lue avec BeautifulSoup |

**Le principe** : un nom d'artiste ne suffit pas, car plusieurs artistes peuvent porter le même. On retrouve donc l'artiste à partir d'une de ses chansons, dont le titre, l'artiste et la durée doivent concorder. Dans le doute, le morceau est laissé de côté : aucune donnée n'est inventée.

| Étape | Morceaux restants |
|---|---:|
| Table nettoyée | 81 186 |
| Paroles en anglais, ou instrumental (LRCLIB) | 35 958 |
| Artiste identifié (ListenBrainz) | 31 644 |
| Page Wikipédia en anglais : **le jeu commun** | **26 319** |

Chaque site est interrogé avec des pauses entre les requêtes, et une collecte interrompue reprend où elle en était. Le détail est dans le [README de la partie 3](results/3_scraping/README.md).

Les données sont partagées sur Git, sauf les pages Wikipédia entières (278 Mo, trop lourd pour GitHub). Les adresses des pages sont conservées dans `artists_wikipedia.csv`, pour citer les textes.

## 6. Exploitation et hypothèses à tester

Les informations Wikipédia peuvent apporter un contexte musical complémentaire au genre Spotify : sous-genres, période d'activité, instruments.

Le Link Analysis s'appuie sur les artistes similaires de ListenBrainz (voir le [README de la partie 7](results/7_link_analysis/README.md)). L'in-degree, le PageRank et les autres mesures aident la baseline, mais n'ajoutent rien aux paroles. DeepWalk, lui, améliore le meilleur modèle : sa RMSE passe de 0,1233 à 0,1213 en validation croisée.

Expériences proposées : baseline seule, baseline + métadonnées Wikipédia, baseline + texte, baseline + réseau, puis combinaison des enrichissements. Les expériences devront conserver la même population de test et la même séparation groupée ; les données manquantes seront gérées explicitement. Les transformations apprises (vocabulaire, imputations, etc.) seront ajustées uniquement sur le train de chaque pli. Le périmètre de construction du graphe devra être explicité pour éviter de confondre une évaluation inductive avec une évaluation transductive.

Les deux premières expériences Wikipédia (métadonnées et biographies) ont été retirées : elles portaient sur l'ancienne population de 81 186 morceaux. Leur code et leurs résultats restent dans l'historique Git. Les biographies sont maintenant analysées avec BERT sur le jeu commun : voir [le text mining des biographies](results/6_text_mining/biographies/README.md).

## 7. Reproduire le projet

Depuis la racine du dépôt, avec Git et `uv` installés :

```bash
uv sync
uv run python src/main.py          # toutes les étapes, sauf les collectes
uv run python src/main.py clean    # une seule étape
```

Les collectes sur le web se lancent à part, dans cet ordre :

```bash
uv run python src/main.py lrclib          # 13 à 14 h
uv run python src/main.py lyrics_filter   # 1 à 2 min : choix des chansons
uv run python src/main.py listenbrainz    # environ 4 h
uv run python src/main.py wikipedia       # environ 4 h
```

Il n'est pas nécessaire de les relancer : les fichiers collectés sont déjà dans le dépôt. Pour le faire quand même, il faut copier `api_keys.example.txt` sous le nom `api_keys.txt` et le remplir.

## 8. Organisation du dépôt

```text
src/
  main.py                       # lance une étape ou tout (sauf les collectes)
  p1_load_explore/              # téléchargement et exploration du dataset Spotify
  p2_clean/                     # nettoyage du dataset Spotify
  p3_scraping/                  # collectes (lrclib, listenbrainz, wikipedia) et choix des chansons
  p4_common_dataset/            # morceaux communs à toutes les sources, train / test
  p5_features/                  # nettoyage des paroles, puis variables tirées directement d'elles
  p6_text_mining/               # préparation des textes, vecteurs TF-IDF, Doc2Vec et BERT, fine-tuning de BERT
  p7_link_analysis/             # graphe des artistes, ses mesures et DeepWalk
  p8_experiments/               # la baseline, puis ce qu'apportent les 10 variables, les textes et le graphe, et les prédictions finales
  outils/                       # configuration, modèles, évaluation, figures et fonctions communes
data/                          # 1_raw, 2_clean, 3_scraped, 4_common_dataset, 5_features, 6_text_mining, 7_link_analysis
results/                       # même numérotation que src/
gephi/                         # graphe des artistes : nœuds, flèches et projet Gephi
rapport_MLSMM2153_group_11.pdf # rapport (seul le PDF est dans Git, pas les fichiers LaTeX)
Enonce - Projet Web Mining*.pdf  # énoncé du projet
pyproject.toml                 # dépendances Python
uv.lock                        # versions des dépendances
```

### CSV ou Parquet ?

Les fichiers de `data/` utilisent deux formats, selon ce qu'ils contiennent :

| Format | Pour quoi | Exemples |
|---|---|---|
| **CSV** | Les tables qu'on veut ouvrir et lire | `clean_dataset_spotify.csv`, `common_dataset.csv`, `artists_wikipedia.csv`, `lyrics_features.csv` |
| **Parquet** | Les textes longs et les vecteurs | `lyrics_clean.parquet`, `lyrics_tfidf.parquet`, `lyrics_doc2vec.parquet`, `lyrics_bert.parquet` |

- **Le CSV est lisible par tout le monde** : il s'ouvre dans VS Code, Excel ou GitHub, sans écrire de code. Pour une petite table, Parquet ne ferait presque rien gagner.
- **Parquet compresse les données** : c'est utile pour les paroles et les vecteurs, car GitHub refuse les fichiers de plus de 100 Mo.
- **Parquet garde les textes vides** : dans un CSV, un texte vide est relu comme une valeur manquante. Or nos scripts reconnaissent un instrumental à son texte vide : avec un CSV, ils le prendraient pour une chanson.
- **On ne perd rien en lisibilité** : des paroles sur plusieurs lignes, ou 1 000 colonnes de nombres, ne se lisent pas à l'œil dans un CSV.

Les expériences réalisées sont documentées dans le [README de la partie 8](results/8_experiments/README.md).
