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
| 3. Scraping | Collecter les paroles (LRCLIB), les métadonnées et relations des artistes (ListenBrainz, MusicBrainz) et leurs pages Wikipédia. | Réalisé |
| 4. Jeu commun | Garder les 23 690 morceaux présents dans toutes les sources et fixer le découpage train / test. | Réalisé |
| 5. Variables | Calculer des métriques directement sur les données collectées (paroles : volume, répétition, sentiment, rythme…). | Paroles réalisées |
| 6. Text Mining | Préparer les textes, puis les transformer en variables explicatives (paroles, biographies Wikipédia). | Paroles : prétraitement, TF-IDF, Doc2Vec, BERT et BERT fine-tuné réalisés. Biographies : BERT réalisé |
| 7. Link Analysis | Construire les graphes de relations et calculer des indicateurs de réseau. | À réaliser |
| 8. Expériences | Entraîner la baseline (durée, genre Spotify, caractère explicite), puis lui comparer les modèles enrichis selon le même protocole. | Réalisé pour les paroles et les biographies, seules puis réunies dans un modèle complet : [tous les résultats en un tableau](results/8_experiments/README.md). Link Analysis à venir |

Ces numéros sont ceux des dossiers de `src/`, `data/` et `results/`.

## 3. Dataset et préparation

Source : [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).

Le dataset brut contient 114 000 lignes. Le nettoyage conserve 81 186 morceaux et 17 647 noms d'artistes principaux distincts. Le fichier nettoyé contient notamment `track_id`, `artists`, `main_artist`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre` et `danceability`.

Les scripts correspondants sont `src/p1_load_explore/explore.py` et `src/p2_clean/clean.py`.

La modélisation porte sur les **23 690 morceaux présents dans toutes les sources** (paroles anglaises ou instrumental, page Wikipédia de l'artiste, artiste identifié dans ListenBrainz). Voir [le jeu commun](results/4_common_dataset/README.md).

## 4. Modèle de référence (baseline)

Les trois variables explicatives initiales sont `duration_ms`, `explicit` et `track_genre`. Trois modèles sont comparés : Dummy Regressor (moyenne du train), Random Forest et XGBoost.

La séparation train/test est groupée par artiste principal (environ 80/20) et stratifiée sur la cible. Une validation croisée groupée en cinq plis sur le train sert à sélectionner les hyperparamètres et le modèle selon la RMSE moyenne. Le test reste réservé à l'évaluation finale.

Indicateurs :
- **MAE** : moyenne des erreurs absolues ; plus faible = meilleur.
- **RMSE** : racine de la moyenne des erreurs au carré ; pénalise davantage les grandes erreurs.
- **R²** : coefficient de détermination ; plus élevé = meilleur, avec 1 pour une prédiction parfaite.

Les résultats et paramètres sont enregistrés dans `results/8_experiments/baseline/`. Le script est `src/p8_experiments/baseline.py`.

## 5. Enrichissement Wikipédia


Le script `src/p3_scraping/wikipedia.py` utilise Requests pour télécharger les pages HTML et BeautifulSoup pour en extraire les informations. Il traite les noms d'artistes principaux uniques afin d'éviter les requêtes répétées pour chaque morceau.

Le pipeline comprend la recherche d'une page candidate, la vérification heuristique de l'identité et du contexte musical, l'extraction de l'infobox et du texte introductif, puis la sauvegarde progressive dans SQLite. Le scraper respecte les restrictions de crawling et espace les requêtes. Les cas non identifiés sont conservés sans inventer de données.

### Bilan de la collecte (16 décembre 2026)

| Indicateur | Résultat |
|---|---:|
| Artistes traités | 17 647 |
| Correspondances automatiques | 7 287 (41,29 %) |
| Morceaux couverts | 44 899 (55,30 %) |

Une correspondance automatique n'est pas une validation manuelle. La couverture est inégale, notamment pour les noms non latins. Les liens entre artistes ne sont pas collectés sur Wikipédia : ils viennent de ListenBrainz.

### Fichiers produits

Dans `data/3_scraped/wikipedia/` :

- `artists_wikipedia.parquet` : données tabulaires des artistes, destinées à l'analyse Python.
- `artists_wikipedia.csv` : export lisible et consultable.
- `checkpoint.sqlite3` : sauvegarde de la collecte et reprise après interruption.

Les données sont partagées sur Git, sauf `artist_relationships.csv` (287 Mo, trop lourd pour GitHub) : la même table est dans `data/3_scraped/listenbrainz/parquet/`. Les URL Wikipédia sont conservées pour la traçabilité et l'attribution des textes ; respecter les conditions de réutilisation applicables en cas de redistribution.

## 6. Exploitation et hypothèses à tester

Les informations Wikipédia peuvent apporter un contexte musical complémentaire au genre Spotify : sous-genres, période d'activité, instruments, caractéristiques lexicales de l'introduction.

Le Link Analysis vise à distinguer les relations ListenBrainz (artistes similaires, membres, collaborations, etc.) des co-crédits Spotify obtenus à partir de la colonne `artists`. Des indicateurs comme le degré ou le PageRank pourront être testés comme variables explicatives. Leur utilité pour la danceability n'est pas présumée : elle doit être mesurée.

Expériences proposées : baseline seule, baseline + métadonnées Wikipédia, baseline + texte, baseline + réseau, puis combinaison des enrichissements. Les expériences devront conserver la même population de test et la même séparation groupée ; les données manquantes seront gérées explicitement. Les transformations apprises (vocabulaire, imputations, etc.) seront ajustées uniquement sur le train de chaque pli. Le périmètre de construction du graphe devra être explicité pour éviter de confondre une évaluation inductive avec une évaluation transductive.

Les deux premières expériences Wikipédia (métadonnées et biographies) ont été retirées : elles portaient sur l'ancienne population de 81 186 morceaux. Leur code et leurs résultats restent dans l'historique Git. Les biographies sont maintenant analysées avec BERT sur le jeu commun : voir [le text mining des biographies](results/6_text_mining/biographies/README.md).

## 7. Reproduire le projet

Depuis la racine du dépôt, avec Git et `uv` installés :

```bash
uv sync
uv run python src/main.py          # toutes les étapes, sauf les collectes
uv run python src/main.py clean    # une seule étape
```

Collecte Wikipédia :

```bash
uv run python src/p3_scraping/wikipedia.py --limit 50
uv run python src/p3_scraping/wikipedia.py --all
```

La collecte complète peut être longue. Elle reprend automatiquement les artistes non encore traités à partir de la sauvegarde SQLite. Ne pas supprimer le checkpoint pour reprendre une collecte interrompue. Il n'est pas nécessaire de relancer le scraping si les fichiers complets sont déjà disponibles.

## 8. Organisation du dépôt

```text
src/
  main.py                       # lance une étape ou tout (sauf les collectes)
  p1_load_explore/              # téléchargement et exploration du dataset Spotify
  p2_clean/                     # nettoyage du dataset Spotify
  p3_scraping/                  # collectes : lrclib, listenbrainz, wikipedia
  p4_common_dataset/            # tri des paroles, morceaux communs à toutes les sources, train / test
  p5_features/                  # variables tirées directement des données (métriques des paroles)
  p6_text_mining/               # préparation des textes, vecteurs TF-IDF, Doc2Vec et BERT, fine-tuning de BERT
  p7_link_analysis/             # graphe d'artistes (à venir)
  p8_experiments/               # la baseline, puis ce qu'apportent les 12 variables et les textes
  outils/                       # configuration, modèles, évaluation, figures et fonctions communes
scripts/                       # tests des API, lancés une fois (hors pipeline)
data/                          # 1_raw, 2_clean, 3_scraped, 4_common_dataset, 5_features, 6_text_mining
results/                       # même numérotation que src/
rapport_MLSMM2153_group_x.pdf  # rapport (seul le PDF est dans Git, pas les fichiers LaTeX)
Enonce - Projet Web Mining*.pdf  # énoncé du projet
pyproject.toml                 # dépendances Python
uv.lock                        # versions des dépendances
```

### CSV ou Parquet ?

Les fichiers de `data/` utilisent deux formats, selon ce qu'ils contiennent :

| Format | Pour quoi | Exemples |
|---|---|---|
| **CSV** | Les petites tables qu'on veut ouvrir et lire | `clean_dataset_spotify.csv`, `common_dataset.csv`, `lyrics_features.csv` |
| **Parquet** | Les textes longs et les vecteurs | `lyrics_clean.parquet`, `lyrics_tfidf.parquet`, `lyrics_doc2vec.parquet`, `lyrics_bert.parquet` |

- **Le CSV est lisible par tout le monde** : il s'ouvre dans VS Code, Excel ou GitHub, sans écrire de code. Pour une petite table, Parquet ne ferait presque rien gagner.
- **Parquet compresse les données** : c'est utile pour les paroles et les vecteurs, car GitHub refuse les fichiers de plus de 100 Mo.
- **Parquet garde les textes vides** : dans un CSV, un texte vide est relu comme une valeur manquante. Or nos scripts reconnaissent un instrumental à son texte vide : avec un CSV, ils le prendraient pour une chanson.
- **On ne perd rien en lisibilité** : des paroles sur plusieurs lignes, ou 1 000 colonnes de nombres, ne se lisent pas à l'œil dans un CSV.

Les données collectées sur ListenBrainz et Wikipédia existent dans les deux formats.

Les expériences réalisées sont documentées dans le [README de la partie 8](results/8_experiments/README.md).
