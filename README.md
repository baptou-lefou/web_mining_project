# Web Mining Project — Prédiction de la danceability

Projet de Web Mining réalisé par Baptiste et Martin.

## 1. Objectif

L'objectif est de prédire la **danceability** d'un morceau Spotify (score compris entre 0 et 1) à partir de ses métadonnées, puis de mesurer si des informations collectées sur le Web améliorent cette prédiction.

La variable cible est `danceability`. Les autres variables audio calculées par Spotify (tempo, énergie, valence, etc.) ainsi que `popularity` sont volontairement exclues des variables explicatives de référence.

## 2. Déroulement du projet

| Étape | Description | État |
|---|---|---|
| 1. Exploration | Télécharger et analyser le dataset Spotify de Kaggle. | Réalisé |
| 2. Nettoyage | Supprimer les observations manquantes, les durées aberrantes et les doublons ; identifier l'artiste principal. | Réalisé |
| 3. Baseline | Entraîner des modèles à partir de la durée, du genre Spotify et du caractère explicite du morceau. | Réalisé |
| 4. Scraping Wikipédia | Collecter les caractéristiques, introductions biographiques et liens musicaux des artistes. | Collecte réalisée |
| 5. Audit Wikipédia | Mesurer la couverture, les données manquantes et la cohérence des fichiers. | Réalisé |
| 5b. Métadonnées Wikipédia | Préparer les variables et comparer XGBoost à la baseline. | Script prêt ; contrôle et entraînement à exécuter |
| 6. Text Mining | Transformer les textes collectés en variables explicatives ; exploiter les paroles LRCLIB selon leur disponibilité. | À intégrer et évaluer |
| 7. Link Analysis | Construire les graphes de relations et calculer des indicateurs de réseau. | À réaliser |
| 8. Évaluation | Comparer les modèles enrichis à la baseline selon le même protocole. | À réaliser |

## 3. Dataset et préparation

Source : [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).

Le dataset brut contient 114 000 lignes. Le nettoyage conserve 81 186 morceaux et 17 647 noms d'artistes principaux distincts. Le fichier nettoyé contient notamment `track_id`, `artists`, `main_artist`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre` et `danceability`.

Les scripts correspondants sont `src/p1_explore.py` et `src/p2_clean.py`.

## 4. Modèle de référence (baseline)

Les trois variables explicatives initiales sont `duration_ms`, `explicit` et `track_genre`. Trois modèles sont comparés : Dummy Regressor (moyenne du train), Random Forest et XGBoost.

La séparation train/test est groupée par artiste principal (environ 80/20) et stratifiée sur la cible. Une validation croisée groupée en cinq plis sur le train sert à sélectionner les hyperparamètres et le modèle selon la RMSE moyenne. Le test reste réservé à l'évaluation finale.

Indicateurs :
- **MAE** : moyenne des erreurs absolues ; plus faible = meilleur.
- **RMSE** : racine de la moyenne des erreurs au carré ; pénalise davantage les grandes erreurs.
- **R²** : coefficient de détermination ; plus élevé = meilleur, avec 1 pour une prédiction parfaite.

Les résultats et paramètres des expériences sont disponibles dans `results/3_experiments/`. Le script est `src/p3_experiments.py`.

## 5. Enrichissement Wikipédia

Le script `src/scrapping/wikipedia/wikipedia_artists.py` utilise Requests pour télécharger les pages HTML et BeautifulSoup pour en extraire les informations. Il traite les noms d'artistes principaux uniques afin d'éviter les requêtes répétées pour chaque morceau.

Le pipeline comprend la recherche d'une page candidate, la vérification heuristique de l'identité et du contexte musical, l'extraction de l'infobox et du texte introductif, l'extraction de relations candidates, puis la sauvegarde progressive dans SQLite. Le scraper respecte les restrictions de crawling et espace les requêtes. Les cas non identifiés sont conservés sans inventer de données.

### Bilan de la collecte (16 décembre 2026)

| Indicateur | Résultat |
|---|---:|
| Artistes traités | 17 647 |
| Correspondances automatiques | 7 287 (41,29 %) |
| Morceaux couverts | 44 899 (55,30 %) |
| Relations candidates | 7 805 |
| Relations vérifiées | 0 |

Une correspondance automatique n'est pas une validation manuelle. La couverture est inégale, notamment pour les noms non latins. Les liens candidats peuvent pointer vers des pages qui ne représentent pas des artistes ; ils doivent être filtrés avant leur utilisation dans un graphe d'artistes.

### Fichiers produits

Dans `data/3_scraped_data/wikipedia/` :

- `artists_wikipedia.parquet` : données tabulaires des artistes, destinées à l'analyse Python.
- `artists_wikipedia.csv` : export lisible et consultable.
- `artist_links.csv` : relations candidates avec leur type et les URL sources/cibles.
- `checkpoint.sqlite3` : sauvegarde de la collecte et reprise après interruption.

L'audit `src/scrapping/wikipedia/wikipedia_audit.py` produit `summary.json`, `field_coverage.csv` et `relation_counts.csv` dans `results/4_wikipedia_audit/`. Il contrôle la couverture, les valeurs manquantes et la cohérence des exports, sans lancer de nouvelle collecte.

Les données volumineuses sont exclues de Git par `.gitignore`. Elles doivent être générées localement ou transmises entre les membres du groupe. Les URL Wikipédia sont conservées pour la traçabilité et l'attribution des textes ; respecter les conditions de réutilisation applicables en cas de redistribution.

## 6. Exploitation et hypothèses à tester

Les informations Wikipédia peuvent apporter un contexte musical complémentaire au genre Spotify : sous-genres, période d'activité, instruments, caractéristiques lexicales de l'introduction et informations de réseau.

Le Link Analysis vise à distinguer les liens Wikipédia (membres, affiliations, etc.) des co-crédits Spotify obtenus à partir de la colonne `artists`. Des indicateurs comme le degré ou le PageRank pourront être testés comme variables explicatives. Leur utilité pour la danceability n'est pas présumée : elle doit être mesurée.

Expériences proposées : baseline seule, baseline + métadonnées Wikipédia, baseline + texte, baseline + réseau, puis combinaison des enrichissements. Les expériences devront conserver la même population de test et la même séparation groupée ; les données manquantes seront gérées explicitement. Les transformations apprises (vocabulaire, imputations, etc.) seront ajustées uniquement sur le train de chaque pli. Le périmètre de construction du graphe devra être explicité pour éviter de confondre une évaluation inductive avec une évaluation transductive.

### Première expérience : métadonnées Wikipédia (`wikipedia_metadata`)

Le script `src/p3_wikipedia.py` prépare 32 variables supplémentaires : 17 indicateurs de familles musicales, 8 indicateurs d'instruments, l'année de début, un indicateur de correspondance et 5 indicateurs de disponibilité des rubriques. Les mots-clés sont définis à l'avance, sans apprentissage sur le test. Les indicateurs ne sont pas une classification exhaustive des genres ni des instruments : 0 signifie « mot-clé non détecté », et une rubrique inconnue reste manquante (NaN). L'origine, les labels et les professions ne sont représentés à ce stade que par leur disponibilité, pour éviter des milliers de catégories hétérogènes.

La jointure gauche sur `main_artist` conserve toutes les chansons et leur ordre. Le script contrôle les clés, les effectifs par artiste et les identifiants ainsi que les valeurs cibles du test enregistré dans la baseline. Les noms, URL, nombre de morceaux et statistiques de la cible ne sont pas des variables explicatives. XGBoost gère les valeurs numériques manquantes et réutilise le pipeline, les hyperparamètres candidats et le protocole de validation croisée de Baptiste. Le genre Spotify est encodé dans le pipeline de chaque pli. Le test doit rester réservé à l'évaluation finale ; la sélection des enrichissements doit se faire selon la RMSE en validation croisée.

```bash
uv run python src/p3_wikipedia.py --check-only
uv run python src/p3_wikipedia.py
```

La première commande génère `results/4_wikipedia_audit/feature_preparation.json` sans entraîner de modèle. La deuxième entraîne et évalue XGBoost et enregistre ses résultats dans `results/3_experiments/wikipedia_metadata/` ainsi que dans la table commune des expériences. Elle ne modifie pas les résultats de la baseline. Le gain de performance reste à mesurer. La couverture Wikipédia peut elle-même constituer un signal ; une expérience supplémentaire avec les seuls indicateurs de disponibilité permettra de distinguer ce signal de l'apport du contenu musical.

## 7. Reproduire le projet

Depuis la racine du dépôt, avec Git et `uv` installés :

```bash
uv sync
uv run python src/p1_explore.py
uv run python src/p2_clean.py
uv run python src/p3_experiments.py
```

Sur une branche contenant le scraper Wikipédia et l'audit :

```bash
uv run python src/scrapping/wikipedia/wikipedia_artists.py --limit 50
uv run python src/scrapping/wikipedia/wikipedia_artists.py --all
uv run python src/scrapping/wikipedia/wikipedia_audit.py
```

La collecte complète peut être longue. Elle reprend automatiquement les artistes non encore traités à partir de la sauvegarde SQLite. Ne pas supprimer le checkpoint pour reprendre une collecte interrompue. Il n'est pas nécessaire de relancer le scraping si les fichiers complets sont déjà disponibles.

## 8. Organisation du dépôt

```text
src/
  p1_explore.py
  p2_clean.py
  p3_experiments.py
  p3_wikipedia.py               # première expérience enrichie
  outils/                       # configuration, modèles et fonctions communes
  scrapping/
    lrclib/                     # collecte des paroles
    wikipedia/                  # scraper et audit Wikipédia
data/                          # données locales ignorées par Git
results/                       # résultats et statistiques des expériences
pyproject.toml                 # dépendances Python
uv.lock                        # versions des dépendances
```

Ce README décrit les étapes existantes et les expériences prévues. Les résultats des modèles enrichis seront ajoutés après leur exécution et leur validation.
