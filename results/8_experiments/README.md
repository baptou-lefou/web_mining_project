# Partie 8 : expériences de modélisation

> **En bref** : on prédit la **danceability** d'un morceau à partir d'un jeu de variables, avec plusieurs modèles réglés en validation croisée, puis on mesure leur erreur sur des morceaux jamais vus. Une **expérience** = un jeu de variables. La baseline n'utilise que les métadonnées Spotify. Les expériences suivantes y ajouteront les variables tirées des données du web (parties 5 à 7), avec **exactement les mêmes morceaux et le même protocole**, pour mesurer ce qu'elles apportent.

| | |
|---|---|
| **Scripts** | Dans `src/p8_experiments/`, à lancer dans cet ordre : `baseline.py`, `baseline_vs_lyrics_features.py`, puis `baseline_vs_lyrics_tfidf.py`, `baseline_vs_lyrics_doc2vec.py` et `baseline_vs_lyrics_bert.py`. Les modèles sont dans `src/outils/models.py` |
| **Lancement** | `uv run python src/p8_experiments/baseline.py`, et de même pour les autres |
| **Besoin** | Le jeu commun à toutes les sources (partie 4). S'il manque, le script s'arrête avec un message qui dit de lancer `p4_common_dataset/common_dataset.py` |
| **Entrée** | `data/4_common_dataset/common_dataset.csv` (23 690 morceaux, avec leur découpage train / test) |
| **Sorties** | `results/8_experiments/<expérience>/` et `results/8_experiments/experiments_table.csv` |

---

## Déroulement

```
run_all_experiments()
 └─ pour chaque expérience de config.FEATURE_SETS (la baseline en premier) :
     run_experiment(nom)
      ├─ choix des modèles (3 pour la baseline, XGBoost seul ensuite)
      ├─ load_dataset()                 lecture du jeu commun
      ├─ evaluate_models(...)
      │   ├─ make_split(...)            train / test, relus dans la colonne split
      │   └─ pour chaque modèle :       recherche aléatoire en CV sur le train,
      │                                 puis mesure sur le test
      ├─ affichage des résultats
      └─ save_experiment(...)           fichiers, figures, experiments_table.csv
```

Le bloc `if __name__ == "__main__":` affiche le grand en-tête « PARTIE 8 » puis appelle `run_all_experiments()`.

---

## Les expériences (`FEATURE_SETS` de `config.py`)

Chaque entrée de `FEATURE_SETS` est une expérience, avec deux listes de colonnes :
- `numeric` : variables numériques, données telles quelles au modèle ;
- `categorical` : variables catégorielles, encodées en one-hot (une colonne 0/1 par modalité).

| Expérience | Variables numériques | Variables catégorielles | Modèles entraînés |
|---|---|---|---|
| `baseline` | `duration_ms`, `explicit` | `track_genre` (114 genres) | Dummy, Random Forest, XGBoost |
| *à venir* : enrichissements | les mêmes + des variables collectées | idem | XGBoost seulement, le meilleur de la baseline |

**Ajouter une expérience** revient à ajouter une entrée dans `FEATURE_SETS` : le reste du code ne change pas.

---

## Le protocole, identique pour toutes les expériences

| Étape | Règle | Pourquoi |
|---|---|---|
| Séparation | 80 % train, 20 % test (`TEST_SIZE = 0.2`), faite une seule fois en partie 4 (graine 42) et enregistrée dans la colonne `split` | Toutes les expériences sont mesurées sur les mêmes morceaux de test |
| Groupée par artiste | Tous les morceaux d'un artiste (`main_artist`) vont du même côté | Le test ne contient que des artistes jamais vus. Sinon, le modèle pourrait « reconnaître » un artiste et redonner sa danceability habituelle : ce serait une **fuite de données**, et le score serait trop optimiste |
| Stratifiée | Le train et le test ont la même répartition de danceability | Un test qui aurait, par hasard, plus de morceaux très dansants fausserait la mesure |
| Validation croisée | 5 plis sur le train (`CV_FOLDS = 5`), groupés par artiste eux aussi, les mêmes pour tous les modèles | Régler et comparer les modèles sans jamais toucher au test |
| Recherche aléatoire | 15 combinaisons d'hyperparamètres tirées au hasard par modèle (`N_ITER = 15`) | Explorer de larges plages pour un temps de calcul raisonnable |
| Choix du modèle | Sur la RMSE moyenne en validation croisée | **Jamais sur le test**, sinon le test ne mesurerait plus une erreur honnête |
| Mesure finale | RMSE, MAE et R² sur le test | Erreur sur des morceaux et des artistes jamais vus |

**Les mesures** :
- **RMSE** (racine de l'erreur quadratique moyenne) : l'erreur typique, en unités de danceability (de 0 à 1). Elle pénalise fortement les grosses erreurs. C'est le critère principal ;
- **MAE** (erreur absolue moyenne) : l'écart moyen entre la prédiction et la vraie valeur ;
- **R²** : la part de la variance de la danceability expliquée par le modèle. 0 veut dire pas mieux que prédire la moyenne, 1 veut dire parfait.

### Pourquoi une validation croisée quand il n'y a rien à régler ?

Dans la baseline, la validation croisée sert à régler les hyperparamètres et à choisir le modèle. Dans les expériences suivantes, les hyperparamètres sont fixés : elle sert à **choisir les variables**, pour deux raisons.

1. **Ne pas choisir sur le test.** Si on gardait le modèle qui a le meilleur score sur le test, ce score serait trop optimiste, puisque le test aurait servi à le choisir. Les scripts affichent le test pour chaque modèle, mais seulement pour confirmer le choix fait en validation croisée.
2. **Avoir 5 mesures au lieu d'une.** Un écart mesuré une seule fois peut être dû au hasard.

Un exemple, avec l'ajout du TF-IDF aux 12 variables des paroles (RMSE, dans `baseline_vs_lyrics_tfidf/fold_scores.csv`) :

| Pli | B : 12 variables | D : 12 variables + TF-IDF | Le TF-IDF aide ? |
|---:|---:|---:|---|
| 1 | 0,1235 | 0,1229 | **oui** |
| 2 | 0,1269 | 0,1270 | non |
| 3 | 0,1223 | 0,1228 | non |
| 4 | 0,1257 | 0,1257 | non (presque égal) |
| 5 | 0,1256 | 0,1263 | non |

Avec le pli 1 seulement, on aurait conclu que le TF-IDF aide. Les 5 plis montrent que non. C'est de là que viennent les « 5 sur 5 » et « 1 sur 5 » des tableaux de résultats.

**La règle à respecter** : tout ce qui apprend sur les chansons (TF-IDF, Doc2Vec) doit être réappris dans chaque pli, sans les chansons évaluées. BERT n'est pas concerné : il est déjà entraîné et on ne le modifie pas. Le [README de la partie 6](../6_text_mining/lyrics/README.md) explique quels fichiers on peut relire.

---

## Les fonctions, une par une

### `load_dataset()`

**Rôle** : lire le jeu commun avec `pd.read_csv`. S'arrête avec un message clair si elle n'existe pas.

### `make_split(df, features)`

**Rôle** : séparer le train et le test, en relisant la colonne `split` du jeu commun. Rien n'est tiré au hasard ici : toutes les expériences ont donc exactement les mêmes morceaux de chaque côté.

**Renvoie** : `X_train`, `X_test` (les variables), `y_train`, `y_test` (la danceability), et les artistes du train, qui servent à grouper la validation croisée.

Le découpage lui-même (`StratifiedGroupKFold`, groupé par artiste et stratifié sur la danceability) est expliqué dans le [README de la partie 4](../4_common_dataset/README.md).

### `evaluate_models(df, numeric, categorical, models)`

**Rôle** : régler chaque modèle sur le train, puis le mesurer sur le test.

**Entrées** : la table, les listes de variables et un dictionnaire `{nom affiché: (pipeline, plages d'hyperparamètres)}`.

**Comment** :
1. Appelle `make_split` et affiche la taille du train et du test, ainsi que le nombre d'artistes de chaque côté (aucun en commun).
2. Crée les plis de validation croisée : `GroupKFold(n_splits=5, shuffle=True, random_state=42)`, groupés par artiste.
3. Pour chaque modèle :
   - `RandomizedSearchCV` tire 15 combinaisons d'hyperparamètres dans les plages du modèle, évalue chacune sur les 5 plis, puis **réentraîne la meilleure sur tout le train**. Le score utilisé est `neg_root_mean_squared_error` : scikit-learn maximise toujours un score, donc on lui donne la RMSE en négatif. `n_jobs=-1` utilise tous les cœurs du processeur ;
   - les 5 RMSE de la meilleure combinaison sont relues dans `search.cv_results_` (colonnes `split0_test_score` à `split4_test_score`, remises en positif). On en tire la moyenne et l'écart-type ;
   - le modèle réentraîné prédit le test, ce qui donne la RMSE, la MAE et le R² du test.
4. Trie les modèles du meilleur au moins bon sur la RMSE moyenne en CV.

**Renvoie** :
- `summary` : une ligne par modèle (mesures et meilleurs hyperparamètres) ;
- `predictions` : une ligne par morceau du test (`track_id`, vraie valeur, une colonne de prédictions par modèle).

### `run_experiment(name)`

**Rôle** : lancer une expérience de bout en bout.

**Comment** :
1. Lit les variables de l'expérience dans `FEATURE_SETS`.
2. Choisit les modèles : les 3 pour la baseline, XGBoost seul pour les autres expériences (le meilleur de la baseline en CV).
3. Charge la table, appelle `evaluate_models`, affiche le tableau des résultats (4 décimales), le meilleur modèle et ses hyperparamètres.
4. Appelle `save_experiment`.

### `run_all_experiments()`

**Rôle** : appeler `run_experiment` pour chaque entrée de `FEATURE_SETS`, dans l'ordre, sous un petit en-tête « Expérience : nom ».

### `save_experiment(name, feature_set, summary, predictions)`

**Rôle** : enregistrer les résultats d'une expérience.

**Comment** :
1. **Supprime** le dossier `results/8_experiments/<nom>/` s'il existe (`shutil.rmtree`), puis le recrée : une relance remplace les anciens résultats.
2. Écrit `models_summary.csv`, `predictions.csv` et `run_info.json`. `run_info.json` est écrit avec `json.dump`, `indent=2` pour un champ par ligne et `ensure_ascii=False` pour garder les accents.
3. Dessine les 2 figures dans `figures/`.
4. Appelle `update_experiments_table` avec le résumé du meilleur modèle.

### `update_experiments_table(row)`

**Rôle** : tenir à jour `experiments_table.csv`, qui a **une ligne par expérience**.

**Comment** : si le fichier n'existe pas, il est créé avec cette ligne. Sinon, il est relu, l'ancienne ligne de la même expérience est retirée, la nouvelle est ajoutée à la fin, et le fichier est réécrit. Deux expériences ne doivent donc jamais porter le même nom.

---

## Les modèles (`src/outils/models.py`)

### `make_preprocessing(numeric, categorical)`

Le prétraitement, **le même pour tous les modèles** (un `ColumnTransformer`) :
- les catégorielles passent dans un `OneHotEncoder`. `handle_unknown="ignore"` : un genre absent du train ne fait pas planter le test. `sparse_output=False` donne une matrice dense : avec une matrice creuse, XGBoost prendrait les 0 non stockés (par ex. `explicit = 0`) pour des valeurs manquantes ;
- les numériques passent telles quelles (`"passthrough"`).

### Un modèle = une fonction

Chaque fonction renvoie `(pipeline, plages d'hyperparamètres)`. Le pipeline enchaîne le prétraitement (`"pre"`) et le modèle (`"model"`), d'où les noms d'hyperparamètres en `model__…`. Tous les modèles utilisent la graine `RANDOM_STATE = 42`.

| Fonction | Nom affiché | Principe | Hyperparamètres réglés et plages |
|---|---|---|---|
| `dummy` | Dummy (moyenne) | Prédit toujours la moyenne du train. C'est la **référence naïve** : un modèle utile doit faire mieux | aucun |
| `random_forest` | Random Forest | Moyenne de nombreux arbres de décision, chacun construit sur un tirage aléatoire des morceaux et des variables | `n_estimators` (nombre d'arbres) 100 à 300 ; `max_depth` (profondeur) 10, 20 ou 30 ; `min_samples_leaf` (morceaux par feuille) 1 à 30 ; `max_features` (part des variables par coupure) 0,2 à 0,6 |
| `xgboost` | XGBoost | Arbres construits l'un après l'autre, chacun corrigeant les erreurs des précédents (*boosting*) | `n_estimators` 100 à 800 ; `learning_rate` 0,01 à 0,3 (échelle log) ; `max_depth` 2 à 8 ; `min_child_weight` 1 à 10 ; `subsample` (part des morceaux par arbre) 0,6 à 1 |

Les plages sont des distributions de `scipy.stats`, dans lesquelles `RandomizedSearchCV` tire les combinaisons :
- `randint(a, b)` : un entier de a à b − 1 ;
- `uniform(a, b)` : un réel de a à a + b ;
- `loguniform(a, b)` : un réel de a à b en échelle log, avec autant de petites valeurs que de grandes ;
- une liste : une valeur de la liste.

---

## Résultats de la baseline

Lancement du 23/12/2026, sur le jeu commun (environ 5 minutes sur 12 cœurs).

- **Train** : 18 952 morceaux de 3 759 artistes. **Test** : 4 738 morceaux de 939 autres artistes, aucun en commun avec le train.
- **Variables** : `track_genre`, `duration_ms`, `explicit`.

| Modèle | RMSE en CV (moyenne) | Écart-type entre les plis | RMSE test | MAE test | R² test |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,1326** | 0,0022 | **0,1359** | 0,1079 | **0,377** |
| Random Forest | 0,1359 | 0,0024 | 0,1446 | 0,1138 | 0,295 |
| Dummy (moyenne) | 0,1717 | 0,0056 | 0,1722 | 0,1388 | 0,000 |

- **Modèle retenu : XGBoost**, choisi sur la RMSE en CV. Ses meilleurs hyperparamètres : `learning_rate` 0,039, `max_depth` 5, `min_child_weight` 3, `n_estimators` 666, `subsample` 0,99.
- Avec les seules métadonnées, il explique environ **38 % de la variance** de la danceability. Son erreur typique est de 0,136, contre 0,172 pour la prédiction naïve (la moyenne), soit 21 % de moins.
- La RMSE du test est un peu plus élevée que celle de la CV (0,1359 contre 0,1326), un écart un peu plus grand que l'écart-type entre les plis. Dans les deux cas, les artistes évalués n'ont jamais été vus.
- C'est la référence à battre pour les expériences enrichies : elles utiliseront XGBoost, avec les mêmes plages d'hyperparamètres et les mêmes morceaux.

---

## Apport des variables des paroles (`baseline_vs_lyrics_features`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_features.py`, à lancer après la baseline (environ 3 minutes).

Il compare trois types de modèles, tous avec XGBoost et les hyperparamètres de la baseline, sur les mêmes morceaux et les mêmes plis :
- **A** : la baseline. Ses scores de test sont relus dans `baseline/`, seuls ses scores par pli sont recalculés ;
- **B** : la baseline + les 12 variables des paroles (`LYRICS_FEATURES` de `config.py`) ;
- **C** : la baseline + une seule variable, pour chacune des 12.

| Modèle | RMSE en CV | RMSE test | R² test |
|---|---:|---:|---:|
| A. Baseline | 0,1326 | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | **0,1248** | **0,1274** | **0,453** |
| C. Meilleure variable seule : `words_per_minute` | 0,1257 | 0,1286 | 0,442 |

Les 12 variables améliorent la baseline sur les 5 plis, et le débit de paroles explique l'essentiel du gain. Huit variables ne font pas nettement mieux que `is_instrumental` seule. L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_features/interpretation.md), écrite à la main : à relire si on relance le script.

| Fichier de `results/8_experiments/baseline_vs_lyrics_features/` | Contenu |
|---|---|
| `performances.csv` | Une ligne par modèle : scores en CV et sur le test, gains par rapport à A |
| `ranking.csv` | Les 12 variables classées sur leur gain moyen de RMSE en CV, comparées à `is_instrumental` |
| `fold_scores.csv` | Scores et gains de chaque modèle sur chaque pli |
| `figures/` | Comparaison des modèles, classement des gains |

Cette analyse n'ajoute pas de ligne à `experiments_table.csv` : elle ne règle pas de nouveau modèle.

---

## Le protocole commun aux vecteurs de paroles (`comparison.py`)

Les expériences sur le TF-IDF, Doc2Vec et BERT utilisent le même fichier, `src/p8_experiments/comparison.py`. Chaque script ne contient que ce qui lui est propre : comment il obtient ses variables. **Tout le reste est identique, donc un écart entre deux modèles vient forcément des variables.**

| Fonction | Rôle |
|---|---|
| `make_pairs(df)` | Prépare les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test |
| `fit_and_score(train, evaluated, extra_features)` | Entraîne XGBoost avec les hyperparamètres de la baseline, puis calcule la RMSE, la MAE et le R² sur les morceaux évalués |
| `load_saved_scores()` | Relit les scores des modèles A et B, enregistrés par `baseline_vs_lyrics_features.py` |
| `compare_models(...)` | Calcule la moyenne et l'écart-type des 5 plis, et le gain de chaque modèle par rapport à sa référence |
| `save_comparison(...)` | Enregistre `performances.csv`, `fold_scores.csv` et la figure, puis affiche les tableaux |

Il reste donc deux fonctions dans chaque script :
- **obtenir les vecteurs** : `add_tfidf()` et `add_doc2vec()` les calculent avec une méthode réapprise sur les morceaux d'entraînement. `load_vectors()`, pour BERT, relit simplement le fichier de la partie 6 ;
- **mesurer** : `train_and_score()` entraîne les modèles C et D, puis les mesure sur les morceaux évalués.

---

## Apport du TF-IDF des paroles (`baseline_vs_lyrics_tfidf`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_tfidf.py`, à lancer après `baseline_vs_lyrics_features.py` (environ 8 minutes).

Il compare quatre modèles, toujours avec XGBoost, les hyperparamètres de la baseline, les mêmes morceaux et les mêmes plis. Les scores de A et B sont relus, seuls C et D sont entraînés :
- **A** : la baseline ;
- **B** : la baseline + les 12 variables des paroles ;
- **C** : la baseline + le TF-IDF des paroles, soit 1 000 colonnes, une par mot ;
- **D** : la baseline + les 12 variables + le TF-IDF.

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | A | **0,1248** | 5 sur 5 | **0,1274** | **0,453** |
| C. Baseline + TF-IDF | A | 0,1281 | 5 sur 5 | 0,1314 | 0,418 |
| D. Baseline + 12 variables + TF-IDF | B | 0,1250 | 1 sur 5 | 0,1278 | 0,449 |

- **Les mots des paroles aident** (C contre A), mais environ la moitié du gain vient du repérage des instrumentaux.
- **Ils n'apportent plus rien une fois les 12 variables présentes** (D contre B). Dans cette comparaison, le modèle B reste le meilleur.

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_tfidf/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : le script ne relit pas `lyrics_tfidf.parquet`, appris sur tout le train. Il réapprend les 1 000 mots et leurs IDF sur la partie entraînement de chaque pli (`learn_tfidf()` de la partie 6). Le pli évalué et le test ne participent donc jamais à ce choix.

| Fichier de `results/8_experiments/baseline_vs_lyrics_tfidf/` | Contenu |
|---|---|
| `performances.csv` | Une ligne par modèle : scores en CV et sur le test, gains par rapport à son modèle de référence |
| `fold_scores.csv` | Scores de chaque modèle sur chaque pli |
| `figures/models_rmse.png` | RMSE des quatre modèles : chaque pli, la moyenne et le test |

---

## Apport de Doc2Vec (`baseline_vs_lyrics_doc2vec`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_doc2vec.py`, à lancer après `baseline_vs_lyrics_features.py` (environ 3 min 30).

La comparaison est la même que pour le TF-IDF, avec le vecteur Doc2Vec des paroles (50 nombres) à la place des 1 000 mots.

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| B. Baseline + 12 variables | A | 0,1248 | 5 sur 5 | 0,1274 | 0,453 |
| C. Baseline + Doc2Vec | A | 0,1273 | 5 sur 5 | 0,1298 | 0,432 |
| **D. Baseline + 12 variables + Doc2Vec** | B | **0,1241** | 5 sur 5 | **0,1263** | **0,462** |

- **Doc2Vec aide** (C contre A), et un peu moins de la moitié du gain vient du repérage des instrumentaux.
- **Il apporte encore un petit gain une fois les 12 variables présentes** (D contre B) : 0,0007 de RMSE, sur les 5 plis.

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_doc2vec/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : le script ne relit pas `lyrics_doc2vec.parquet`, appris sur tout le train. Il réapprend Doc2Vec sur la partie entraînement de chaque pli (`learn_doc2vec()` de la partie 6), puis calcule les vecteurs avec le modèle appris, qui ne change plus.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

---

## Apport de BERT (`baseline_vs_lyrics_bert`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_bert.py`, à lancer après `baseline_vs_lyrics_features.py` et `lyrics_bert.py` (environ 3 minutes).

La comparaison est toujours la même, avec le vecteur BERT des paroles. Il est réduit de **768 à 256 dimensions**, pour limiter le surapprentissage et se rapprocher de la taille des vecteurs Doc2Vec ([raisons et références](../6_text_mining/lyrics/README.md)).

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | A | **0,1248** | 5 sur 5 | **0,1274** | **0,453** |
| C. Baseline + BERT | A | 0,1263 | 5 sur 5 | 0,1299 | 0,431 |
| D. Baseline + 12 variables + BERT | B | 0,1247 | 3 sur 5 | 0,1272 | 0,455 |

- **BERT aide** (C contre A), et plus d'un tiers du gain vient du repérage des instrumentaux.
- **Il n'apporte rien de net une fois les 12 variables présentes** (D contre B) : le gain est de 0,0001 et change de signe selon le pli. À performance égale, on garde le modèle B, plus simple.

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_bert/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : ici, le script relit directement `lyrics_bert.parquet`. BERT est déjà entraîné et on ne le modifie pas : le vecteur d'une chanson ne dépend que de ses propres paroles, donc il est le même dans tous les plis.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

---

## Quelle représentation des paroles est la meilleure ?

Les trois expériences utilisent les mêmes morceaux et les mêmes plis : leurs scores se comparent directement. RMSE en CV, plus bas = mieux :

| Représentation des paroles | Colonnes | Avec la baseline (modèle C) | Avec la baseline et les 12 variables (modèle D) |
|---|---:|---:|---:|
| Aucune | – | 0,1326 | 0,1248 |
| TF-IDF | 1 000 | 0,1281 | 0,1250 |
| Doc2Vec | 50 | 0,1273 | **0,1241** |
| BERT | 256 | **0,1263** | 0,1247 |

- **Seule, la meilleure est BERT**, devant Doc2Vec et le TF-IDF. Aucune ne fait mieux que les 12 variables (0,1248).
- **En complément des 12 variables, la meilleure est Doc2Vec**, la seule qui améliore les 5 plis. C'est aussi le vecteur le plus court.
- **Le meilleur modèle à ce stade est donc la baseline + les 12 variables + Doc2Vec** : RMSE de 0,1241 en CV et de 0,1263 sur le test.
- **À lire avec prudence** : dans la dernière colonne, les écarts sont de moins de 1 %, avec les hyperparamètres de la baseline. Un nouveau réglage pourrait donc changer cet ordre.

---

## Fichiers produits

Dans `results/8_experiments/<expérience>/`, **réécrit à chaque relance** :

| Fichier | Contenu |
|---|---|
| `models_summary.csv` | Une ligne par modèle, du meilleur au moins bon : `model`, `cv_rmse_mean`, `cv_rmse_std`, `test_rmse`, `test_mae`, `test_r2`, `best_params` |
| `predictions.csv` | Une ligne par morceau du test : `track_id`, `y_true` (vraie danceability), puis une colonne de prédictions par modèle |
| `run_info.json` | Ce que l'expérience a utilisé (variables, graine, taille du test, nombre de plis, colonne de groupe, `n_iter`, nombre de morceaux de test, date), et le meilleur modèle avec ses hyperparamètres (`selected_on = cv_rmse_mean`) |
| `figures/model_comparison.png` | La RMSE de chaque modèle, en CV et sur le test (fonction `viz.plot_model_comparison`) |
| `figures/best_model_diagnostics.png` | Le meilleur modèle sur le test : prédiction contre vraie valeur, et distribution des erreurs (fonction `viz.plot_best_model_diagnostics`) |

Dans `results/8_experiments/` :

| Fichier | Contenu |
|---|---|
| `experiments_table.csv` | **Une ligne par expérience** : `experiment`, `date`, `n_features`, `best_model`, `cv_rmse_mean`, `cv_rmse_std`, `test_rmse`, `test_r2`. C'est ce tableau qui montre l'évolution d'une expérience à l'autre |

---

## Outils communs utilisés (`src/outils/`)

`display.py` et `config.py` sont décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `COMMON_PATH`, `EXPERIMENTS_DIR`, `EXPERIMENTS_TABLE_PATH`, `TARGET`, `RANDOM_STATE`, `TEST_SIZE`, `CV_FOLDS`, `GROUP_COLUMN`, `N_ITER`, `FEATURE_SETS` |
| `models.py` | `make_preprocessing`, `dummy`, `random_forest`, `xgboost` |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `viz.py` | `plot_model_comparison` (barres horizontales, meilleur modèle en haut), `plot_best_model_diagnostics` (nuage prédit / réel avec la diagonale de la prédiction parfaite, et histogramme des erreurs avec leur écart-type), `plot_models_rmse` (RMSE des quatre modèles d'une comparaison : chaque pli, la moyenne et le test) |
