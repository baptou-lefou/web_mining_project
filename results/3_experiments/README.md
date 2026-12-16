# Partie 3 : expériences de modélisation

> **En bref** : on prédit la **danceability** d'un morceau à partir d'un jeu de variables, avec plusieurs modèles réglés en validation croisée, puis on mesure leur erreur sur des morceaux jamais vus. Une **expérience** = un jeu de variables. La baseline n'utilise que les métadonnées Spotify. Les expériences suivantes y ajouteront les variables collectées sur le web (partie 4), avec **exactement le même protocole**, pour mesurer ce qu'elles apportent.

| | |
|---|---|
| **Scripts** | `src/p3_experiments.py`, avec les modèles dans `src/outils/models.py` |
| **Lancement** | `uv run python src/p3_experiments.py` (lance toutes les expériences) |
| **Besoin** | La table nettoyée par la partie 2. Si elle manque, le script s'arrête avec un message qui dit de lancer `p2_clean.py` |
| **Entrée** | `data/2_clean_data/clean_dataset_spotify.csv` (81 186 morceaux) |
| **Sorties** | `results/3_experiments/<expérience>/` et `results/3_experiments/experiments_table.csv` |

---

## Déroulement

```
run_all_experiments()
 └─ pour chaque expérience de config.FEATURE_SETS (la baseline en premier) :
     run_experiment(nom)
      ├─ choix des modèles (3 pour la baseline, XGBoost seul ensuite)
      ├─ load_dataset()                 lecture de la table nettoyée
      ├─ evaluate_models(...)
      │   ├─ make_split(...)            train 80 % / test 20 %, groupé par artiste
      │   └─ pour chaque modèle :       recherche aléatoire en CV sur le train,
      │                                 puis mesure sur le test
      ├─ affichage des résultats
      └─ save_experiment(...)           fichiers, figures, experiments_table.csv
```

Le bloc `if __name__ == "__main__":` affiche le grand en-tête « PARTIE 3 » puis appelle `run_all_experiments()`.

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
| Séparation | 80 % train, 20 % test (`TEST_SIZE = 0.2`), toujours la même (graine 42) | Toutes les expériences sont mesurées sur les mêmes morceaux de test |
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

---

## Les fonctions, une par une

### `load_dataset()`

**Rôle** : lire la table nettoyée avec `pd.read_csv`. S'arrête avec un message clair si elle n'existe pas.

### `make_split(df, features)`

**Rôle** : séparer le train et le test.

**Renvoie** : `X_train`, `X_test` (les variables), `y_train`, `y_test` (la danceability), et les artistes du train, qui servent à grouper la validation croisée.

**Comment** :
1. `pd.qcut(danceability, q=50)` découpe la cible en 50 groupes de même effectif (`N_BINS = 50`) : ce sont les « strates ».
2. `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` répartit les **artistes** en 5 parts, en équilibrant les strates entre les parts. 5 parts = 1 / `TEST_SIZE`.
3. On garde la 1re part comme test (`next(splitter.split(...))`), soit environ 20 % des morceaux, et le reste comme train.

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
1. **Supprime** le dossier `results/3_experiments/<nom>/` s'il existe (`shutil.rmtree`), puis le recrée : une relance remplace les anciens résultats.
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

Lancement du 16/12/2026 (environ 25 minutes sur 12 cœurs).

- **Train** : 64 948 morceaux de 14 117 artistes. **Test** : 16 238 morceaux de 3 530 autres artistes, aucun en commun avec le train.
- **Variables** : `track_genre`, `duration_ms`, `explicit`.

| Modèle | RMSE en CV (moyenne) | Écart-type entre les plis | RMSE test | MAE test | R² test |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,1307** | 0,0014 | **0,1352** | 0,1062 | **0,421** |
| Random Forest | 0,1370 | 0,0018 | 0,1423 | 0,1127 | 0,358 |
| Dummy (moyenne) | 0,1776 | 0,0031 | 0,1776 | 0,1432 | 0,000 |

- **Modèle retenu : XGBoost**, choisi sur la RMSE en CV. Ses meilleurs hyperparamètres : `learning_rate` 0,060, `max_depth` 5, `min_child_weight` 9, `n_estimators` 660, `subsample` 0,81.
- Avec les seules métadonnées, il explique environ **42 % de la variance** de la danceability. Son erreur typique est de 0,135, contre 0,178 pour la prédiction naïve (la moyenne), soit 24 % de moins.
- La RMSE du test est un peu plus élevée que celle de la CV (0,1352 contre 0,1307) : le test ne contient que des artistes jamais vus, et l'écart reste faible.
- C'est la référence à battre pour les expériences enrichies : elles utiliseront XGBoost, avec les mêmes plages d'hyperparamètres et les mêmes morceaux de test.

---

## Fichiers produits

Dans `results/3_experiments/<expérience>/`, **réécrit à chaque relance** :

| Fichier | Contenu |
|---|---|
| `models_summary.csv` | Une ligne par modèle, du meilleur au moins bon : `model`, `cv_rmse_mean`, `cv_rmse_std`, `test_rmse`, `test_mae`, `test_r2`, `best_params` |
| `predictions.csv` | Une ligne par morceau du test : `track_id`, `y_true` (vraie danceability), puis une colonne de prédictions par modèle |
| `run_info.json` | Ce que l'expérience a utilisé (variables, graine, taille du test, nombre de plis, colonne de groupe, `n_iter`, nombre de morceaux de test, date), et le meilleur modèle avec ses hyperparamètres (`selected_on = cv_rmse_mean`) |
| `figures/model_comparison.png` | La RMSE de chaque modèle, en CV et sur le test (fonction `viz.plot_model_comparison`) |
| `figures/best_model_diagnostics.png` | Le meilleur modèle sur le test : prédiction contre vraie valeur, et distribution des erreurs (fonction `viz.plot_best_model_diagnostics`) |

Dans `results/3_experiments/` :

| Fichier | Contenu |
|---|---|
| `experiments_table.csv` | **Une ligne par expérience** : `experiment`, `date`, `n_features`, `best_model`, `cv_rmse_mean`, `cv_rmse_std`, `test_rmse`, `test_r2`. C'est ce tableau qui montre l'évolution d'une expérience à l'autre |

---

## Outils communs utilisés (`src/outils/`)

`display.py` et `config.py` sont décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `CLEAN_PATH`, `EXPERIMENTS_DIR`, `EXPERIMENTS_TABLE_PATH`, `TARGET`, `RANDOM_STATE`, `N_BINS`, `TEST_SIZE`, `CV_FOLDS`, `GROUP_COLUMN`, `N_ITER`, `FEATURE_SETS` |
| `models.py` | `make_preprocessing`, `dummy`, `random_forest`, `xgboost` |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `viz.py` | `plot_model_comparison` (barres horizontales, meilleur modèle en haut), `plot_best_model_diagnostics` (nuage prédit / réel avec la diagonale de la prédiction parfaite, et histogramme des erreurs avec leur écart-type) |
