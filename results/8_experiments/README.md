# Partie 8 : expériences de modélisation

> **En bref** : on prédit la **danceability** d'un morceau à partir d'un jeu de variables, avec plusieurs modèles réglés en validation croisée, puis on mesure leur erreur sur des morceaux jamais vus. Une **expérience** = un jeu de variables. La baseline n'utilise que les métadonnées Spotify. Les expériences suivantes y ajoutent les variables tirées des paroles et des biographies (parties 5 et 6), avec **exactement les mêmes morceaux et le même protocole**, pour mesurer ce qu'elles apportent. **Le meilleur modèle** ajoute à la baseline les 12 variables des paroles et le BERT fine-tuné : par rapport à la baseline seule, l'erreur baisse de 7,1 % en validation croisée et de 8,1 % sur le test.

| | |
|---|---|
| **Scripts** | Dans `src/p8_experiments/`, à lancer dans cet ordre : `baseline.py`, `baseline_vs_lyrics_features.py`, puis `baseline_vs_lyrics_tfidf.py`, `baseline_vs_lyrics_doc2vec.py`, `baseline_vs_lyrics_bert.py`, `baseline_vs_lyrics_bert_finetuned.py`, `baseline_vs_lyrics_pca.py`, `baseline_vs_biographies.py`, `baseline_vs_doc2vec_biographies.py`, `baseline_vs_best_texts.py` et enfin `summary.py`, qui réunit tous les résultats. Les modèles sont dans `src/outils/models.py` |
| **Lancement** | `uv run python src/p8_experiments/baseline.py`, et de même pour les autres |
| **Besoin** | Le jeu commun à toutes les sources (partie 4). S'il manque, le script s'arrête avec un message qui dit de lancer `p4_common_dataset/common_dataset.py` |
| **Entrée** | `data/4_common_dataset/common_dataset.csv` (23 690 morceaux, avec leur découpage train / test) |
| **Sorties** | `results/8_experiments/<expérience>/` et `results/8_experiments/experiments_table.csv` |

---

## Tous les résultats en un tableau

Une ligne = un texte ajouté au modèle. Chaque texte est testé deux fois : avec **la baseline seule** (4 colonnes de gauche), puis avec **la baseline et les 12 variables** des paroles (4 colonnes de droite, « + 12 var. »). La première ligne donne les deux modèles sans texte.

| Texte ajouté | Colonnes | Baseline : RMSE CV | Plis | RMSE test | R² test | + 12 var. : RMSE CV | Plis | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aucun | – | 0,1326 | – | 0,1359 | 0,377 | 0,1248 | 5 sur 5 | 0,1274 | 0,453 |
| TF-IDF | 1 000 | 0,1281 | 5 sur 5 | 0,1314 | 0,418 | 0,1250 | 1 sur 5 | 0,1278 | 0,449 |
| Doc2Vec | 50 | 0,1273 | 5 sur 5 | 0,1298 | 0,432 | 0,1241 | 5 sur 5 | 0,1263 | 0,462 |
| Doc2Vec (PCA 90%) | 43 | 0,1270 | 5 sur 5 | 0,1294 | 0,435 | 0,1239 | 5 sur 5 | 0,1261 | 0,464 |
| Doc2Vec (PCA 80%) | 37 | 0,1269 | 5 sur 5 | 0,1295 | 0,434 | 0,1239 | 5 sur 5 | 0,1261 | 0,464 |
| BERT paroles | 256 | 0,1263 | 5 sur 5 | 0,1299 | 0,431 | 0,1247 | 3 sur 5 | 0,1272 | 0,455 |
| BERT paroles (PCA 90%) | 149 | 0,1260 | 5 sur 5 | 0,1295 | 0,435 | 0,1244 | 3 sur 5 | 0,1270 | 0,456 |
| BERT paroles (PCA 80%) | 106 | 0,1260 | 5 sur 5 | 0,1296 | 0,434 | 0,1245 | 3 sur 5 | 0,1269 | 0,457 |
| BERT paroles fine-tuné | 1 | **0,1245** | 5 sur 5 | **0,1264** | **0,461** | **0,1232** | 5 sur 5 | **0,1249** | **0,474** |
| BERT biographie | 256 | 0,1345 | 1 sur 5 | 0,1343 | 0,391 | 0,1284 | 0 sur 5 | 0,1296 | 0,433 |
| BERT biographie (PCA 90%) | 150 | 0,1328 | 3 sur 5 | 0,1331 | 0,402 | 0,1273 | 1 sur 5 | 0,1278 | 0,449 |
| BERT biographie (PCA 80%) | 108 | 0,1329 | 3 sur 5 | 0,1319 | 0,413 | 0,1276 | 1 sur 5 | 0,1283 | 0,445 |
| Doc2Vec (PCA 80%) + BERT biographie (PCA 90%) | 187 | 0,1288 | 4 sur 5 | 0,1280 | 0,448 | 0,1262 | 1 sur 5 | 0,1267 | 0,458 |
| BERT paroles fine-tuné + BERT biographie (PCA 90%) | 151 | 0,1275 | 5 sur 5 | 0,1277 | 0,450 | 0,1265 | 2 sur 5 | 0,1266 | 0,459 |

**Comment le lire** :
- **RMSE** : l'erreur typique du modèle, donc plus bas = mieux. Les modèles se comparent sur la **RMSE CV** (validation croisée). Le test sert seulement à confirmer. En gras : le meilleur de chaque colonne.
- **Plis** : sur combien des 5 plis le texte fait baisser l'erreur, par rapport au même modèle sans ce texte. « 5 sur 5 » veut dire que le gain est régulier. Sur la première ligne, ce sont les 12 variables que l'on compare à la baseline.
- **Colonnes** : le nombre de colonnes que le texte donne à XGBoost.
- **BERT paroles** et **BERT paroles fine-tuné** lisent les paroles de la chanson. **BERT biographie** lit la biographie Wikipédia de l'artiste.
- **Les deux dernières lignes** ajoutent deux textes à la fois, et leurs plis sont comptés par rapport au modèle sans aucun texte. Pour voir l'effet de la biographie, il faut comparer leur RMSE à celle des paroles seules : 0,1262 contre 0,1239 pour Doc2Vec (PCA 80%), et 0,1265 contre 0,1232 pour le BERT fine-tuné, avec les 12 variables.

La même chose en image. Plus la barre est courte, mieux c'est, et les traits en pointillés marquent la RMSE de la baseline :

![RMSE de chaque modèle, sans puis avec les 12 variables](summary/figures/summary.png)

**Attention à l'axe** : il commence à 0,115, et non à 0. Il faut donc comparer les chiffres écrits au bout des barres, pas leurs longueurs.

**Ce qu'il faut retenir** :
1. **Le meilleur modèle réunit la baseline, les 12 variables et le BERT fine-tuné.** Sa RMSE est de 0,1232 en CV et de 0,1249 sur le test, où il explique 47 % de la variance, contre 38 % pour la baseline.
2. **Les 12 variables des paroles apportent le plus** : 5,9 % d'erreur en moins à elles seules. Parmi les textes, seul le BERT fine-tuné fait aussi bien (0,1245 contre 0,1248).
3. **Le BERT fine-tuné est le meilleur texte**, sans comme avec les 12 variables. Les autres méthodes résument les paroles sans savoir à quoi le résumé va servir. Lui a appris à y chercher la danceability.
4. **Pour les paroles sans fine-tuning, cela dépend du modèle** : BERT est le meilleur s'il est seul avec la baseline, et Doc2Vec est le meilleur en plus des 12 variables. Le TF-IDF, lui, n'apporte plus rien une fois ces variables présentes.
5. **La PCA ne change presque rien** pour Doc2Vec et BERT, à part retirer des colonnes.
6. **La biographie n'aide pas.** Une fois les 12 variables présentes, elle augmente l'erreur, même après une PCA. C'est aussi le cas quand on l'ajoute à Doc2Vec ou au BERT fine-tuné.
7. **À lire avec prudence** : une fois les 12 variables présentes, les gains sont petits. Même le meilleur texte ne fait baisser l'erreur que de 1,3 % en CV. Les hyperparamètres sont ceux de la baseline : un nouveau réglage pourrait changer l'ordre de modèles très proches.

**Script** : `src/p8_experiments/summary.py`, à lancer en dernier (quelques secondes). Il n'entraîne aucun modèle : il relit les scores des expériences décrites plus bas.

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

**Régler un modèle sur un autre jeu de variables** revient à ajouter une entrée dans `FEATURE_SETS` : le reste du code ne change pas. Seul XGBoost, le meilleur de la baseline, est alors entraîné.

Les comparaisons avec les paroles et les biographies ne passent pas par `FEATURE_SETS`. Elles gardent les hyperparamètres de la baseline, et chacune a son propre script, décrit plus bas.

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

**La règle à respecter** : tout ce qui apprend sur les chansons (TF-IDF, Doc2Vec, PCA) doit être réappris dans chaque pli, sans les chansons évaluées. BERT n'est pas concerné : il est déjà entraîné et on ne le modifie pas. Le BERT fine-tuné, lui, apprend sur nos chansons : il est réentraîné pour chaque pli, dès la partie 6. C'est le [cross-fitting](../6_text_mining/lyrics/README.md#le-cross-fitting--pourquoi-6-bert-), expliqué là-bas avec un schéma. Le même README dit quels fichiers on peut relire.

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
- C'est la référence à battre pour les expériences suivantes : elles utilisent XGBoost, avec les hyperparamètres trouvés ici et les mêmes morceaux.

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

## Le protocole commun aux expériences sur les textes (`comparison.py`)

Toutes les expériences sur les textes (TF-IDF, Doc2Vec, BERT, BERT fine-tuné, PCA, biographies, et les deux qui réunissent paroles et biographies) utilisent le même fichier, `src/p8_experiments/comparison.py`. Chaque script ne contient que ce qui lui est propre : comment il obtient ses variables. **Tout le reste est identique, donc un écart entre deux modèles vient forcément des variables.**

**La lettre d'un modèle dit ce qu'il contient**, dans tous les tableaux et toutes les figures :

| | Sans texte | Avec un texte |
|---|---|---|
| **Baseline seule** | A | C |
| **Baseline + 12 variables des paroles** | B | D |

Chaque texte est donc testé deux fois : sans les 12 variables (C, comparé à A), puis avec elles (D, comparé à B).

| Fonction | Rôle |
|---|---|
| `make_pairs(df)` | Prépare les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test |
| `reduce_with_pca(train, evaluated, columns, share)` | Réduit un vecteur avec une PCA apprise sur les morceaux d'entraînement, qui garde la part `share` de la variance |
| `plot_pca(train, vectors, out_dir)` | Dessine combien de composantes la PCA garde à chaque seuil (`figures/pca_components.png`) |
| `fit_and_score(train, evaluated, extra_features)` | Entraîne XGBoost avec les hyperparamètres de la baseline, puis calcule la RMSE, la MAE et le R² sur les morceaux évalués |
| `score_text(text, train, evaluated, columns)` | Fait les deux modèles d'un texte, C et D, avec `fit_and_score` |
| `load_saved_scores(names, experiments)` | Relit les scores de modèles déjà mesurés par d'autres expériences, sans les réentraîner |
| `compare_models(...)` | Calcule la moyenne et l'écart-type des 5 plis, et le gain de chaque modèle par rapport à sa référence |
| `save_comparison(...)` | Enregistre `performances.csv`, `fold_scores.csv` et la figure, puis affiche les tableaux |

Il reste donc deux choses à faire dans chaque script :
- **obtenir les vecteurs ou le score** : `add_tfidf()` et `add_doc2vec()` les calculent avec une méthode réapprise sur les morceaux d'entraînement. `load_vectors()`, pour BERT, `load_predictions()`, pour le BERT fine-tuné, et `load_biographies()`, pour les biographies, relisent simplement les fichiers de la partie 6 ;
- **mesurer** : entraîner les modèles C et D, puis les mesurer sur les morceaux évalués.

**Comment lire la figure de chaque expérience** (`figures/models_rmse.png`) :
- **Les barres** : la RMSE de chaque modèle, en CV (bleu) et sur le test (gris). Plus la barre est courte, mieux c'est.
- **Les deux groupes** : la baseline, puis la baseline + les 12 variables. Dans chaque groupe, le modèle « sans texte » vient en premier (modèle A, puis B), suivi du même modèle avec chaque texte (modèles C, puis D).
- **Les traits en pointillés** : la RMSE de la baseline, un trait par couleur. Une barre qui s'arrête avant le trait de sa couleur fait mieux que la baseline.
- **L'axe** : il commence à 0,115, et non à 0. Les RMSE vont de 0,123 à 0,136 : sur un axe qui part de 0, toutes les barres auraient presque la même longueur. Il faut donc comparer les chiffres : une barre deux fois plus longue ne veut pas dire une erreur deux fois plus grande.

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
| `figures/models_rmse.png` | La RMSE de chaque modèle, en CV et sur le test |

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
| C. Baseline + BERT paroles | A | 0,1263 | 5 sur 5 | 0,1299 | 0,431 |
| D. Baseline + 12 variables + BERT paroles | B | 0,1247 | 3 sur 5 | 0,1272 | 0,455 |

- **BERT aide** (C contre A), et plus d'un tiers du gain vient du repérage des instrumentaux.
- **Il n'apporte rien de net une fois les 12 variables présentes** (D contre B) : le gain est de 0,0001 et change de signe selon le pli. À performance égale, on garde le modèle B, plus simple.

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_bert/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : ici, le script relit directement `lyrics_bert.parquet`. BERT est déjà entraîné et on ne le modifie pas : le vecteur d'une chanson ne dépend que de ses propres paroles, donc il est le même dans tous les plis.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

---

## Apport du BERT fine-tuné (`baseline_vs_lyrics_bert_finetuned`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_bert_finetuned.py`, à lancer après `baseline_vs_lyrics_features.py` et `lyrics_bert_finetuned.py` (environ 30 secondes).

La comparaison est toujours la même. XGBoost reçoit ici **une seule colonne de plus** : la danceability que BERT devine à partir des paroles, après avoir été entraîné sur nos chansons. Le [README de la partie 6](../6_text_mining/lyrics/README.md#le-cross-fitting--pourquoi-6-bert-) montre comment ce score est calculé, et pourquoi on le donne à la place du nouveau vecteur de BERT.

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| B. Baseline + 12 variables | A | 0,1248 | 5 sur 5 | 0,1274 | 0,453 |
| C. Baseline + BERT paroles fine-tuné | A | 0,1245 | 5 sur 5 | 0,1264 | 0,461 |
| **D. Baseline + 12 variables + BERT paroles fine-tuné** | B | **0,1232** | 5 sur 5 | **0,1249** | **0,474** |

- **Le fine-tuning rend BERT plus utile** : ajouté à la baseline, il fait baisser la RMSE de 6,1 %, contre 4,7 % sans fine-tuning.
- **Il apporte encore quelque chose une fois les 12 variables présentes** (D contre B) : 1,3 % d'erreur en moins, sur les 5 plis. Le test le confirme (−2,0 %).
- **Seul, il fait aussi bien que les 12 variables** (C contre B) : l'écart est de 0,0003, sur 3 plis seulement.

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_bert_finetuned/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite vers le test** : le BERT qui le prédit n'a appris que sur le train. Dans le train, chaque chanson a été prédite par un BERT qui ne l'avait jamais vue : c'est le *cross-fitting*. XGBoost voit donc les vraies erreurs de BERT, et apprend à quel point il peut lui faire confiance. C'est aussi ce qui rend la validation croisée honnête.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

---

## Et si on réduit les vecteurs avec une PCA ? (`baseline_vs_lyrics_pca`)

**Script** : `src/p8_experiments/baseline_vs_lyrics_pca.py`, à lancer après `baseline_vs_lyrics_doc2vec.py` et `baseline_vs_lyrics_bert.py` (environ 8 minutes).

Une **PCA** (analyse en composantes principales) remplace les colonnes d'un vecteur par de nouvelles colonnes, les composantes, rangées de la plus à la moins importante. On garde les premières, jusqu'à conserver 90 % ou 80 % de la variance, c'est-à-dire de ce qui change d'une chanson à l'autre. L'idée : moins de colonnes, donc moins de risques que XGBoost apprenne par cœur.

Chaque modèle est comparé **au même modèle sans PCA**. Un pourcentage négatif veut dire « moins d'erreur » :

| Vecteur | Colonnes | Avec la baseline (C) : RMSE en CV | Effet de la PCA | Avec les 12 variables (D) : RMSE en CV | Effet de la PCA | RMSE test (D) |
|---|---:|---:|---:|---:|---:|---:|
| Doc2Vec entier | 50 | 0,1273 | – | 0,1241 | – | 0,1263 |
| Doc2Vec, PCA 90 % | 43 | 0,1270 | −0,3 % (3 sur 5) | 0,1239 | −0,2 % (4 sur 5) | 0,1261 |
| Doc2Vec, PCA 80 % | 37 | 0,1269 | −0,4 % (4 sur 5) | 0,1239 | −0,2 % (3 sur 5) | 0,1261 |
| BERT paroles entier | 256 | 0,1263 | – | 0,1247 | – | 0,1272 |
| BERT paroles, PCA 90 % | 149 | 0,1260 | −0,2 % (5 sur 5) | 0,1244 | −0,2 % (3 sur 5) | 0,1270 |
| BERT paroles, PCA 80 % | 106 | 0,1260 | −0,2 % (4 sur 5) | 0,1245 | −0,1 % (4 sur 5) | 0,1269 |

Entre parenthèses : le nombre de plis améliorés.

- **La PCA aide à peine** : de 0,1 à 0,4 % d'erreur en moins, et rarement sur les 5 plis.
- **Son vrai intérêt est de retirer des colonnes sans rien perdre** : BERT passe de 256 à 106 colonnes, pour la même précision.
- **90 % ou 80 % : le résultat est le même**, à 0,0001 près.
- **Le choix du modèle ne change pas** : le meilleur avec PCA (12 variables + Doc2Vec, 0,1239) reste derrière celui avec le BERT fine-tuné (0,1232).

L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_pca/interpretation.md), écrite à la main : à relire si on relance le script.

**Pourquoi 90 % et 80 % ?** Garder une part de variance fixée à l'avance est une pratique courante, mais le seuil reste un choix subjectif ([Jolliffe et Cadima, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/)). On en essaie donc deux, et c'est la validation croisée qui dit si la PCA aide.

**Combien de composantes garde-t-on ?** La courbe montre la part de la variance gardée avec 1, 2, 3… composantes. On part du seuil, à gauche, on va jusqu'à la courbe, puis on descend pour lire le nombre de composantes gardées :

![Nombre de composantes gardées par la PCA, pour Doc2Vec et pour BERT paroles](baseline_vs_lyrics_pca/figures/pca_components.png)

- **Doc2Vec** : 43 composantes sur 50 pour garder 90 % de la variance, 37 pour 80 %. La courbe est presque droite : ses 50 nombres se répètent peu, donc la PCA en retire peu.
- **BERT paroles** : 149 composantes sur 256 pour 90 %, 106 pour 80 %. La courbe monte plus vite au début : une partie des 256 nombres se répètent, donc la PCA en retire beaucoup plus.

C'est la PCA du modèle final, apprise sur tout le train. D'un pli à l'autre, le nombre peut changer un peu.

**Pourquoi pas les autres textes ?**
- **Le TF-IDF** : chacune de ses colonnes est un mot, que XGBoost peut utiliser directement. La PCA mélangerait les 1 000 mots. Le [README des paroles](../6_text_mining/lyrics/README.md) donne les raisons en détail.
- **Le BERT fine-tuné** : il ne donne qu'une seule colonne, il n'y a rien à réduire.

**Pas de fuite** : la PCA apprend sur les chansons. Elle est donc réapprise dans chaque pli, sur la partie entraînement seulement.

Les fichiers produits sont les mêmes que pour le TF-IDF (`performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`), avec en plus `figures/pca_components.png`.

---

## Apport des biographies (`baseline_vs_biographies`)

**Script** : `src/p8_experiments/baseline_vs_biographies.py`, à lancer après `baseline_vs_lyrics_features.py` et `biographies_bert.py` (environ 5 minutes).

Ici, le texte n'est plus une chanson, mais la **biographie Wikipédia de l'artiste**, que BERT transforme en 256 nombres. On les donne à XGBoost de trois façons, comme pour les paroles : tels quels, puis réduits par une PCA qui garde 90 % ou 80 % de la variance. Le [README des biographies](../6_text_mining/biographies/README.md) décrit cette étape.

| Ce qu'on donne à XGBoost | Colonnes | Avec la baseline (C) : RMSE en CV | Contre A | Avec les 12 variables (D) : RMSE en CV | Contre B | RMSE test (D) |
|---|---:|---:|---:|---:|---:|---:|
| Rien (A et B) | – | **0,1326** | – | **0,1248** | – | **0,1274** |
| Les 256 nombres | 256 | 0,1345 | +1,4 % (1 sur 5) | 0,1284 | +2,9 % (0 sur 5) | 0,1296 |
| PCA 90 % | 150 | 0,1328 | +0,2 % (3 sur 5) | 0,1273 | +2,0 % (1 sur 5) | 0,1278 |
| PCA 80 % | 108 | 0,1329 | +0,2 % (3 sur 5) | 0,1276 | +2,2 % (1 sur 5) | 0,1283 |

Entre parenthèses : le nombre de plis améliorés. Un pourcentage positif veut dire « plus d'erreur ».

- **La biographie n'aide pas une fois les 12 variables présentes** : l'erreur augmente de 2,9 %, sur les 5 plis. Le test va dans le même sens.
- **La PCA limite la perte**, sans la supprimer : il reste 2,0 à 2,2 % d'erreur en plus.
- **Sans les 12 variables, on ne peut pas conclure** : avec une PCA, l'erreur ne change presque pas en validation croisée, alors qu'elle baisse de 2,0 à 2,9 % sur le test. On décide sur la validation croisée, donc on ne retient pas la biographie.

**Combien de composantes la PCA garde-t-elle ?** 150 sur 256 pour garder 90 % de la variance, et 108 pour 80 %. C'est presque comme pour BERT paroles (149 et 106) :

![Nombre de composantes gardées par la PCA, pour BERT biographie](baseline_vs_biographies/figures/pca_components.png)

**Pourquoi ?** C'est une hypothèse, le script ne la teste pas. Toutes les chansons d'un artiste ont la même biographie, et le train n'en compte que 3 759. Avec beaucoup de colonnes, XGBoost peut donc reconnaître les artistes et retenir leur danceability, ce qui ne sert à rien pour un nouvel artiste.

L'analyse complète est dans [interpretation.md](baseline_vs_biographies/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : BERT est déjà entraîné et on ne le modifie pas, donc le vecteur d'une biographie est le même dans tous les plis. La PCA, elle, est réapprise dans chaque pli, sur la partie entraînement seulement.

Les fichiers produits sont les mêmes que pour le TF-IDF (`performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`), avec en plus `figures/pca_components.png`.

---

## Doc2Vec et biographies ensemble (`baseline_vs_doc2vec_biographies`)

**Script** : `src/p8_experiments/baseline_vs_doc2vec_biographies.py`, à lancer après `baseline_vs_lyrics_pca.py` et `baseline_vs_biographies.py` (environ 5 minutes).

XGBoost reçoit ici deux textes à la fois : les paroles, avec **Doc2Vec (PCA 80 %)**, et la biographie de l'artiste, avec **BERT biographie (PCA 90 %)**. Pour chacun, c'est la forme qui a la plus petite erreur en validation croisée. La question : la biographie apporte-t-elle quelque chose quand Doc2Vec est déjà là ?

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| B. Baseline + 12 variables | A | 0,1248 | 5 sur 5 | 0,1274 | 0,453 |
| C. Baseline + Doc2Vec (PCA 80 %) | A | 0,1269 | 5 sur 5 | 0,1295 | 0,434 |
| C. Baseline + Doc2Vec (PCA 80 %) + BERT biographie (PCA 90 %) | C sans biographie | 0,1288 | 1 sur 5 | 0,1280 | 0,448 |
| **D. Baseline + 12 variables + Doc2Vec (PCA 80 %)** | B | **0,1239** | 5 sur 5 | **0,1261** | **0,464** |
| D. Baseline + 12 variables + Doc2Vec (PCA 80 %) + BERT biographie (PCA 90 %) | D sans biographie | 0,1262 | 1 sur 5 | 0,1267 | 0,458 |

- **La biographie n'aide pas non plus quand Doc2Vec est déjà là** : l'erreur en CV augmente de 1,5 % sans les 12 variables, et de 1,8 % avec elles.
- **Doc2Vec, lui, reste utile quand la biographie est là** : il fait baisser l'erreur sur les 5 plis, sans comme avec les 12 variables.

L'analyse complète est dans [interpretation.md](baseline_vs_doc2vec_biographies/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite** : Doc2Vec et les deux PCA sont réappris dans chaque pli, sur la partie entraînement seulement.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

---

## Le modèle complet : paroles + biographies (`baseline_vs_best_texts`)

**Script** : `src/p8_experiments/baseline_vs_best_texts.py`, à lancer après `baseline_vs_lyrics_bert_finetuned.py` et `baseline_vs_biographies.py` (environ 2 minutes).

On réunit la meilleure forme de chaque texte, choisie sur la validation croisée : **BERT paroles fine-tuné** pour les paroles (1 colonne), et **BERT biographie (PCA 90 %)** pour les biographies (150 colonnes).

| Modèle | Comparé à | RMSE en CV | Plis améliorés | RMSE test | R² test |
|---|---|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | – | 0,1359 | 0,377 |
| B. Baseline + 12 variables | A | 0,1248 | 5 sur 5 | 0,1274 | 0,453 |
| C. Baseline + BERT paroles fine-tuné | A | 0,1245 | 5 sur 5 | 0,1264 | 0,461 |
| C. Baseline + BERT paroles fine-tuné + BERT biographie (PCA 90 %) | C sans biographie | 0,1275 | 0 sur 5 | 0,1277 | 0,450 |
| **D. Baseline + 12 variables + BERT paroles fine-tuné** | B | **0,1232** | 5 sur 5 | **0,1249** | **0,474** |
| D. Baseline + 12 variables + BERT paroles fine-tuné + BERT biographie (PCA 90 %) | D sans biographie | 0,1265 | 0 sur 5 | 0,1266 | 0,459 |

- **La biographie n'aide pas** : l'erreur en CV augmente de 2,4 % sans les 12 variables, et de 2,7 % avec elles, sur les 5 plis. Le test le confirme.
- **Le meilleur modèle de toutes les expériences est donc le D sans biographie**, en CV comme sur le test. Par rapport à la baseline, son erreur baisse de 7,1 % en CV et de 8,1 % sur le test.
- **Il reste simple** : 16 variables, dont une seule pour le BERT fine-tuné.

L'analyse complète est dans [interpretation.md](baseline_vs_best_texts/interpretation.md), écrite à la main : à relire si on relance le script.

**Pas de fuite vers le test** : le score d'une chanson vient toujours d'un BERT qui ne l'a jamais vue, et la PCA est réapprise dans chaque pli.

Les fichiers produits sont les mêmes que pour le TF-IDF : `performances.csv`, `fold_scores.csv` et `figures/models_rmse.png`.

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
| `experiments_table.csv` | **Une ligne par expérience** : `experiment`, `date`, `n_features`, `best_model`, `cv_rmse_mean`, `cv_rmse_std`, `test_rmse`, `test_r2`. Elle ne contient que les expériences de `FEATURE_SETS` |
| `summary/summary.csv` (+ image) | **Le grand tableau** : une ligne par texte, sans puis avec les 12 variables |
| `summary/figures/summary.png` | La RMSE de chaque modèle, sans puis avec les 12 variables (fonction `viz.plot_models_rmse`, avec les deux groupes côte à côte) |

---

## Outils communs utilisés (`src/outils/`)

`display.py` et `config.py` sont décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `COMMON_PATH`, `EXPERIMENTS_DIR`, `EXPERIMENTS_TABLE_PATH`, `TARGET`, `RANDOM_STATE`, `TEST_SIZE`, `CV_FOLDS`, `GROUP_COLUMN`, `N_ITER`, `FEATURE_SETS` |
| `models.py` | `make_preprocessing`, `dummy`, `random_forest`, `xgboost` |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `viz.py` | `plot_model_comparison` (barres horizontales, meilleur modèle en haut), `plot_best_model_diagnostics` (nuage prédit / réel avec la diagonale de la prédiction parfaite, et histogramme des erreurs avec leur écart-type), `plot_models_rmse` (la RMSE de chaque modèle en CV et sur le test, en deux groupes : sans puis avec les 12 variables ; elle fait la figure de chaque expérience et celle du grand tableau), `render_table` (le grand tableau en image) |
