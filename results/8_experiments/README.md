# Partie 8 : expériences de modélisation

> **En bref** : on prédit la **danceability** d'un morceau, puis on mesure l'erreur sur des morceaux que le modèle n'a jamais vus. Le modèle de départ, la **baseline**, ne connaît que les métadonnées Spotify. On lui ajoute ensuite ce qu'on a tiré des paroles et des biographies (parties 5 et 6), puis du graphe des artistes (partie 7), avec **exactement les mêmes morceaux et le même protocole**, pour mesurer ce que chaque ajout apporte. **Le meilleur modèle** réunit la baseline, les 10 variables des paroles, Doc2Vec (6 colonnes) et DeepWalk (6 colonnes) : par rapport à la baseline seule, l'erreur baisse de 8,9 % en validation croisée et de 11,6 % sur le test. Sans le graphe, elle baisse de 7,0 % en validation croisée.

| | |
|---|---|
| **Scripts** | Dans `src/p8_experiments/` : `baseline.py`, `baseline_vs_lyrics_features.py`, `baseline_vs_texts.py`, `baseline_vs_graph.py`, puis `final_model.py` |
| **Lancement** | `uv run python src/p8_experiments/<script>`, dans cet ordre |
| **Besoins** | Le jeu commun (partie 4), les 10 variables des paroles (partie 5), les vecteurs des textes (partie 6) et ce qu'on a tiré du graphe (partie 7). S'il manque un fichier, le script s'arrête avec un message qui dit quoi lancer |
| **Sorties** | Un dossier par script, dans `results/8_experiments/` |

## Les cinq scripts et leur rôle

| Script | La question posée | Durée | Dossier de résultats |
|---|---|---|---|
| 1. `baseline.py` | Que peut-on prédire avec les seules métadonnées du morceau ? | 5 min | `baseline/` |
| 2. `baseline_vs_lyrics_features.py` | Les 10 variables des paroles aident-elles, et lesquelles surtout ? | 3 min | `baseline_vs_lyrics_features/` |
| 3. `baseline_vs_texts.py` | Et si on donne au modèle le texte lui-même, transformé en nombres ? | 40 min | `baseline_vs_texts/` |
| 4. `baseline_vs_graph.py` | Le graphe des artistes ajoute-t-il encore quelque chose ? | 7 min | `baseline_vs_graph/` |
| 5. `final_model.py` | Que prédit le meilleur modèle pour chaque chanson du test, et quelles variables utilise-t-il le plus ? | 3 min | `final_model/` |

Le script 1 règle le modèle. Les scripts 2, 3 et 4 reprennent ses réglages sans les changer : seules les variables changent. **Un écart entre deux modèles vient donc forcément de leurs variables.**

---

## Tous les résultats des textes en un tableau

*Les résultats du graphe sont [plus bas](#script-4--le-graphe-baseline_vs_graphpy).*

Un même texte peut donner plus ou moins de colonnes au modèle. On a donc essayé plusieurs versions de chacun, et ce tableau ne montre que **la meilleure** (toutes les autres sont [plus bas](#quelle-version-de-chaque-texte-garder-)).

Une ligne = un texte ajouté au modèle. Chaque texte est testé deux fois : avec **la baseline seule** (à gauche), puis avec **la baseline et les 10 variables** des paroles (à droite, « + 10 var. »). La première ligne donne les deux modèles sans texte.

| Texte ajouté | Colonnes | Baseline : RMSE CV (écart-type) | Plis gagnés | + 10 var. : RMSE CV (écart-type) | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| sans texte | – | 0,1326 (0,0022) | – | 0,1250 (0,0014) | – |
| TF-IDF (SVD, 12 colonnes) | 12 | 0,1279 (0,0015) | 5 sur 5 | 0,1243 (0,0016) | 5 sur 5 |
| Doc2Vec (6 colonnes) | 6 | 0,1263 (0,0013) | 5 sur 5 | **0,1233** (0,0015) | 5 sur 5 |
| BERT paroles (PCA 80%) | 106 | 0,1265 (0,0014) | 5 sur 5 | 0,1249 (0,0015) | 4 sur 5 |
| BERT paroles fine-tuné | 1 | **0,1250** (0,0016) | 5 sur 5 | 0,1235 (0,0014) | 5 sur 5 |
| BERT biographie (PCA 80%) | 108 | 0,1331 (0,0013) | 1 sur 5 | 0,1277 (0,0014) | 0 sur 5 |
| Doc2Vec (6 colonnes) + BERT biographie (PCA 80%) | 114 | 0,1283 (0,0010) | 5 sur 5 | 0,1258 (0,0016) | 1 sur 5 |
| BERT paroles fine-tuné + BERT biographie (PCA 80%) | 109 | 0,1271 (0,0010) | 5 sur 5 | 0,1255 (0,0012) | 2 sur 5 |

**Comment le lire** :
- **RMSE** : l'erreur typique du modèle, donc plus bas = mieux. Tout est mesuré en **validation croisée (CV)** : le test est réservé à la baseline et au modèle final. En gras : le meilleur de chaque colonne.
- **Écart-type**, entre parenthèses : de combien l'erreur change d'un pli à l'autre.
- **Plis gagnés** : sur combien des 5 plis le texte fait baisser l'erreur, par rapport au même modèle sans texte (la première ligne). « 5 sur 5 » veut dire que le gain est régulier.
- **Colonnes** : le nombre de colonnes que le texte donne à XGBoost.
- **BERT paroles** et **BERT paroles fine-tuné** lisent les paroles de la chanson. **BERT biographie** lit la biographie Wikipédia de l'artiste.
- **Les deux dernières lignes** ajoutent deux textes à la fois. Pour voir l'effet de la biographie, il faut comparer leur RMSE à celle des paroles seules : 0,1258 contre 0,1233 pour Doc2Vec, et 0,1255 contre 0,1235 pour le BERT fine-tuné, avec les 10 variables.

La même chose en image. Plus la barre est courte, mieux c'est, et le trait en pointillés marque la RMSE de la baseline seule :

![RMSE de chaque modèle, sans puis avec les 10 variables](baseline_vs_texts/figures/texts_rmse.png)

**Attention à l'axe** : il commence à 0,115, et non à 0. Sur un axe qui part de 0, toutes les barres auraient presque la même longueur. Il faut donc comparer les chiffres écrits au bout des barres : une barre deux fois plus longue ne veut pas dire une erreur deux fois plus grande.

**Ce qu'il faut retenir** :
1. **Le meilleur modèle de texte réunit la baseline, les 10 variables et Doc2Vec en 6 colonnes.** C'est lui qui reçoit ensuite le graphe. Sa RMSE est de 0,1233 en CV, contre 0,1326 pour la baseline.
2. **Le BERT fine-tuné est à égalité avec lui.** Avec les 10 variables, il est à 0,1235 en CV. On garde Doc2Vec, qui a la plus petite erreur et coûte beaucoup moins de calcul, mais l'écart est trop petit pour dire que l'un est vraiment meilleur que l'autre.
3. **Les 10 variables des paroles apportent le plus** : 5,7 % d'erreur en moins à elles seules. Parmi les textes, seul le BERT fine-tuné fait aussi bien sans elles (0,1250 dans les deux cas).
4. **Le TF-IDF et BERT sans fine-tuning apportent très peu** une fois les 10 variables présentes : 0,6 % et 0,1 % d'erreur en moins.
5. **Peu de colonnes suffisent.** Doc2Vec fait mieux avec 6 colonnes qu'avec 100, et, avec les 10 variables, le TF-IDF fait mieux avec 12 colonnes qu'avec ses 1 000 mots.
6. **La biographie n'aide pas.** Une fois les 10 variables présentes, elle augmente l'erreur, même après une PCA. C'est aussi le cas quand on l'ajoute à Doc2Vec ou au BERT fine-tuné.
7. **À lire avec prudence** : une fois les 10 variables présentes, les gains sont petits. Même le meilleur texte ne fait baisser l'erreur que de 1,4 % en CV. Les hyperparamètres sont ceux de la baseline : un nouveau réglage pourrait changer l'ordre de modèles très proches.

---

## Le protocole, identique pour toutes les expériences

| Étape | Règle | Pourquoi |
|---|---|---|
| Séparation | 80 % train, 20 % test (`TEST_SIZE = 0.2`), faite une seule fois en partie 4 (graine 42) et enregistrée dans la colonne `split` | Toutes les expériences utilisent le même découpage |
| Groupée par artiste | Tous les morceaux d'un artiste (`main_artist`) vont du même côté | Le test ne contient que des artistes jamais vus. Sinon, le modèle pourrait « reconnaître » un artiste et redonner sa danceability habituelle : ce serait une **fuite de données**, et le score serait trop optimiste |
| Stratifiée | Le train et le test ont la même répartition de danceability | Un test qui aurait, par hasard, plus de morceaux très dansants fausserait la mesure |
| Validation croisée | 5 plis sur le train (`CV_FOLDS = 5`), groupés par artiste eux aussi, les mêmes pour tous les modèles | Régler et comparer les modèles sans jamais toucher au test |
| Recherche aléatoire | 15 combinaisons d'hyperparamètres tirées au hasard par modèle (`N_ITER = 15`), pour la baseline seulement | Explorer de larges plages pour un temps de calcul raisonnable |
| Choix du modèle | Sur la RMSE moyenne en validation croisée | **Jamais sur le test**, sinon le test ne mesurerait plus une erreur honnête |
| Mesure finale | RMSE, MAE et R² sur le test, **pour la baseline et le modèle final seulement** | Erreur sur des morceaux et des artistes jamais vus |

**Les mesures** :
- **RMSE** (racine de l'erreur quadratique moyenne) : l'erreur typique, en unités de danceability (de 0 à 1). Elle pénalise fortement les grosses erreurs. C'est le critère principal ;
- **MAE** (erreur absolue moyenne) : l'écart moyen entre la prédiction et la vraie valeur ;
- **R²** : la part de la variance de la danceability expliquée par le modèle. 0 veut dire pas mieux que prédire la moyenne, 1 veut dire parfait.

### Pourquoi une validation croisée quand il n'y a rien à régler ?

Dans la baseline, la validation croisée sert à régler les hyperparamètres et à choisir le modèle. Dans les expériences suivantes, les hyperparamètres sont fixés : elle sert à **choisir les variables**, pour deux raisons.

1. **Ne pas choisir sur le test.** Si on gardait le modèle qui a le meilleur score sur le test, ce score serait trop optimiste, puisque le test aurait servi à le choisir. Les scripts ne mesurent donc le test que pour deux modèles, une fois le choix fait en validation croisée : la baseline (`baseline.py`) et le modèle final (`final_model.py`).
2. **Avoir 5 mesures au lieu d'une.** Un écart mesuré une seule fois peut être dû au hasard.

Un exemple, avec l'ajout du TF-IDF (ses 1 000 mots) aux 10 variables des paroles (RMSE, dans `baseline_vs_texts/fold_scores.csv`) :

| Pli | Baseline + 10 variables | Baseline + 10 variables + TF-IDF | Le TF-IDF aide ? |
|---:|---:|---:|---|
| 1 | 0,1237 | 0,1242 | non |
| 2 | 0,1274 | 0,1278 | non |
| 3 | 0,1249 | 0,1250 | non |
| 4 | 0,1243 | 0,1238 | **oui** |
| 5 | 0,1248 | 0,1253 | non |

Avec le pli 4 seulement, on aurait conclu que le TF-IDF aide. Les 5 plis montrent que non. C'est de là que viennent les « 5 sur 5 » et « 1 sur 5 » des tableaux de résultats.

### Les fonctions communes (`src/outils/evaluation.py`)

Les scripts 2, 3 et 4 évaluent leurs modèles avec les mêmes fonctions :

| Fonction | Rôle |
|---|---|
| `load_table()` | Lit le jeu commun et lui ajoute les 10 variables des paroles |
| `make_pairs(df)` | Prépare les 6 couples (morceaux d'entraînement, morceaux évalués) : les 5 plis du train, puis le test. Les comparaisons ne prennent que les 5 plis : `make_pairs(df)[:5]` |
| `train_model(train, extra_features)` | Entraîne XGBoost, et renvoie le modèle avec la liste de ses colonnes |
| `train_and_predict(train, evaluated, extra_features)` | Entraîne XGBoost, puis prédit la danceability des morceaux de `evaluated` |
| `fit_and_score(train, evaluated, extra_features)` | Entraîne XGBoost avec la baseline + `extra_features` et les hyperparamètres relus dans `baseline/run_info.json`, puis calcule la RMSE, la MAE et le R² sur les morceaux évalués |

---

## Script 1 : la baseline (`baseline.py`)

**Les variables** (`BASELINE_NUMERIC` et `BASELINE_CATEGORICAL` de `config.py`) :

| Variables | Lesquelles | Comment le modèle les reçoit |
|---|---|---|
| Numériques | `duration_ms`, `explicit` | Telles quelles |
| Catégorielles | `track_genre` (110 genres) | En one-hot : une colonne 0/1 par genre |

**Le déroulement** :

```
lecture du jeu commun
evaluate_models(df, models)          règle les 3 modèles en CV sur le train, puis mesure le meilleur sur le test
affichage des résultats
save_results(…)                      fichiers et figures dans baseline/
```

### `evaluate_models(df, models)`

**Rôle** : régler chaque modèle sur le train, puis mesurer le meilleur sur le test.

**Entrées** : la table, et un dictionnaire `{nom affiché: (pipeline, plages d'hyperparamètres)}`.

**Comment** :
1. Sépare le train et le test en relisant la colonne `split` du jeu commun : rien n'est tiré au hasard ici. Le découpage lui-même (`StratifiedGroupKFold`) est expliqué dans le [README de la partie 4](../4_common_dataset/README.md). Affiche la taille du train et du test, ainsi que le nombre d'artistes de chaque côté (aucun en commun).
2. Crée les plis de validation croisée : `GroupKFold(n_splits=5, shuffle=True, random_state=42)`, groupés par artiste.
3. Pour chaque modèle :
   - `RandomizedSearchCV` tire 15 combinaisons d'hyperparamètres dans les plages du modèle, évalue chacune sur les 5 plis, puis **réentraîne la meilleure sur tout le train**. Trois mesures sont calculées (`SCORING`) : la RMSE, la MAE et le R². `refit="rmse"` : c'est la RMSE qui choisit. Les erreurs sont en négatif, car scikit-learn maximise toujours un score. `n_jobs=-1` utilise tous les cœurs du processeur ;
   - les 5 RMSE de la meilleure combinaison sont relues dans `search.cv_results_` (colonnes `split0_test_rmse` à `split4_test_rmse`, remises en positif), pour en tirer la moyenne et l'écart-type. Dans ces noms, « test » veut dire le pli évalué, pas notre jeu de test.
4. Trie les modèles du meilleur au moins bon sur la RMSE moyenne en CV.
5. Le premier de la liste, réentraîné sur tout le train, prédit le test. **Les deux autres ne le voient jamais.**

**Renvoie** :
- `summary` : une ligne par modèle (mesures en CV et meilleurs hyperparamètres) ;
- `test_scores` : la RMSE, la MAE et le R² du meilleur modèle sur le test ;
- `predictions` : une ligne par morceau du test (`track_id`, vraie valeur, prédiction du meilleur modèle).

### `save_results(summary, test_scores, predictions)`

**Rôle** : enregistrer les résultats dans `results/8_experiments/baseline/`.

**Comment** :
1. **Supprime** le dossier s'il existe (`shutil.rmtree`), puis le recrée : une relance remplace les anciens résultats.
2. Écrit `models_summary.csv`, `predictions.csv` et `run_info.json`. Ce dernier est écrit avec `json.dump`, `indent=2` pour un champ par ligne et `ensure_ascii=False` pour garder les accents. **Les scripts 2 et 3 y relisent les hyperparamètres du meilleur modèle.**
3. Dessine les 2 figures dans `figures/`.

### Les modèles (`src/outils/models.py`)

`make_preprocessing(numeric, categorical)` est le prétraitement, **le même pour tous les modèles** (un `ColumnTransformer`) :
- les catégorielles passent dans un `OneHotEncoder`. `handle_unknown="ignore"` : un genre absent du train ne fait pas planter le test. `sparse_output=False` donne une matrice dense : avec une matrice creuse, XGBoost prendrait les 0 non stockés (par ex. `explicit = 0`) pour des valeurs manquantes ;
- les numériques passent telles quelles (`"passthrough"`).

Ensuite, **un modèle = une fonction**, qui renvoie `(pipeline, plages d'hyperparamètres)`. Le pipeline enchaîne le prétraitement (`"pre"`) et le modèle (`"model"`), d'où les noms d'hyperparamètres en `model__…`. Tous les modèles utilisent la graine `RANDOM_STATE = 42`.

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

### Résultats de la baseline

Lancement du 29/12/2026, sur le jeu commun (environ 5 minutes sur 12 cœurs).

- **Train** : 21 055 morceaux de 3 885 artistes. **Test** : 5 264 morceaux de 970 autres artistes, aucun en commun avec le train.
- **Variables** : `track_genre`, `duration_ms`, `explicit`.

| Modèle | RMSE en CV | Écart-type entre les plis | MAE en CV | R² en CV |
|---|---:|---:|---:|---:|
| **XGBoost** | **0,1326** | 0,0022 | **0,1051** | **0,401** |
| Random Forest | 0,1365 | 0,0021 | 0,1086 | 0,366 |
| Dummy (moyenne) | 0,1720 | 0,0018 | 0,1389 | −0,007 |

- **Modèle retenu : XGBoost**, choisi sur la RMSE en CV. Ses meilleurs hyperparamètres : `learning_rate` 0,060, `max_depth` 5, `min_child_weight` 9, `n_estimators` 660, `subsample` 0,81.
- **En CV**, son erreur est de 0,133, contre 0,172 pour la prédiction naïve (la moyenne), soit 23 % de moins.
- **Sur le test**, sa RMSE est de 0,1369, sa MAE de 0,1085 et son R² de 0,365 : avec les seules métadonnées, il explique environ **36 % de la variance** de la danceability.
- La RMSE du test est un peu plus élevée que celle de la CV, un écart d'environ deux fois l'écart-type entre les plis. Dans les deux cas, les artistes évalués n'ont jamais été vus.
- C'est la référence à battre pour les expériences suivantes : elles utilisent XGBoost, avec les hyperparamètres trouvés ici et les mêmes morceaux.

---

## Script 2 : les 10 variables des paroles (`baseline_vs_lyrics_features.py`)

Il compare 12 modèles, réunis dans le dictionnaire `MODELS` (nom du modèle → variables ajoutées à la baseline) :
- **A** : la baseline ;
- **B** : la baseline + les 10 variables des paroles (`LYRICS_FEATURES` de `config.py`) ;
- **C** : la baseline + une seule variable, pour chacune des 10.

| Modèle | RMSE en CV (écart-type) | R² en CV | Plis gagnés |
|---|---:|---:|---:|
| A. Baseline | 0,1326 (0,0022) | 0,401 | – |
| **B. Baseline + 10 variables** | **0,1250** (0,0014) | **0,467** | **5 sur 5** |
| C. Meilleure variable seule : `words_per_minute` | 0,1257 (0,0018) | 0,462 | 5 sur 5 |

Les 10 variables améliorent la baseline sur les 5 plis, et le débit de paroles explique l'essentiel du gain. Sept variables ne font pas nettement mieux que `is_instrumental` seule. L'analyse complète est dans [interpretation.md](baseline_vs_lyrics_features/interpretation.md), écrite à la main : à relire si on relance le script.

| Fonction | Rôle |
|---|---|
| `evaluate_models(df)` | Mesure les 12 modèles sur les 5 plis. Renvoie une ligne par modèle et par pli |
| `add_gains(scores)` | Compare chaque modèle à la baseline, sur le même pli. Un gain positif veut dire « mieux » |
| `build_performances(scores)` | Résume chaque modèle en une ligne : moyenne des plis, gains, nombre de plis gagnés |
| `rank_features(fold_scores, performances)` | Classe les 10 variables sur leur gain moyen de RMSE en CV, et compare chacune à `is_instrumental` seule |

---

## Script 3 : les textes (`baseline_vs_texts.py`)

### Le principe : plusieurs versions par texte, et on garde la meilleure

1. **Essayer** plusieurs versions de chaque texte, de la plus grande à la plus petite, en validation croisée seulement ;
2. **garder** celle qui a la plus petite RMSE en CV avec les 10 variables, car c'est le modèle final ;
3. **comparer** les meilleures versions entre elles, sur les mêmes 5 plis. C'est le grand tableau du début.

Le test ne sert donc jamais ici.

Toutes les versions sont dans un seul dictionnaire, `VERSIONS`. En voici un extrait :

```python
VERSIONS = {
    "TF-IDF": {"TF-IDF (1 000 mots)": [("tfidf", None)], "TF-IDF (SVD, 100 colonnes)": [("svd", 100)], ...},
    "Doc2Vec": {"Doc2Vec (100 colonnes)": [("doc2vec", 100)], "Doc2Vec (50 colonnes)": [("doc2vec", 50)], ...},
    "BERT paroles": {"BERT paroles (256 nombres)": [("bert", None)], "BERT paroles (PCA 90%)": [("bert", 0.90)], ...},
}
```

Chaque version donne **son nom**, **d'où viennent ses colonnes** et **combien on en garde** : un nombre de colonnes pour la SVD et Doc2Vec, une part de la variance pour la PCA, et `None` pour tout garder. `COMBINATIONS` donne ensuite les textes à réunir : les paroles et la biographie.

**Pour tester un texte de plus** :

| Le nouveau texte… | Ce qu'il faut ajouter |
|---|---|
| réunit deux textes déjà là | Une ligne dans `COMBINATIONS` |
| a ses colonnes dans un fichier déjà calculé | La lecture du fichier dans `load_texts()`, le nom des colonnes dans `SAVED_COLUMNS` et une ligne dans `VERSIONS` |
| apprend sur les chansons | Une petite fonction sur le modèle de `add_doc2vec()`, appelée dans `train_and_score()`, et une ligne dans `VERSIONS` |

**Si on relance le script**, seuls les scores absents de `fold_scores.csv` sont calculés. Un calcul arrêté reprend donc où il en était. Pour tout refaire, il faut supprimer ce fichier.

### Les fonctions

| Fonction | Rôle |
|---|---|
| `load_texts()` | Lit le jeu commun, les 10 variables, les mots propres (lemmes) et les vecteurs de BERT |
| `add_tfidf(train, evaluated)` | Apprend le TF-IDF sur les morceaux d'entraînement, puis ajoute une colonne par mot aux deux tables |
| `add_svd(train, evaluated, size)` | Apprend le même TF-IDF, puis résume ses 1 000 mots en `size` colonnes avec une SVD |
| `add_doc2vec(train, evaluated, size, dm=0)` | Apprend Doc2Vec, avec `size` colonnes. `dm=1` : l'autre variante, PV-DM |
| `reduce_with_pca(train, evaluated, columns, share)` | Réduit un vecteur de BERT avec une PCA, qui garde la part `share` de la variance |
| `train_and_score(text, sources, fold, train, evaluated)` | Prépare les colonnes d'un texte, puis entraîne et mesure ses deux modèles |
| `evaluate(scores, text, sources, pairs)` | Recommence sur chaque pli, puis enregistre les scores. Ne refait pas ceux qui existent déjà |
| `cv_rmse(scores, texts)` | Calcule la RMSE moyenne des 5 plis de chaque texte |
| `rose_twice(errors)` | Dit si l'erreur vient de remonter deux fois de suite |
| `evaluate_versions(scores, pairs)` | Essaie les versions de chaque texte, et s'arrête quand `rose_twice()` répond oui |
| `choose_texts(scores)` | Garde la meilleure version de chaque texte et ajoute les combinaisons |
| `build_table(scores, texts)` | Fait les deux tableaux : toutes les versions, puis le résumé |
| `make_figures(df, scores, summary, best)` | Dessine les six figures |

### Pas de fuite : ce qui est réappris, et ce qu'on peut relire

**La règle** : tout ce qui apprend sur les chansons doit être réappris dans chaque pli, sans les chansons évaluées.

| Texte | Dans chaque pli | Pourquoi |
|---|---|---|
| TF-IDF, Doc2Vec | **Réappris** (`learn_tfidf()` et `learn_doc2vec()` de la partie 6) | Leurs mots, leurs poids et leur réseau viennent des chansons. Le script ne relit donc pas `lyrics_tfidf.parquet` ni `lyrics_doc2vec.parquet` pour les évaluer, car ils sont appris sur tout le train |
| SVD, PCA | **Réapprises** | Leurs colonnes sont calculées à partir des textes |
| BERT paroles, BERT biographie | Relus | BERT est déjà entraîné et on ne le modifie pas : le vecteur d'un texte ne dépend que de ce texte |
| BERT paroles fine-tuné | Relu | Chaque chanson a été prédite par un BERT qui ne l'a jamais vue. C'est le [cross-fitting](../6_text_mining/lyrics/README.md#le-cross-fitting--pourquoi-6-bert-), expliqué avec un schéma dans la partie 6 |

### Quelle version de chaque texte garder ?

**Pourquoi réduire ?** Chaque colonne de plus donne à XGBoost une occasion d'apprendre par cœur des détails du train. Moins de colonnes peut donc donner un meilleur modèle. Chaque texte a sa façon de réduire :

| Texte | Comment on réduit | Pourquoi cette façon |
|---|---|---|
| TF-IDF | Une **SVD** résume les 1 000 mots | Elle regroupe les mots qui apparaissent dans les mêmes chansons |
| Doc2Vec | On lui demande un vecteur plus court | Sa taille se choisit avant l'apprentissage : une PCA ensuite est inutile |
| BERT | Une **PCA** garde 90 % ou 80 % de la variance | Sa taille est fixée d'avance, on ne peut réduire qu'après |
| BERT fine-tuné | Rien | Il n'a qu'une colonne |

**Quelles tailles essayer, pour la SVD et Doc2Vec ?** Aucune formule ne donne la meilleure taille : il faut essayer.
- **On part de 100**, la valeur conseillée par [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) pour une SVD sur du texte, et la valeur par défaut de [gensim](https://radimrehurek.com/gensim/models/doc2vec.html) pour Doc2Vec.
- **On divise environ par 2** à chaque fois : 100, 50, 25, 12, 6, 3, 2. Passer de 100 à 95 colonnes ne changerait presque rien, alors que passer de 12 à 6 en retire la moitié. On couvre ainsi toutes les tailles en peu d'essais.
- **On s'arrête quand l'erreur remonte deux fois de suite**, avec les 10 variables. Une seule hausse peut être due au hasard : pour Doc2Vec, l'erreur remonte entre 25 et 12 colonnes, puis redescend.

En gras, la version gardée :

| Version | Baseline : RMSE CV (écart-type) | Plis | + 10 var. : RMSE CV (écart-type) | Plis |
|---|---:|---:|---:|---:|
| sans texte | 0,1326 (0,0022) | – | 0,1250 (0,0014) | – |
| TF-IDF (1 000 mots) | 0,1273 (0,0016) | 5 sur 5 | 0,1252 (0,0016) | 1 sur 5 |
| TF-IDF (SVD, 100 colonnes) | 0,1283 (0,0017) | 5 sur 5 | 0,1257 (0,0015) | 0 sur 5 |
| TF-IDF (SVD, 50 colonnes) | 0,1278 (0,0014) | 5 sur 5 | 0,1250 (0,0015) | 3 sur 5 |
| TF-IDF (SVD, 25 colonnes) | 0,1279 (0,0016) | 5 sur 5 | 0,1247 (0,0018) | 3 sur 5 |
| **TF-IDF (SVD, 12 colonnes)** | **0,1279** (0,0015) | **5 sur 5** | **0,1243** (0,0016) | **5 sur 5** |
| TF-IDF (SVD, 6 colonnes) | 0,1286 (0,0019) | 5 sur 5 | 0,1246 (0,0013) | 5 sur 5 |
| TF-IDF (SVD, 3 colonnes) | 0,1297 (0,0021) | 5 sur 5 | 0,1248 (0,0015) | 4 sur 5 |
| Doc2Vec (100 colonnes) | 0,1280 (0,0019) | 5 sur 5 | 0,1248 (0,0015) | 4 sur 5 |
| Doc2Vec (50 colonnes) | 0,1270 (0,0019) | 5 sur 5 | 0,1241 (0,0014) | 5 sur 5 |
| Doc2Vec (25 colonnes) | 0,1265 (0,0019) | 5 sur 5 | 0,1235 (0,0017) | 5 sur 5 |
| Doc2Vec (12 colonnes) | 0,1269 (0,0017) | 5 sur 5 | 0,1237 (0,0016) | 5 sur 5 |
| **Doc2Vec (6 colonnes)** | **0,1263** (0,0013) | **5 sur 5** | **0,1233** (0,0015) | **5 sur 5** |
| Doc2Vec (3 colonnes) | 0,1269 (0,0014) | 5 sur 5 | 0,1237 (0,0018) | 5 sur 5 |
| Doc2Vec (2 colonnes) | 0,1274 (0,0015) | 5 sur 5 | 0,1238 (0,0015) | 5 sur 5 |
| Doc2Vec PV-DM (6 colonnes) | 0,1265 (0,0017) | 5 sur 5 | 0,1239 (0,0015) | 5 sur 5 |
| BERT paroles (256 nombres) | 0,1273 (0,0016) | 5 sur 5 | 0,1257 (0,0015) | 0 sur 5 |
| BERT paroles (PCA 90%) | 0,1268 (0,0015) | 5 sur 5 | 0,1254 (0,0015) | 2 sur 5 |
| **BERT paroles (PCA 80%)** | **0,1265** (0,0014) | **5 sur 5** | **0,1249** (0,0015) | **4 sur 5** |
| **BERT paroles fine-tuné** | **0,1250** (0,0016) | **5 sur 5** | **0,1235** (0,0014) | **5 sur 5** |
| BERT biographie (256 nombres) | 0,1351 (0,0012) | 0 sur 5 | 0,1296 (0,0017) | 0 sur 5 |
| BERT biographie (PCA 90%) | 0,1337 (0,0017) | 1 sur 5 | 0,1277 (0,0014) | 0 sur 5 |
| **BERT biographie (PCA 80%)** | **0,1331** (0,0013) | **1 sur 5** | **0,1277** (0,0014) | **0 sur 5** |

Dans les quatre figures, le dessin de gauche ajoute le texte à la baseline, celui de droite à la baseline et aux 10 variables. Le trait en pointillés est le modèle sans texte : sous ce trait, le texte aide. Le gros point est la version gardée. **Attention aux axes** : ils ne partent pas de 0. Ils ont la même échelle à gauche et à droite, donc les distances au trait se comparent : les textes apportent beaucoup moins une fois les 10 variables présentes.

![TF-IDF : RMSE en CV avec les 1 000 mots, puis avec la SVD](baseline_vs_texts/figures/tfidf_sizes.png)

![Doc2Vec : RMSE en CV selon le nombre de colonnes](baseline_vs_texts/figures/doc2vec_sizes.png)

![BERT paroles : RMSE en CV sans PCA, avec PCA, et avec le fine-tuning](baseline_vs_texts/figures/bert_lyrics.png)

![BERT biographie : RMSE en CV sans puis avec PCA](baseline_vs_texts/figures/bert_biography.png)

- **TF-IDF** : une fois les 10 variables présentes, ses 1 000 mots augmentent l'erreur. Résumés en 12 colonnes, ils la font baisser un peu (−0,6 %).
- **Doc2Vec** : c'est le texte qui gagne le plus à être court. Avec 6 colonnes au lieu de 100, l'erreur baisse sur les 5 plis. À taille égale, l'autre variante de Doc2Vec, **PV-DM**, fait plus d'erreur que la nôtre, PV-DBOW, sur les 5 plis (0,1239 contre 0,1233).
- **BERT paroles** : sans PCA, il augmente un peu l'erreur une fois les 10 variables présentes. La PCA à 80 % corrige cela, et le fine-tuning fait nettement mieux.
- **BERT biographie** : la PCA limite la perte, sans la supprimer.

**À lire avec prudence** : autour de la meilleure taille, les scores sont très proches. Il faut retenir « peu de colonnes suffisent », et non « exactement 6 ».

### Combien de composantes la PCA garde-t-elle ?

Une **PCA** (analyse en composantes principales) remplace les 256 nombres de BERT par de nouvelles colonnes, les composantes, rangées de la plus à la moins importante. On garde les premières, jusqu'à conserver 90 % ou 80 % de la variance, c'est-à-dire de ce qui change d'un texte à l'autre.

La courbe montre la part de la variance gardée avec 1, 2, 3… composantes. On part du seuil, à gauche, on va jusqu'à la courbe, puis on descend pour lire le nombre de composantes gardées :

![Nombre de composantes gardées par la PCA, pour BERT paroles et BERT biographie](baseline_vs_texts/figures/pca_components.png)

| Vecteur | Colonnes au départ | Pour garder 90 % | Pour garder 80 % |
|---|---:|---:|---:|
| BERT paroles | 256 | 149 | 106 |
| BERT biographie | 256 | 150 | 108 |

C'est la PCA du modèle final, apprise sur tout le train. D'un pli à l'autre, le nombre peut changer un peu. Elle est calculée avec des nombres plus précis (64 bits au lieu de 32), pour donner le même résultat quel que soit le nombre de cœurs de l'ordinateur.

**Pourquoi 90 % et 80 % ?** Garder une part de variance fixée à l'avance est une pratique courante, mais le seuil reste un choix subjectif ([Jolliffe et Cadima, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/)). On en essaie donc deux, et c'est la validation croisée qui choisit.

**La limite de la PCA et de la SVD** : elles gardent ce qui change le plus d'un texte à l'autre, sans regarder la danceability. Une colonne utile pour la prédire peut donc être retirée.

### Ce que ça donne, question par question

L'analyse complète, avec les hypothèses, les limites et la conclusion, est dans [interpretation.md](baseline_vs_texts/interpretation.md), écrite à la main : à relire si on relance le script.

**1. Quelle version garder ?** 12 colonnes pour le TF-IDF, 6 pour Doc2Vec, et une PCA à 80 % pour BERT, sur les paroles comme sur les biographies.

**2. Quelle méthode résume le mieux les paroles ?** Sans les 10 variables, le BERT fine-tuné. Avec elles, Doc2Vec et le BERT fine-tuné sont à égalité : ils font baisser l'erreur de 1,4 % et de 1,3 %. Le TF-IDF et BERT ne gagnent que 0,6 % et 0,1 %.

**3. La biographie aide-t-elle ?** Non. Même réduite par une PCA, elle augmente l'erreur de 2,1 % en plus des 10 variables. C'est pareil quand les paroles sont déjà représentées par Doc2Vec (+2,0 %) ou par le BERT fine-tuné (+1,6 %).

---

## Script 4 : le graphe (`baseline_vs_graph.py`)

Le graphe des artistes (partie 7) donne quatre groupes de colonnes, essayés à part puis ensemble : **les centralités** (`degree`, `closeness`, `betweenness`), **le clustering**, **les communautés** et **DeepWalk**, un vecteur par artiste. On les ajoute à deux modèles : la baseline, puis la baseline + textes (les 10 variables et Doc2Vec en 6 colonnes).

| Graphe ajouté | Variables | Baseline : RMSE CV (écart-type) | Plis gagnés | + textes : RMSE CV (écart-type) | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| sans graphe | – | 0,1326 (0,0022) | – | 0,1233 (0,0015) | – |
| centralités | 3 | 0,1336 (0,0024) | 1 sur 5 | 0,1241 (0,0013) | 0 sur 5 |
| clustering | 1 | 0,1340 (0,0022) | 1 sur 5 | 0,1239 (0,0010) | 1 sur 5 |
| communautés | 1 | 0,1292 (0,0029) | 5 sur 5 | 0,1228 (0,0012) | 4 sur 5 |
| **DeepWalk (6 colonnes)** | **6** | **0,1262 (0,0014)** | **5 sur 5** | **0,1208 (0,0015)** | **5 sur 5** |
| tout le graphe | 11 | 0,1267 (0,0017) | 5 sur 5 | 0,1211 (0,0009) | 5 sur 5 |

La communauté est une catégorie, comme le genre : elle compte pour **une seule variable**, même si elle donne 15 colonnes 0/1 au modèle.

L'**écart-type** dit de combien l'erreur change d'un pli à l'autre. Plusieurs écarts entre les modèles sont plus petits que lui : c'est pourquoi le tableau donne aussi les **plis gagnés**, le nombre de plis où l'erreur baisse.

![RMSE des douze modèles, sans puis avec les textes](baseline_vs_graph/figures/graph_rmse.png)

**Ce qu'il faut retenir** :
1. **DeepWalk améliore le meilleur modèle** : 2,0 % d'erreur en moins, sur les 5 plis. Il apporte une information que les paroles n'ont pas.
2. **Les communautés aident surtout la baseline seule** (2,6 % en moins). Avec les textes, elles n'apportent presque plus rien.
3. **Les centralités et le clustering n'aident pas** : savoir de quels artistes on est proche compte plus que la place dans le réseau.
4. **Tout le graphe ensemble ne fait pas mieux que DeepWalk seul** (0,1211 contre 0,1208).
5. **6 colonnes suffisent** pour DeepWalk. La taille est choisie sur la validation croisée, avec les textes :

![DeepWalk : RMSE en CV selon le nombre de colonnes](baseline_vs_graph/figures/deepwalk_sizes.png)

| Fonction | Rôle |
|---|---|
| `load_graph_data()` | Lit la table commune, les lemmes, les cinq mesures et DeepWalk. La communauté devient une colonne 0/1 par groupe : son numéro n'est pas une quantité |
| `evaluate(graphs, pairs)` | Mesure chaque version du graphe, avec chaque modèle de départ, sur chaque pli |
| `cv_rmse(scores, graphs)` | La RMSE moyenne des 5 plis, pour choisir la taille de DeepWalk |
| `build_table(…)` | Écrit les deux tableaux de résultats |

**Pas de fuite** : le graphe vient de ListenBrainz et n'utilise jamais la danceability. Doc2Vec, lui, est réappris sur les morceaux d'entraînement de chaque pli.

L'analyse complète est dans [interpretation.md](baseline_vs_graph/interpretation.md).

---

## Script 5 : les prédictions finales (`final_model.py`)

Le meilleur modèle est déjà choisi : la baseline, les 10 variables, Doc2Vec (6 colonnes) et DeepWalk (6 colonnes). Le script l'entraîne sur tout le train, puis prédit les **5 264 chansons du test**.

| Modèle | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline | 0,1369 | 0,1085 | 0,365 |
| **Modèle final** | **0,1210** | **0,0965** | **0,504** |

En moyenne, une prédiction s'écarte de 0,096 de la vraie valeur (c'est la MAE).

![Prédictions comparées aux vraies valeurs, et distribution des erreurs](final_model/figures/best_model_diagnostics.png)

**Le modèle est prudent** : il prédit trop haut les chansons très peu dansantes, et trop bas les plus dansantes. On le voit à gauche : le nuage est moins incliné que la ligne rouge, qui serait une prédiction parfaite.

### Où le modèle final progresse-t-il ?

| Danceability réelle | Chansons | MAE de la baseline | MAE du modèle final | Baisse |
|---|---:|---:|---:|---:|
| Jusqu'à 0,3 | 550 | 0,203 | 0,174 | 14 % |
| De 0,3 à 0,5 | 1 624 | 0,094 | 0,090 | 4 % |
| De 0,5 à 0,7 | 2 175 | 0,078 | 0,073 | 7 % |
| Plus de 0,7 | 915 | 0,149 | 0,117 | 22 % |

**Les données du web aident surtout aux extrêmes** : sur les chansons très peu ou très dansantes, celles que la baseline prédisait le plus mal.

### Quelles variables comptent le plus ?

**XGBoost le calcule lui-même pendant l'entraînement.** Ses arbres posent des questions comme « le débit dépasse-t-il 90 mots par minute ? ». Chaque question fait baisser l'erreur, et XGBoost note de combien. L'importance d'une variable est **sa part dans toutes ces baisses** : le total fait 100 %.

![Importance de chaque variable dans le modèle final](final_model/figures/variable_importance.png)

| Variable | Source | Importance |
|---|---|---:|
| **DeepWalk (6 colonnes)** | Graphe | **46,2 %** |
| Doc2Vec (6 colonnes) | Paroles | 19,4 % |
| Débit (mots par minute) | Paroles | 12,5 % |
| Genre Spotify | Baseline | 10,0 % |
| Durée | Baseline | 2,9 % |
| Les dix autres | Paroles et baseline | 1,5 % ou moins chacune |

Le genre devient une colonne par genre, et un vecteur a plusieurs colonnes : leurs importances sont additionnées. C'est pourquoi on prend le **total** des baisses (`total_gain`). Par défaut, XGBoost donne leur moyenne, qui ne s'additionne pas.

**Important ne veut pas dire irremplaçable.** Sans DeepWalk, le modèle réentraîné fait 0,1233 en validation croisée, contre 0,1208 avec : il se rabat sur le genre et les paroles, qui contiennent une partie de la même information. L'importance dit donc sur quoi le modèle **s'appuie**, pas ce qu'on perdrait sans la variable.

**Deux limites** : l'importance est mesurée sur les chansons d'entraînement, et elle ne dit pas dans quel sens la variable joue.

---

## Fichiers produits

| Dossier | Fichier | Contenu |
|---|---|---|
| `baseline/` | `models_summary.csv` | Une ligne par modèle, du meilleur au moins bon : `model`, `cv_rmse_mean`, `cv_rmse_std`, `cv_mae_mean`, `cv_r2_mean`, `best_params` |
| | `test_scores.csv` | La RMSE, la MAE et le R² du meilleur modèle sur le test |
| | `predictions.csv` | Une ligne par morceau du test : `track_id`, `y_true` (vraie danceability), puis la prédiction du meilleur modèle |
| | `run_info.json` | Ce que la baseline a utilisé (variables, graine, nombre de plis, date…), et le meilleur modèle avec ses hyperparamètres |
| | `figures/` | `model_comparison.png` : la RMSE des trois modèles. `best_model_diagnostics.png` : prédiction contre vraie valeur, et distribution des erreurs |
| `baseline_vs_lyrics_features/` | `performances.csv` | Une ligne par modèle : scores en CV, gains par rapport à la baseline et nombre de plis gagnés |
| | `ranking.csv` | Les 10 variables classées sur leur gain moyen de RMSE en CV, comparées à `is_instrumental` |
| | `fold_scores.csv` | Scores et gains de chaque modèle sur chaque pli |
| | `figures/` | `models_cv_scores.png` : comparaison des modèles. `feature_gains.png` : classement des gains |
| `baseline_vs_texts/` | `fold_scores.csv` | Les scores de chaque modèle sur chaque pli |
| | `summary.csv` (+ image) | **Le grand tableau** : la meilleure version de chaque texte, sans puis avec les 10 variables |
| | `versions.csv` (+ image) | Toutes les versions essayées, en validation croisée |
| | `figures/` | `texts_rmse.png` : le grand tableau en image. `tfidf_sizes.png`, `doc2vec_sizes.png`, `bert_lyrics.png` et `bert_biography.png` : l'évolution de chaque texte. `pca_components.png` : le nombre de composantes gardées |
| `baseline_vs_graph/` | `fold_scores.csv` | Les scores de chaque modèle sur chaque pli |
| | `summary.csv` (+ image) | Les douze modèles, en validation croisée |
| | `versions.csv` (+ image) | Toutes les tailles de DeepWalk, en validation croisée |
| | `figures/` | `graph_rmse.png` : les douze modèles. `deepwalk_sizes.png` : le choix de la taille |
| `final_model/` | `predictions.csv` | Une ligne par chanson du test : l'identifiant, le titre, l'artiste, le genre, la vraie danceability (`y_true`), les deux prédictions et l'erreur (vraie valeur - modèle final) |
| | `scores.csv` (+ image) | La RMSE, la MAE et le R² des deux modèles sur le test |
| | `error_by_level.csv` (+ image) | La MAE des deux modèles selon la danceability réelle |
| | `importance.csv` (+ image) | L'importance de chaque variable dans le modèle final, en % |
| | `figures/` | `best_model_diagnostics.png` : les prédictions et les erreurs. `variable_importance.png` : les variables, de la plus importante à la moins importante |

Les trois fichiers `interpretation.md` sont écrits à la main à partir de ces tableaux.

---

## Outils communs utilisés (`src/outils/`)

`display.py` et `config.py` sont décrits en détail dans le [README de la partie 1](../1_exploration/README.md).

| Module | Ce qui sert ici |
|---|---|
| `config.py` | Les chemins (`COMMON_PATH`, `EXPERIMENTS_DIR`, `BASELINE_DIR`…), le protocole (`RANDOM_STATE`, `TEST_SIZE`, `CV_FOLDS`, `GROUP_COLUMN`, `N_ITER`) et les variables (`TARGET`, `BASELINE_NUMERIC`, `BASELINE_CATEGORICAL`, `LYRICS_FEATURES`) |
| `models.py` | `make_preprocessing`, `dummy`, `random_forest`, `xgboost` |
| `evaluation.py` | `load_table`, `make_pairs`, `train_model`, `train_and_predict`, `fit_and_score` |
| `files.py` | `check_file` (vérifie qu'un fichier existe, et dit sinon quel script lancer), `save_table` (affiche un tableau, puis l'enregistre en CSV et en image) |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `viz.py` | `plot_model_comparison`, `plot_best_model_diagnostics` (baseline), `plot_enriched_models`, `plot_feature_gains` (10 variables), `plot_texts_rmse`, `plot_pca_components` (textes) |
