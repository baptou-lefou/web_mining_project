# Partie 1 : exploration des données brutes

> **En bref** : on télécharge le dataset Spotify, on l'examine sous toutes ses coutures, on liste ses problèmes avec une piste de nettoyage pour chacun, puis on les illustre par des figures. **Rien n'est modifié** : le nettoyage est fait en partie 2.

| | |
|---|---|
| **Script** | `src/p1_load_explore/explore.py` |
| **Lancement** | `uv run python src/p1_load_explore/explore.py` |
| **Besoin** | Une connexion internet au premier lancement (téléchargement depuis Kaggle) |
| **Entrée** | Le dataset Kaggle `maharshipandya/-spotify-tracks-dataset` |
| **Sorties** | `data/1_raw/raw_dataset_spotify.csv` et ce dossier `results/1_exploration/` |

---

## Déroulement

```
explore()
 ├─ 1. download_raw_data()   télécharge le CSV brut (s'il n'est pas déjà là)
 ├─    lecture du CSV dans un DataFrame df
 ├─ 2. discover(df)          examine df, compte les problèmes  ──> counts
 ├─ 3. diagnose(counts, df)  tableau d'audit : problèmes + pistes de nettoyage
 └─ 4. make_figures(df)      4 figures
```

Le bloc `if __name__ == "__main__":` affiche le grand en-tête « PARTIE 1 » puis appelle `explore()`.

---

## Le fichier brut

**114 000 lignes et 21 colonnes** :

| Type de colonne | Colonnes |
|---|---|
| Identifiant | `track_id` (identifiant Spotify du morceau) |
| Métadonnées | `artists` (plusieurs séparés par `;`), `album_name`, `track_name`, `duration_ms`, `explicit`, `track_genre` (114 genres) |
| Cible | `danceability` (de 0 à 1) |
| Calculées par Spotify | `popularity`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature` |
| Sans intérêt | `Unnamed: 0`, un ancien index (0, 1, 2…) |

---

## Les fonctions, une par une

### `download_raw_data()`

**Rôle** : récupérer le fichier brut.

**Comment** :
1. Si `data/1_raw/raw_dataset_spotify.csv` existe déjà, la fonction l'indique et s'arrête : la partie peut être relancée sans connexion.
2. Sinon, `kagglehub.dataset_download(config.KAGGLE_DATASET, path="dataset.csv")` télécharge **seulement** le fichier `dataset.csv` dans le cache de kagglehub (dans le dossier utilisateur) et renvoie son chemin.
3. `shutil.copy` le copie dans `data/1_raw/`, créé au besoin.

`kagglehub` n'est importé qu'à ce moment-là : inutile de le charger si le fichier est déjà présent. Le CSV brut est fourni dans `data.zip` : le téléchargement ne sert que s'il manque.

### `discover(df)`

**Rôle** : examiner le DataFrame et **compter** les lignes concernées par chaque problème.

**Renvoie** : le dictionnaire `counts` (ex. `counts["missing"] = 1`), réutilisé par `diagnose`. Chaque problème n'est ainsi compté qu'une seule fois.

Chaque sous-partie s'affiche dans le terminal sous un titre numéroté :

| Section | Ce qui est regardé | Comment (pandas) | Fichier écrit |
|---|---|---|---|
| 1.1 | Dimensions et 3 premières lignes | `df.shape` ; `df.head(3).T`, transposé car 21 colonnes ne tiennent pas en largeur | — |
| 1.2 | Types et mémoire utilisée | `df.info()` | — |
| 1.3 | Pour chaque colonne : type, valeurs présentes, manquantes, distinctes | `dtypes`, `notna().sum()`, `isna().sum()`, `nunique()`, réunis dans un DataFrame | `columns_overview.csv` |
| 1.4 | Statistiques des variables numériques, et valeurs hors de [0, 1] pour celles qui doivent y être (`UNIT_COLUMNS`) | `df.describe().T` ; le masque `(x < 0) \| (x > 1)` marque chaque cellule fautive, puis `.any(axis=1)` marque les lignes qui en ont au moins une | `describe_numeric.csv` |
| 1.5 | Statistiques des variables texte : nombre de valeurs, valeurs distinctes, la plus fréquente | `df.describe(include=["object", "string"]).T` | `describe_text.csv` |
| 1.6 | Lignes avec au moins une valeur manquante | `df.isna().any(axis=1)` | — |
| 1.7 | Répartition des variables catégorielles : `track_genre` (10 genres affichés sur 114), `explicit`, `key`, `mode`, `time_signature` | `value_counts()`, une variable après l'autre | `value_counts/<variable>.csv` |
| 1.8 | Valeurs à 0 de `danceability`, `tempo`, `time_signature`, et si ces lignes se recoupent | comparaisons `== 0`, combinées avec `&` | — |
| 1.9 | Doublons : lignes identiques, `track_id` répétés, `track_id` rangés dans plusieurs genres, et exemple du `track_id` le plus répété | `duplicated()` (sans `Unnamed: 0`, différent sur chaque ligne, sinon aucune ligne ne serait identique) ; `groupby("track_id")["track_genre"].transform("nunique")` donne, pour chaque ligne, le nombre de genres de son `track_id` | — |
| 1.10 | Même titre + artiste sous des `track_id` différents | une ligne par `track_id` (`drop_duplicates`), puis une clé `"titre - artistes"` en minuscules et `duplicated()` | — |
| 1.11 | Lignes avec plusieurs artistes (`A;B;C`) | `str.contains(";")` | — |
| 1.12 | Durées anormales : moins de 20 s, plus d'1 h | comparaisons de `duration_ms` aux seuils `MIN_DURATION_MS` et `MAX_DURATION_MS` | — |

### `diagnose(counts, df)`

**Rôle** : rassembler les problèmes comptés dans un **tableau d'audit**. Ce sont des constats : rien n'est modifié.

**Comment** :
1. Une ligne par problème : son nom, le nombre de lignes concernées (lu dans `counts`) et une piste de nettoyage.
2. Une colonne `% du brut` est ajoutée : `100 × lignes concernées / 114 000`, arrondi à 2 décimales.
3. Le tableau est enregistré en CSV, affiché dans le terminal, et enregistré en image avec `viz.render_table`.

**Résultat** :

| Problème détecté | Lignes concernées | % du brut | Piste de nettoyage (appliquée en partie 2) |
|---|---:|---:|---|
| Valeurs manquantes | 1 | 0,00 | Supprimer la ligne (titre, artiste et album absents) |
| Variables hors de [0, 1], dont la danceability | 0 | 0,00 | Aucun problème |
| Durée inférieure à 20 s | 7 | 0,01 | Supprimer (jingles et extraits) |
| Durée supérieure à 1 h | 16 | 0,01 | Supprimer (podcasts, bruit blanc et mix) |
| Lignes entièrement identiques | 450 | 0,39 | Garder une seule ligne |
| Même morceau (même `track_id`) présent dans plusieurs genres | 24 259 | 21,28 | Garder un seul genre, au hasard |
| Même titre et mêmes artistes, mais plusieurs `track_id` différents | 8 534 | 7,49 | Garder la première occurrence |
| Plusieurs artistes (A;B;C) | 30 075 | 26,38 | Isoler l'artiste principal |

Un même morceau peut avoir plusieurs problèmes : on ne peut donc pas additionner les lignes. Pour les doublons, on compte les lignes **en trop** : un morceau présent 9 fois compte pour 8, car on en garde une.

### `make_figures(df)`

**Rôle** : illustrer les problèmes et la cible. Appelle les 4 fonctions de figures de `src/outils/viz.py`, qui enregistrent toutes dans `figures/` :

| Fonction | Figure | Ce qu'elle montre | Comment |
|---|---|---|---|
| `plot_target_distribution` | `target_distribution.png` | La répartition de la danceability, avec sa moyenne et le nombre de morceaux à 0 exactement | histogramme en 50 intervalles, ligne verticale à la moyenne |
| `plot_duration_distribution` | `duration.png` | Les durées en minutes, avec les seuils de 20 s et 1 h et le nombre de lignes au-delà de chacun | 60 intervalles de même largeur en échelle log (`np.logspace`), les deux axes en log pour voir les quelques valeurs extrêmes |
| `plot_genres_per_track` | `genres_per_track.png` | Combien de `track_id` sont rangés dans 1, 2, 3… genres | `groupby("track_id")["track_genre"].nunique()` puis `value_counts()`, en barres avec le nombre au-dessus |
| `plot_genre_danceability` | `genre_danceability.png` | La danceability médiane des 10 genres les plus bas et des 10 plus hauts, avec la médiane globale : le genre explique une bonne part de la danceability | `groupby("track_genre")` puis `median()`, triée ; barres horizontales |

### `explore()`

Enchaîne les étapes : `download_raw_data()`, création du dossier `results/1_exploration/`, lecture du CSV avec `pd.read_csv`, puis `discover`, `diagnose` et `make_figures`.

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/1_raw/raw_dataset_spotify.csv` | Le dataset brut (114 000 × 21), seulement s'il était absent |
| `columns_overview.csv` | Une ligne par colonne : type, valeurs présentes, manquantes, distinctes |
| `describe_numeric.csv` | Statistiques des variables numériques : nombre, moyenne, écart-type, min, quartiles, max |
| `describe_text.csv` | Statistiques des variables texte : nombre, valeurs distinctes, valeur la plus fréquente et sa fréquence |
| `value_counts/track_genre.csv`, `explicit.csv`, `key.csv`, `mode.csv`, `time_signature.csv` | Nombre de lignes par valeur de chaque variable catégorielle |
| `explore_audit.csv` et `explore_audit.png` | Le tableau d'audit, en CSV et en image |
| `figures/*.png` | Les 4 figures |

---

## Outils communs utilisés (`src/outils/`)

Ces modules servent à toutes les parties. Ils sont décrits ici une fois pour toutes.

### `config.py` : les réglages communs

Il n'est jamais lancé : chaque partie l'importe (`from outils import config`). Tous les chemins, la graine et les règles y sont réunis, pour que chaque partie utilise exactement les mêmes. Ceux qui servent ici : `RAW_DATA_DIR`, `RAW_PATH`, `KAGGLE_DATASET`, `EXPLORATION_DIR`, `TARGET`, `UNIT_COLUMNS`, `MIN_DURATION_MS` (20 000 ms), `MAX_DURATION_MS` (3 600 000 ms).

### `display.py` : l'affichage dans le terminal

| Fonction | Rôle |
|---|---|
| `print_part(title)` | Grand en-tête encadré de `=`, affiché avant chaque partie |
| `print_section(title)` | Petit en-tête `--- titre ----`, toujours de la même longueur |
| `format_value(v, decimals=2)` | Met une valeur en texte : séparateur de milliers pour les entiers (`114 000`), 2 décimales pour les réels, `NaN` pour une valeur manquante, `True`/`False` tels quels |
| `print_table(data, title, decimals=2)` | Affiche un DataFrame ou une Series en tableau encadré : chaque cellule passe par `format_value`, les nombres sont alignés à droite et le texte à gauche, puis `to_markdown(tablefmt="rounded_outline")` (bibliothèque `tabulate`) dessine le cadre |

À son import, le module passe aussi la sortie du terminal en UTF-8 : sans cela, les accents et les bordures s'affichent mal sous Windows.

### `files.py` : vérifier un fichier, enregistrer un tableau

| Fonction | Rôle |
|---|---|
| `check_file(path, script)` | Arrête le programme si un fichier n'existe pas encore, avec un message qui dit quel script le produit |
| `save_table(df, title, out_dir, name)` | Affiche un tableau dans le terminal, puis l'enregistre en CSV et en image (`<name>.csv` et `<name>.png`) |

### `viz.py` : figures et tableaux en image

| Fonction | Rôle |
|---|---|
| `_save(fig, out_dir, filename)` | Enregistre une figure (dossier créé si besoin, 150 dpi, bords non coupés), la ferme et affiche son chemin |
| `render_table(df, out_dir, filename)` | Utilisée par `save_table` : enregistre un tableau en image, avec les mêmes nombres mis en forme que dans le terminal (`format_value`) |
| `plot_…` | Les fonctions de figures, décrites avec la partie qui les utilise |

`matplotlib.use("Agg")` permet de créer les figures sans ouvrir de fenêtre.
