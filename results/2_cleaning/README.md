# Partie 2 : nettoyage des données

> **En bref** : on applique au fichier brut les pistes de nettoyage repérées en partie 1. On garde les colonnes utiles, on retire les lignes à problème et les doublons, puis on livre une table propre : **81 186 morceaux, un par ligne**. Chaque étape est tracée dans un journal. Il n'y a pas d'échantillonnage : tous les morceaux restants sont gardés.

| | |
|---|---|
| **Script** | `src/p2_clean/clean.py` |
| **Lancement** | `uv run python src/p2_clean/clean.py` |
| **Besoin** | Le fichier brut, téléchargé par la partie 1. S'il manque, le script s'arrête avec un message qui dit de lancer `p1_load_explore/explore.py` |
| **Entrée** | `data/1_raw/raw_dataset_spotify.csv` (114 000 lignes × 21 colonnes) |
| **Sorties** | `data/2_clean/clean_dataset_spotify.csv` (81 186 × 9) et ce dossier `results/2_cleaning/` |

La table nettoyée est l'entrée de **toute la suite** : les collectes sur le web (partie 3), le jeu commun (partie 4) et, à travers lui, les expériences (partie 8).

---

## Déroulement

```
clean_dataset()
 ├─ lecture du fichier brut
 ├─ sélection des colonnes utiles (KEEP_COLUMNS)
 ├─ étapes 1 à 8, chacune notée dans le journal (log_step)
 ├─ écriture du journal : CSV, terminal, image
 └─ écriture de la table nettoyée
```

Le bloc `if __name__ == "__main__":` affiche le grand en-tête « PARTIE 2 » puis appelle `clean_dataset()`.

---

## Les colonnes gardées

La liste `KEEP_COLUMNS` de `config.py` garde les **métadonnées du morceau** et la cible :

`track_id`, `artists`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre`, `danceability`

Sont exclues volontairement :
- `popularity` et les 11 autres variables audio (`energy`, `valence`, `loudness`, `tempo`, `acousticness`, `speechiness`, `instrumentalness`, `liveness`, `key`, `mode`, `time_signature`). Elles sont calculées par l'algorithme d'analyse audio de Spotify, comme la danceability elle-même. Le projet cherche ce que les informations trouvées **sur le web** apportent à un modèle qui ne connaît que les métadonnées d'un morceau ;
- `Unnamed: 0`, un ancien index sans intérêt.

---

## Les fonctions, une par une

### `log_step(log, label, before, after, reason)`

**Rôle** : noter une étape de nettoyage dans le journal.

**Entrées** : le journal (une liste), le nom de l'étape, le DataFrame avant et après l'étape, et le motif.

**Comment** : elle ajoute au journal la ligne `[étape, lignes retirées, lignes restantes, traitement ou motif]`, où « lignes retirées » vaut `len(before) - len(after)`. Puis elle **renvoie `after`**. Chaque étape s'écrit donc en une seule ligne, qui filtre et note à la fois :

```python
df = log_step(log, "Durée inférieure à 20 s", df, df[df["duration_ms"] >= config.MIN_DURATION_MS], "Jingles et extraits")
```

### `clean_dataset()`

**Rôle** : faire tout le nettoyage et écrire les sorties.

**Comment** :
1. Vérifie que le fichier brut existe, puis le lit avec `pd.read_csv`.
2. Garde les seules colonnes de `KEEP_COLUMNS` : `df = df[config.KEEP_COLUMNS]`.
3. Applique les étapes ci-dessous. Les étapes 7 et 8 ajoutent ou transforment une colonne sans retirer de ligne : elles sont ajoutées au journal directement, avec 0 ligne retirée.
4. Ajoute une ligne « Total » au journal, le transforme en DataFrame, puis `save_table` l'affiche et l'enregistre en CSV et en image.
5. Écrit la table nettoyée. `reset_index(drop=True)` renumérote les lignes de 0 à 81 185, sans ajouter de colonne d'index au fichier.

---

## Les étapes du nettoyage

Les numéros sont ceux des commentaires de `clean.py`.

| Étape | Ce qui est fait | Comment | Lignes retirées | Lignes restantes |
|---|---|---|---:|---:|
| Fichier brut | Point de départ (après la sélection des colonnes) | — | – | 114 000 |
| 1. Valeurs manquantes | Retire la ligne sans titre, artiste ni album | `df.dropna()` | 1 | 113 999 |
| 2. Danceability hors de [0, 1] | Contrôle de sécurité : aucune ligne n'est concernée | `between(0, 1)` | 0 | 113 999 |
| 3. Durée inférieure à 20 s | Retire les jingles et extraits | `duration_ms >= MIN_DURATION_MS` (20 000 ms) | 6 | 113 993 |
| 4. Durée supérieure à 1 h | Retire les podcasts, bruits blancs et mix | `duration_ms <= MAX_DURATION_MS` (3 600 000 ms) | 16 | 113 977 |
| 5. Même morceau (même `track_id`) présent dans plusieurs genres | Un même morceau apparaît une fois par genre : on n'en garde qu'une ligne, avec **un genre tiré au hasard** | mélange des lignes (`sample(frac=1, random_state=42)`), puis `drop_duplicates("track_id")`, qui garde la 1re | 24 257 | 89 720 |
| 6. Même titre et mêmes artistes, mais plusieurs `track_id` différents | Le même morceau publié sous plusieurs `track_id` (single, album, compilation) : on garde le 1er | clé `"titre - artistes"` en minuscules, puis `df[~cle.duplicated()]` | 8 534 | 81 186 |
| 7. Artiste principal isolé | Nouvelle colonne `main_artist` : le 1er artiste de `A;B;C` | `str.split(";").str[0]` | 0 | 81 186 |
| 8. Explicit converti en 1 ou 0 | `True` / `False` deviennent `1` / `0`, lisibles par les modèles | `astype(int)` | 0 | 81 186 |
| **Total** | | | **32 814** | **81 186** |

**Pourquoi tirer le genre au hasard (étape 5) ?** Le fichier brut est trié par genre. Sans mélange, `drop_duplicates` garderait toujours, pour chaque morceau, celui de ses genres qui vient en premier dans l'ordre alphabétique : les genres du début de l'alphabet seraient sur-représentés. La graine fixe (`RANDOM_STATE = 42`) rend le tirage identique à chaque relance.

**Pourquoi les nombres diffèrent un peu de l'audit de la partie 1 ?**
- Étape 3 : 6 lignes au lieu de 7. La 7e, à 0 ms, est la ligne sans titre, déjà retirée à l'étape 1.
- Étape 5 : 24 257 au lieu de 24 259. Un morceau trop court et un morceau trop long étaient chacun présents deux fois : leurs lignes sont déjà parties aux étapes 3 et 4.
- Étape 7 : l'audit compte 30 075 lignes avec plusieurs artistes. Il en reste 20 287 après le retrait des doublons, et aucune n'est supprimée : on ajoute seulement la colonne `main_artist`.
- Les 450 lignes entièrement identiques n'ont pas d'étape à elles : ce sont aussi des `track_id` en double, retirés à l'étape 5.

**À quoi sert `main_artist` ?** C'est l'artiste envoyé aux API de la partie 3, et la colonne de groupe de la séparation train / test, faite en partie 4.

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/2_clean/clean_dataset_spotify.csv` | **La table nettoyée** : 81 186 lignes, une par `track_id`. Les 9 colonnes sont les 8 de `KEEP_COLUMNS` et `main_artist` |
| `results/2_cleaning/cleaning_log.csv` | Le journal : une ligne par étape (`étape`, `lignes retirées`, `lignes restantes`, `traitement ou motif`), plus le total |
| `results/2_cleaning/cleaning_log.png` | Le même journal en image |

---

## Outils communs utilisés (`src/outils/`)

Décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `RAW_PATH`, `CLEAN_DATA_DIR`, `CLEAN_PATH`, `CLEANING_DIR`, `KEEP_COLUMNS`, `TARGET`, `MIN_DURATION_MS`, `MAX_DURATION_MS`, `RANDOM_STATE` |
| `display.py` | `print_part` (en-tête de la partie) |
| `files.py` | `check_file` (le fichier brut existe-t-il ?), `save_table` (journal dans le terminal, en CSV et en image) |
