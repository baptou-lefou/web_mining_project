# Partie 4 : jeu de données commun et découpage train / test

> **En bref** : on repère d'abord les morceaux qui ont des **paroles anglaises** (ou qui sont instrumentaux). On ne garde ensuite que les morceaux présents dans **toutes** les sources (Spotify, paroles, Wikipédia, ListenBrainz), on joint leurs colonnes dans une seule table, et on fait **une fois pour toutes** le découpage train / test. Les métriques des paroles, le text mining et toutes les expériences lisent cette table.

| | |
|---|---|
| **Scripts** | 1. `src/p4_common_dataset/lyrics_clean.py`, puis 2. `src/p4_common_dataset/common_dataset.py` |
| **Lancement** | `uv run python src/p4_common_dataset/lyrics_clean.py` (environ 1 min, pour la détection de la langue), puis `uv run python src/p4_common_dataset/common_dataset.py` (quelques secondes) |
| **Besoins** | La table nettoyée (partie 2) et les collectes LRCLIB, Wikipédia et ListenBrainz (partie 3) |
| **Sorties** | `data/4_common_dataset/lyrics_clean.parquet`, `data/4_common_dataset/common_dataset.csv` et ce dossier |

---

## Pourquoi un jeu commun ?

Pour mesurer ce qu'apporte une source, il faut que **seules les variables changent** d'une expérience à l'autre. Si la baseline était mesurée sur 81 186 morceaux et le modèle avec paroles sur 35 958, on ne saurait pas si l'écart vient des paroles ou des morceaux.

## Script 1, `lyrics_clean.py` : quelles paroles garder ?

| Étape | Ce qui est fait | Lignes retirées | Lignes restantes |
|---|---|---:|---:|
| 0. Fichier LRCLIB | Point de départ : un morceau de la table nettoyée par ligne | 0 | 81 186 |
| 1. Morceau non trouvé | Aucun résultat LRCLIB, ni par `/get` ni par `/search` | 19 266 | 61 920 |
| 2. Trouvé, sans paroles | Ni paroles, ni marqué instrumental : rien à mesurer | 20 | 61 900 |
| 3. Nettoyage du texte | `clean_text()` sur chaque texte (aucune ligne retirée) | 0 | 61 900 |
| 4. Paroles vides après nettoyage | Le texte ne contenait que des balises | 2 | 61 898 |
| 5. Langue non anglaise | Confiance « anglais » < 0,5 (les instrumentaux sont gardés) | 25 940 | **35 958** |

Les 35 958 morceaux gardés se répartissent en **30 105 morceaux chantés en anglais** et **5 853 instrumentaux**.

**Les choix faits ici**
- **Balises entre crochets retirées** : `[Chorus]`, `[Verse 1]`, `[offset:0]`… Elles ne sont pas chantées, et seuls 264 morceaux en contenaient.
- **Lignes entre parenthèses gardées** : ce sont les chœurs, « (ooh) », qui sont bien chantés.
- **Instrumental** = marqué instrumental par LRCLIB **et** sans paroles. Pour les 5 morceaux marqués instrumentaux mais avec des paroles, les paroles l'emportent.
- **Pas de longueur minimum** : un morceau très court reste. Ses métriques sont simplement moins stables.
- **Langue** : le détecteur `lingua` est construit sur **toutes les langues**, pour ne pas forcer un choix entre quelques-unes. Il donne la confiance, entre 0 et 1, que le texte est en anglais. Le seuil de 0,5 change peu de chose :

| Seuil | 0,3 | **0,5** | 0,7 | 0,9 |
|---|---:|---:|---:|---:|
| Morceaux chantés gardés | 30 176 | **30 105** | 30 039 | 29 944 |

Les langues retirées sont surtout le portugais (6 443), l'espagnol (6 429), le japonais (1 857), le chinois (1 525), l'hindi (1 377) et l'allemand (1 258).

**Ce que ça implique pour la suite** : un morceau retiré ici n'est **pas dans le jeu commun**, c'est le premier filtre du script 2. C'est le filtre qui en retire le plus : 45 228 morceaux sur 81 186.

---

## Script 2, `common_dataset.py` : quels morceaux sont gardés ?

| Étape | Condition | Morceaux restants |
|---|---|---:|
| 0. Table nettoyée | point de départ | 81 186 |
| 1. Paroles | paroles anglaises trouvées, ou morceau instrumental | 35 958 |
| 2. Wikipédia | la page de l'artiste principal a été trouvée | 23 892 |
| 3. ListenBrainz | l'artiste principal a été identifié | **23 690** |

**« Présent partout » ne veut pas dire « aucune case vide ».** Un groupe n'a pas de genre (homme / femme), un chanteur n'a pas toujours d'instrument renseigné. Exiger zéro case vide retirerait presque tout le jeu. Ces cases restent vides (NaN), et XGBoost les accepte. Le détail par colonne est dans `columns_check.csv`.

**Les instrumentaux sont gardés** (2 958 morceaux) : leurs métriques de répétition et de sentiment sont vides, et `is_instrumental` vaut 1.

---

## Le découpage train / test

| | Morceaux | Artistes |
|---|---:|---:|
| Train | 18 952 (80 %) | 3 759 |
| Test | 4 738 (20 %) | 939, aucun en commun avec le train |

- **Groupé par artiste** (`main_artist`) : le modèle ne peut pas « reconnaître » un artiste du test.
- **Stratifié** sur 50 groupes de danceability : la moyenne est de 0,534 des deux côtés.
- **Fixe** : graine 42, enregistré dans la colonne `split`. Personne ne le recalcule.

---

## Les fonctions, une par une

**Dans `lyrics_clean.py`**

### `clean_text(text)`

**Rôle** : nettoyer le texte d'un morceau sans changer ce qui est chanté.

**Comment** :
1. Retire les balises entre crochets avec `re.sub(r"\[[^\]]*\]", "", text)`.
2. Remplace les apostrophes typographiques `’` et `‘` par `'`. Sinon, « you’re » et « you're » seraient deux mots différents.
3. Ramène les espaces multiples à un seul, ligne par ligne.
4. Remplace 3 sauts de ligne ou plus par une seule ligne vide, qui sépare les couplets.

### `clean_lyrics()`

**Rôle** : appliquer les filtres décrits plus haut et enregistrer les paroles nettoyées.

**Comment** :
- Elle lit le parquet LRCLIB et applique les filtres 1 à 5 avec `log_step`, la même fonction qu'en partie 2 (`p2_clean/clean.py`).
- Pour la langue, elle appelle `compute_language_confidence_in_parallel(textes, Language.ENGLISH)`, qui donne la confiance « anglais », et `detect_languages_in_parallel_of(textes)`, qui donne la langue la plus probable, gardée pour information.
- Elle écrit le journal, puis `lyrics_clean.parquet` avec les colonnes `track_id`, `duration_s`, `is_instrumental`, `has_synced`, `lyrics_clean`, `syncedLyrics`, `language` et `english_confidence`.

**Dans `common_dataset.py`**

| Fonction | Ce qu'elle fait |
|---|---|
| `load_sources()` | Lit chaque source et ne garde que les colonnes utiles, renommées avec leur origine (`wiki_…`, `lb_…`). S'arrête avec un message si un fichier manque |
| `keep_common_tracks(...)` | Applique les filtres 1 à 3, chacun noté dans le journal, puis joint les colonnes. `validate` provoque une erreur si une clé est en double, car la jointure ajouterait des lignes |
| `add_split(df)` | Ajoute la colonne `split` avec `StratifiedGroupKFold` : 5 parts d'artistes différents, la 1re devient le test |
| `source_of(column)` | Donne la source d'une colonne d'après son nom |
| `check_dataset(df)` | S'arrête si un morceau est en double, si la danceability sort de [0, 1] ou si un artiste est des deux côtés. Décrit ensuite chaque colonne |
| `build_common_dataset()` | Enchaîne le tout et enregistre les fichiers |

---

## Les colonnes de `common_dataset.csv`

| Source | Colonnes | Jointure |
|---|---|---|
| Spotify | `track_id`, `artists`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre`, `danceability`, `main_artist` | – |
| Paroles | `is_instrumental` | `track_id` |
| Wikipédia | `wiki_genres`, `wiki_origin`, `wiki_start_year`, `wiki_instruments`, `wiki_labels`, `wiki_occupations` | `main_artist` |
| ListenBrainz, artiste | `artist_mbid`, `lb_type`, `lb_gender`, `lb_area`, `lb_begin_year`, `lb_artist_listens`, `lb_artist_listeners` | `main_artist` |
| ListenBrainz, morceau | `lb_release_date` (45 % vide), `lb_track_listens` (36 % vide) : ListenBrainz n'a pas retrouvé tous les morceaux | `track_id` |
| Découpage | `split` (train / test) | – |

N'y sont pas, et se rejoignent si besoin :
- les métriques des paroles, calculées ensuite sur ces mêmes morceaux (`lyrics_features.csv`, par `track_id`) ;
- les textes longs : paroles (`lyrics_clean.parquet`, par `track_id`) et biographies (`artists_wikipedia.csv`, par `main_artist`).

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/4_common_dataset/lyrics_clean.parquet` | Paroles nettoyées : 35 958 morceaux (paroles anglaises et instrumentaux), avec `lyrics_clean`, `syncedLyrics`, `language`, `english_confidence`, `is_instrumental`, `has_synced` et `duration_s` |
| `data/4_common_dataset/common_dataset.csv` | **La table commune** : 23 690 morceaux, 26 colonnes, avec le découpage `split` |
| `lyrics_cleaning_log.csv` / `.png` | Le journal du script 1 : paroles retirées par chaque filtre |
| `common_log.csv` / `.png` | Le journal du script 2 : morceaux retirés par chaque source |
| `columns_check.csv` / `.png` | Chaque colonne : source, type, nombre de valeurs différentes, part de cases vides |

---

## Limites

- **Le jeu n'est plus représentatif de Spotify.** Il favorise les artistes connus (page Wikipédia) et anglophones (paroles). Le rock et la country y pèsent 2,8 fois plus que dans la table nettoyée ; forró et study disparaissent. Les résultats valent pour ce type de morceaux.
- **Artistes invités** : le découpage est groupé par artiste *principal*. 7,1 % des morceaux du test ont un artiste invité qui est artiste principal dans le train.
- **Paroles communes au train et au test** : 4 morceaux du test sont des reprises ou des remix dont le texte est aussi dans le train, par un autre artiste (par exemple *Can't Help Falling in Love*). Ils sont gardés : sur 4 738 morceaux, l'effet est négligeable.
- **Homonymes possibles** : 794 artistes sur 4 698 (1 636 morceaux) ont été identifiés dans ListenBrainz par leur nom seul, sans confirmation par un de leurs morceaux.
