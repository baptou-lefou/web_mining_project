# Partie 4 : jeu de données commun et découpage train / test

> **En bref** : on ne garde que les morceaux présents dans **toutes** les sources (Spotify, paroles, ListenBrainz, Wikipédia), on joint leurs colonnes dans une seule table, et on fait **une fois pour toutes** le découpage train / test. Les métriques des paroles, le text mining et toutes les expériences lisent cette table.

| | |
|---|---|
| **Script** | `src/p4_common_dataset/common_dataset.py` |
| **Lancement** | `uv run python src/p4_common_dataset/common_dataset.py` (quelques secondes) |
| **Besoins** | La table nettoyée (partie 2), la liste des chansons aux paroles utilisables et les collectes ListenBrainz et Wikipédia (partie 3) |
| **Sorties** | `data/4_common_dataset/common_dataset.csv` et ce dossier |

---

## Pourquoi un jeu commun ?

Pour mesurer ce qu'apporte une source, il faut que **seules les variables changent** d'une expérience à l'autre. Si la baseline était mesurée sur 81 186 morceaux et le modèle avec paroles sur 35 958, on ne saurait pas si l'écart vient des paroles ou des morceaux.

## Quels morceaux sont gardés ?

| Étape | Condition | Morceaux retirés | Morceaux restants |
|---|---|---:|---:|
| 0. Table nettoyée | point de départ | – | 81 186 |
| 1. Paroles | paroles en anglais, ou morceau instrumental (`lyrics_filter.py`, partie 3) | 45 228 | 35 958 |
| 2. ListenBrainz | l'artiste principal a été identifié | 4 314 | 31 644 |
| 3. Wikipédia | cet artiste a une page en anglais, avec une biographie | 5 325 | **26 319** |

**« Présent partout » ne veut pas dire « aucune case vide ».** Un groupe n'a pas de genre (homme / femme), un chanteur n'a pas toujours d'instrument renseigné. Exiger zéro case vide retirerait presque tout le jeu. Ces cases restent vides (NaN), et XGBoost les accepte. Le détail par colonne est dans `columns_check.csv`.

**Les instrumentaux sont gardés** (2 892 morceaux) : leurs métriques de répétition et de sentiment sont vides, et `is_instrumental` vaut 1.

**Deux artistes du même nom ne sont pas mélangés.** Les noms sont repris de ListenBrainz, qui ajoute « (2) » au moins fréquent : « Luciano » et « Luciano (2) » ont chacun leur fiche et leur biographie.

---

## Le découpage train / test

| | Morceaux | Artistes |
|---|---:|---:|
| Train | 21 055 (80 %) | 3 885 |
| Test | 5 264 (20 %) | 970, aucun en commun avec le train |

- **Groupé par artiste** (`main_artist`) : le modèle ne peut pas « reconnaître » un artiste du test.
- **Stratifié** sur 50 groupes de danceability : la moyenne est de 0,533 des deux côtés.
- **Fixe** : graine 42, enregistré dans la colonne `split`. Personne ne le recalcule.

---

## Les fonctions, une par une

| Fonction | Ce qu'elle fait |
|---|---|
| `load_sources()` | Lit chaque source et ne garde que les colonnes utiles, renommées avec leur origine (`wiki_…`, `lb_…`). Reprend les noms d'artistes de ListenBrainz. S'arrête avec un message si un fichier manque |
| `keep_common_tracks(...)` | Applique les filtres 1 à 3, chacun noté dans le journal, puis joint les colonnes. `validate` provoque une erreur si une clé est en double, car la jointure ajouterait des lignes |
| `add_split(df)` | Ajoute la colonne `split` avec `StratifiedGroupKFold` : 5 parts d'artistes différents, la 1re devient le test |
| `describe_split(df)` | Compte les morceaux et les artistes du train et du test, puis les morceaux dont un artiste crédité est aussi dans le train |
| `source_of(column)` | Donne la source d'une colonne d'après son nom |
| `check_dataset(df)` | S'arrête si un morceau est en double, si la danceability sort de [0, 1] ou si un artiste est des deux côtés. Décrit ensuite chaque colonne |
| `build_common_dataset()` | Enchaîne le tout et enregistre les fichiers |

---

## Les colonnes de `common_dataset.csv`

| Source | Colonnes | Jointure |
|---|---|---|
| Spotify | `track_id`, `artists`, `track_name`, `album_name`, `duration_ms`, `explicit`, `track_genre`, `danceability`, `main_artist` | – |
| Paroles | `is_instrumental` | `track_id` |
| Wikipédia | `wiki_genres`, `wiki_origin`, `wiki_start_year`, `wiki_instruments`, `wiki_labels`, `wiki_occupations`, `wiki_categories`, `wiki_languages` (nombre d'autres langues de la page) | `main_artist` |
| ListenBrainz, artiste | `artist_mbid`, `lb_type`, `lb_gender`, `lb_area`, `lb_begin_year`, `lb_tags`, `lb_artist_listens`, `lb_artist_listeners` | `main_artist` |
| ListenBrainz, morceau | `lb_release_year`, `lb_track_listens` (21 % vides chacune) : ListenBrainz n'a pas retrouvé tous les morceaux | `track_id` |
| Découpage | `split` (train / test) | – |

N'y sont pas, et se rejoignent si besoin :
- les métriques des paroles, calculées ensuite sur ces mêmes morceaux (`lyrics_features.csv`, par `track_id`) ;
- les textes longs : paroles (`data/5_features/lyrics_clean.parquet`, par `track_id`) et biographies (`artists_wikipedia.csv`, par `main_artist`).

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/4_common_dataset/common_dataset.csv` | **La table commune** : 26 319 morceaux, 29 colonnes, avec le découpage `split` |
| `common_log.csv` / `.png` | Le journal : morceaux retirés par chaque source, et danceability moyenne de ceux qui restent |
| `split_summary.csv` / `.png` | Le train et le test : morceaux, artistes, danceability moyenne, artistes crédités en commun |
| `columns_check.csv` / `.png` | Chaque colonne : source, type, nombre de valeurs différentes, part de cases vides |

---

## Limites

- **Le jeu n'est plus représentatif de Spotify.** Il favorise les artistes connus (page Wikipédia) et anglophones (paroles). Les résultats valent pour ce type de morceaux.
- **Artistes invités** : le découpage est groupé par artiste *principal*. Un même artiste peut donc être crédité des deux côtés, par exemple comme invité sur un morceau du test. C'est le cas de **1 547 morceaux du test sur 5 264** (`split_summary`).
- **Paroles communes au train et au test** : 5 textes sont présents des deux côtés, chantés par des artistes différents (`corpus_summary`, partie 6). Ces morceaux sont gardés : ils sont trop peu nombreux pour fausser la mesure.
