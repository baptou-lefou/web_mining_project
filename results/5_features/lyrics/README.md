# Partie 5 : variables tirées des paroles

> **En bref** : on nettoie les paroles des **26 319 morceaux du jeu commun** (23 427 chantés en anglais et 2 892 instrumentaux), puis on calcule **10 métriques par morceau** : volume, répétition, sentiment, rythme et un indicateur. Chaque métrique est comparée à la danceability par une corrélation de Spearman. Tout est calculé morceau par morceau : **rien n'est appris sur l'ensemble des morceaux, donc aucune fuite vers le test**.

| | |
|---|---|
| **Script** | `src/p5_features/lyrics_features.py` |
| **Lancement** | `uv run python src/p5_features/lyrics_features.py` (environ 1 min, surtout pour le sentiment) |
| **Besoins** | Les paroles `data/3_scraped/lrclib/lyrics_lrclib.parquet` (partie 3) et le jeu commun `data/4_common_dataset/common_dataset.csv` (partie 4). S'ils manquent, le script s'arrête avec un message qui dit quoi lancer |
| **Sorties** | `data/5_features/lyrics_clean.parquet`, `data/5_features/lyrics_features.csv` et ce dossier `results/5_features/lyrics/` |
| **Bibliothèque ajoutée** | `vaderSentiment` (sentiment) |

Le choix des chansons (langue, instrumentaux) est décrit dans le [README de la partie 3](../../3_scraping/README.md). Le text mining (partie 6, `src/p6_text_mining/`) part des mêmes paroles nettoyées et range ses résultats dans `results/6_text_mining/lyrics/`.

---

## Déroulement

```
__main__
 ├─ clean_lyrics()          le texte nettoyé -> lyrics_clean.parquet
 ├─ extract_features()      les 10 métriques -> lyrics_features.csv
 └─ summarize_features()    tableau récapitulatif + graphique
```

---

## Les métriques gardées

| Catégorie | Métrique | Définition | Instrumental | Spearman avec la danceability |
|---|---|---|---|---:|
| Volume | `words_per_minute` | `n_words / (durée Spotify / 60)` | 0 | **+0,359** |
| Volume | `n_words` | Nombre de mots | 0 | +0,303 |
| Rythme | `vocal_coverage` | (dernière ligne chantée − première) / durée Spotify | NaN | +0,224 |
| Rythme | `intro_s` | Horodatage de la 1re ligne chantée, en secondes | NaN | **−0,222** |
| Répétition | `repeated_line_ratio` | 1 − lignes différentes / lignes | NaN | +0,179 |
| Répétition | `lexical_diversity` | Diversité lexicale MATTR, fenêtre de 50 mots | NaN | −0,172 |
| Sentiment | `sentiment_neg` | Part négative VADER, moyenne des lignes | NaN | −0,162 |
| Sentiment | `sentiment_compound` | Bilan VADER de −1 à +1, moyenne des lignes | NaN | +0,135 |
| Indicateur | `is_instrumental` | 1 si instrumental | 1 | −0,097 |
| Sentiment | `sentiment_pos` | Part positive VADER, moyenne des lignes | NaN | +0,056 |

La corrélation est calculée sur les morceaux qui ont une valeur. Le même tableau est dans `lyrics_correlations.csv` et en image dans `lyrics_correlations.png`.

**Les règles communes**
- **Morceau par morceau** : chaque valeur ne dépend que des paroles du morceau lui-même. Il n'y a ni TF-IDF, ni normalisation sur l'ensemble des morceaux, donc aucune fuite vers le test.
- **Instrumentaux** : le volume vaut 0, puisqu'il n'y a pas de mots. La répétition, le sentiment et le rythme valent NaN, puisqu'ils ne sont pas calculables.
- **Rythme** : NaN aussi pour 2 730 morceaux chantés (12 %), faute de **paroles synchronisées** utilisables.
- **Pas de valeur inventée** : NaN dès qu'une métrique n'est pas calculable.

**Ce qu'il faut retenir**
- Les signaux les plus forts viennent du **débit** et du **nombre de mots** : les morceaux dansants ont plus de mots, et plus de mots par minute.
- Viennent ensuite la **structure dans le temps** (une intro courte, du chant presque tout le long) et la **répétition** (des lignes reprises, un vocabulaire moins varié).
- Le **sentiment** joue surtout par le négatif : les paroles sombres vont avec moins de danceability, mais être « plus positif » ne change presque rien.

---

## Les fonctions, une par une

### `clean_text(text)`

**Rôle** : nettoyer le texte d'un morceau sans changer ce qui est chanté.

**Comment** :
1. Retire les balises entre crochets, comme `[Chorus]` ou `[Verse 1]`, avec `re.sub(r"\[[^\]]*\]", "", text)` : elles ne sont pas chantées. Les lignes entre parenthèses, comme « (ooh) », sont gardées : ce sont les chœurs.
2. Remplace les apostrophes typographiques `’` et `‘` par `'`. Sinon, « you’re » et « you're » seraient deux mots différents.
3. Ramène les espaces multiples à un seul, ligne par ligne.
4. Remplace 3 sauts de ligne ou plus par une seule ligne vide, qui sépare les couplets.

### `clean_lyrics()`

**Rôle** : nettoyer les paroles des morceaux communs, une seule fois pour tout le projet.

**Comment** : elle joint les paroles de LRCLIB au jeu commun, applique `clean_text()` et enregistre `lyrics_clean.parquet`. Les métriques, le TF-IDF, Doc2Vec et BERT partent ainsi du même texte. Un instrumental a un texte vide.

### `words(text)`

**Rôle** : découper un texte en mots, en minuscules.

**Comment** : l'expression `WORD_PATTERN = \w+(?:'\w+)*` prend les lettres et les chiffres, avec d'éventuelles apostrophes internes : « don't » et « rock'n'roll » comptent pour un seul mot. Les formes avec tiret sont coupées : « oh-oh » donne deux mots.

### `mattr(word_list, window=50)`, utilisée par `lexical_diversity`

**Rôle** : mesurer la diversité lexicale sans qu'elle dépende de la longueur du texte.

**Pourquoi pas le simple ratio mots différents / mots ?** Plus un texte est long, plus ses mots se répètent, donc plus ce ratio baisse. Il mesurerait surtout la longueur du texte.

**Comment** :
- On fait glisser une fenêtre de 50 mots sur le texte (mots 1 à 50, puis 2 à 51, et ainsi de suite).
- Pour chaque fenêtre, on calcule la part de mots différents, puis on fait la moyenne.
- Un texte de 50 mots ou moins donne le ratio simple. Aucun mot donne NaN.

### `lines(text)`, utilisée par la répétition

**Rôle** : la liste des lignes du morceau, chacune ramenée à ses mots en minuscules.

**Comment** : « Oh, baby! » et « oh baby » deviennent la même ligne, `"oh baby"`. Les lignes sans aucun mot sont ignorées.

### `repeated_line_ratio(line_list)`

**Rôle** : mesurer la répétition à l'échelle des lignes.

**Comment** :
- `repeated_line_ratio` = `1 − len(set(lignes)) / len(lignes)`. Par exemple, 40 lignes dont 25 différentes donnent 0,375.
- Aucune ligne donne NaN.

### `line_sentiment(text)`, utilisée par le sentiment

**Rôle** : le sentiment moyen des lignes du morceau.

**Ce que fait VADER** :
- VADER est un dictionnaire fixe d'environ 7 500 mots anglais, notés de −4 à +4 (« love » ≈ +3,2, « hate » ≈ −2,7).
- Des règles corrigent ces notes : la négation (« not good »), les intensifieurs (« very »), les MAJUSCULES, les « ! » et « but ».
- Pour une ligne, il renvoie `compound`, la somme des notes ramenée entre −1 et +1 par `somme / √(somme² + 15)`. Par exemple, « I love you » donne +0,64.
- Il renvoie aussi `pos` et `neg`, les parts positive et négative.

**Pourquoi ligne par ligne, puis la moyenne (et pas le texte entier d'un coup) ?**
- Sur une chanson entière, la somme des notes devient très grande et `compound` colle à ±1 : le score ne distingue plus « un peu » de « très » positif.
- VADER est conçu pour des phrases courtes. Sur une ligne, la somme reste petite et le score garde ses nuances.

**Comment** :
- Les lignes sont gardées telles quelles, et non passées par `lines()`, car VADER se sert des majuscules et de la ponctuation.
- Une ligne neutre compte pour 0 dans la moyenne.
- Aucune ligne (instrumental) donne NaN.

### `sung_times(synced)`, utilisée par le rythme

**Rôle** : les horodatages, en secondes et triés, des lignes synchronisées qui contiennent au moins un mot.

**Comment** :
- Chaque ligne `[mm:ss.xx] texte` est lue avec `TIMESTAMP_PATTERN`.
- Le texte de la ligne passe par `clean_text()`. Une ligne `[Chorus]` ou « [Originally by Wham!] » devient donc vide et est ignorée, comme les lignes vides horodatées, qui marquent les pauses et les solos.
- Les horodatages sont triés, car quelques morceaux les ont dans le désordre.
- Pas de paroles synchronisées donne une liste vide.

### `vocal_coverage(times, duration_s)`

**Rôle** : la part du morceau où l'on chante.

**Comment** :
- La formule est `(dernière ligne − première) / durée`.
- Si la dernière ligne tombe **après la fin du morceau Spotify** (117 morceaux), les paroles ont été synchronisées sur une autre version (live, version longue…), et la valeur dépasserait parfois 1. Elle vaut donc **NaN**.
- On ne connaît que le *début* de la dernière ligne : la valeur est un peu sous-estimée.

### `extract_features(df)`

**Rôle** : calculer les 10 métriques et écrire `lyrics_features.csv`.

**Comment** :
- Elle reçoit la table de `clean_lyrics()` : seuls les morceaux communs reçoivent des métriques.
- Elle découpe une seule fois les mots (`words`), les lignes (`lines`) et les horodatages (`sung_times`) de chaque morceau, puis toutes les métriques réutilisent ces découpages.
- Elle prend environ 1 min, surtout pour VADER.

### `summarize_features(features)`

**Rôle** : le récapitulatif final.

**Comment** :
- Elle fait la jointure avec le jeu commun sur `track_id`, pour lire la danceability.
- Pour chaque métrique, elle calcule le nombre de valeurs, le nombre de NaN et la corrélation de Spearman avec la danceability.
- Elle trie les métriques par force de la relation, en valeur absolue.
- Elle affiche le tableau, puis l'enregistre en CSV et en graphique : les barres bleues sont les corrélations positives, les rouges les négatives.

**Pourquoi Spearman ?** Il compare les **rangs** des valeurs. Il mesure donc une relation qui monte ou qui descend, même si elle n'est pas en ligne droite, et il est peu sensible aux valeurs extrêmes.

---

## Limites connues

- **Les métriques ne portent que sur les 26 319 morceaux communs.** Ces morceaux sont plus anglophones et plus connus que l'ensemble de Spotify (voir les limites de la partie 4).
- **Des paroles LRCLIB sont parfois fausses** (texte d'une autre chanson ou d'une autre version). Elles sont gardées telles quelles.
- **Pour les 117 morceaux à synchronisation incohérente**, `vocal_coverage` vaut NaN, mais `intro_s` est gardée.
- **VADER ne comprend ni l'ironie, ni l'argot, ni le contexte musical.**
- **Les transcriptions varient selon la personne qui les a faites** : refrains abrégés « (x2) », découpage des lignes, synchronisation à la main.

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/5_features/lyrics_clean.parquet` | **Les paroles nettoyées** : `track_id`, `is_instrumental` et `lyrics_clean`, une ligne par morceau du jeu commun. Lues par la partie 6 |
| `data/5_features/lyrics_features.csv` | **La table des métriques** : `track_id` et les 10 métriques, une ligne par morceau du jeu commun. C'est elle qu'on joindra au jeu commun dans une expérience |
| `results/5_features/lyrics/lyrics_correlations.csv` / `.png` | Le récapitulatif : corrélation de Spearman de chaque métrique avec la danceability |

---

## Outils communs utilisés (`src/outils/`)

Décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `COMMON_PATH`, `LRCLIB_LYRICS_PATH`, `LYRICS_CLEAN_PATH`, `LYRICS_FEATURES_PATH`, `LYRICS_DIR`, `TARGET`, `ROOT` |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `files.py` | `check_file` (le jeu commun et les paroles existent-ils ?) |
| `viz.py` | `plot_lyrics_correlations` (graphique du récapitulatif) |
