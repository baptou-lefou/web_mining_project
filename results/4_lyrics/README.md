# Partie 4 : variables tirées des paroles (text mining)

> **En bref** : on part des paroles collectées sur LRCLIB pour les 81 186 morceaux de la table nettoyée. On ne garde que les **paroles en anglais** et les **instrumentaux**, soit 35 958 morceaux. On nettoie le texte, puis on calcule **12 métriques par morceau** : volume, répétition, style, sentiment, rythme et un indicateur. Chaque métrique est comparée à la danceability par une corrélation de Spearman. Tout est calculé morceau par morceau : **rien n'est appris sur l'ensemble des morceaux, donc aucune fuite vers le test**.

| | |
|---|---|
| **Script** | `src/p4_lyrics_features.py` |
| **Lancement** | `uv run python src/p4_lyrics_features.py` (environ 3 min : 1 min pour la langue, 1 min pour le sentiment) |
| **Besoins** | Les paroles LRCLIB `data/3_scraped_data/lrclib/lyrics_lrclib.parquet` (collectées par `src/scrapping/lrclib/lrclib_lyrics.py`, voir le README de `results/4_scrapping/`) et la table nettoyée `data/2_clean_data/clean_dataset_spotify.csv` (partie 2). Si les paroles manquent, le script s'arrête avec un message qui dit quoi lancer |
| **Sorties** | `data/4_features_data/lyrics_clean.parquet`, `data/4_features_data/lyrics_features.csv` et ce dossier `results/4_lyrics/` |
| **Bibliothèques ajoutées** | `lingua-language-detector` (détection de la langue), `vaderSentiment` (sentiment) |

Le parquet LRCLIB et la table nettoyée **ne sont jamais modifiés**. Les paroles et les métriques sont dans `data/`, partagé sur Git.

---

## Déroulement

```
__main__
 ├─ clean_lyrics()          étape 0 : filtres + nettoyage du texte -> lyrics_clean.parquet
 │   ├─ filtres 1 à 5, chacun noté dans le journal (log_step, repris de p2_clean.py)
 │   └─ journal : CSV, terminal, image
 ├─ extract_features()      les 12 métriques -> lyrics_features.csv
 ├─ check_feature(...)      pour chaque métrique : describe, NaN, Spearman, 3 exemples
 └─ summarize_features()    tableau récapitulatif + graphique
```

---

## Étape 0 : `clean_lyrics()`, quelles paroles garder

| Étape | Ce qui est fait | Lignes retirées | Lignes restantes |
|---|---|---:|---:|
| 0. Fichier LRCLIB | Point de départ : un morceau de la table nettoyée par ligne | 0 | 81 186 |
| 1. Morceau non trouvé | Aucun résultat LRCLIB, ni par `/get` ni par `/search` | 19 266 | 61 920 |
| 2. Trouvé, sans paroles | Ni paroles, ni marqué instrumental : rien à mesurer | 20 | 61 900 |
| 3. Nettoyage du texte | `clean_text()` sur chaque texte (aucune ligne retirée) | 0 | 61 900 |
| 4. Paroles vides après nettoyage | Le texte ne contenait que des balises | 2 | 61 898 |
| 5. Langue non anglaise | Confiance « anglais » < 0,5 (les instrumentaux sont gardés) | 25 940 | **35 958** |

Les 35 958 morceaux gardés se répartissent en **30 105 morceaux chantés en anglais** et **5 853 instrumentaux**.

**Les choix faits à cette étape**
- **Balises entre crochets retirées** : `[Chorus]`, `[Verse 1]`, `[offset:0]`… Elles ne sont pas chantées, et seuls 264 morceaux en contenaient.
- **Lignes entre parenthèses gardées** : ce sont les chœurs, « (ooh) », qui sont bien chantés.
- **Instrumental** = marqué instrumental par LRCLIB **et** sans paroles. Pour les 5 morceaux marqués instrumentaux mais avec des paroles, les paroles l'emportent.
- **Pas de longueur minimum** : un morceau très court reste. Ses métriques sont simplement moins stables.
- **Langue** : le détecteur `lingua` est construit sur **toutes les langues**, pour ne pas forcer un choix entre quelques-unes. Il donne la confiance, entre 0 et 1, que le texte est en anglais. Le seuil de 0,5 change peu de chose :

| Seuil | 0,3 | **0,5** | 0,7 | 0,9 |
|---|---:|---:|---:|---:|
| Morceaux chantés gardés | 30 176 | **30 105** | 30 039 | 29 944 |

Les langues retirées sont surtout le portugais (6 443), l'espagnol (6 429), le japonais (1 857), le chinois (1 525), l'hindi (1 377) et l'allemand (1 258).

**Ce que ça implique pour la suite** : un morceau retiré ici **reste dans le dataset**. À la jointure avec la table nettoyée, ses métriques seront vides (NaN). Cela concerne 45 228 morceaux sur 81 186.

---

## Les métriques gardées

| Catégorie | Métrique | Définition | Instrumental | Spearman avec la danceability |
|---|---|---|---|---:|
| Volume | `words_per_minute` | `n_words / (durée Spotify / 60)` | 0 | **+0,349** |
| Volume | `n_words` | Nombre de mots | 0 | +0,287 |
| Style | `share_vocables` | Part des mots qui sont des vocalises (liste `VOCABLES`) | 0 | +0,257 |
| Rythme | `intro_s` | Horodatage de la 1re ligne chantée, en secondes | NaN | **−0,223** |
| Rythme | `vocal_coverage` | (dernière ligne chantée − première) / durée Spotify | NaN | +0,201 |
| Répétition | `repeated_line_ratio` | 1 − lignes différentes / lignes | NaN | +0,181 |
| Répétition | `lexical_diversity` | Diversité lexicale MATTR, fenêtre de 50 mots | NaN | −0,164 |
| Sentiment | `sentiment_neg` | Part négative VADER, moyenne des lignes | NaN | −0,153 |
| Indicateur | `is_instrumental` | 1 si instrumental | 1 | −0,125 |
| Sentiment | `sentiment_compound` | Bilan VADER de −1 à +1, moyenne des lignes | NaN | +0,124 |
| Répétition | `top_line_share` | Part de la ligne la plus répétée (0 si aucune ligne n'est répétée) | NaN | +0,073 |
| Sentiment | `sentiment_pos` | Part positive VADER, moyenne des lignes | NaN | +0,049 |

La corrélation est calculée sur les morceaux qui ont une valeur. Le même tableau est dans `lyrics_correlations.csv` et en image dans `lyrics_correlations.png`.

**Les règles communes**
- **Morceau par morceau** : chaque valeur ne dépend que des paroles du morceau lui-même. Il n'y a ni TF-IDF, ni normalisation sur l'ensemble des morceaux, donc aucune fuite vers le test.
- **Instrumentaux** : le volume et le style valent 0, puisqu'il n'y a pas de mots. La répétition, le sentiment et le rythme valent NaN, puisqu'ils ne sont pas calculables.
- **Rythme** : NaN aussi pour les 3 627 morceaux chantés **sans paroles synchronisées** (12 % des morceaux chantés).
- **Pas de valeur inventée** : NaN dès qu'une métrique n'est pas calculable.

**Ce qu'il faut retenir**
- Les signaux les plus forts viennent du **débit** et des **vocalises** : les morceaux dansants ont plus de mots par minute et plus de « oh, yeah, baby ».
- Viennent ensuite la **structure dans le temps** (une intro courte, du chant presque tout le long) et la **répétition** (des lignes reprises, un vocabulaire moins varié).
- Le **sentiment** joue surtout par le négatif : les paroles sombres vont avec moins de danceability, mais être « plus positif » ne change presque rien.

**Les liens entre métriques à connaître**
- `n_words` et `words_per_minute` : 0,81.
- `lexical_diversity` et `repeated_line_ratio` : −0,61.
- `intro_s` et `vocal_coverage` : −0,66.
- `sentiment_compound` avec `sentiment_pos` (0,75) et avec `sentiment_neg` (−0,67).

---

## Les métriques étudiées puis écartées

Chaque métrique a été présentée (définition, hypothèse, cas particuliers, limites) puis pré-mesurée avant d'être codée. Celles-ci n'ont pas été gardées.

| Métrique | Pourquoi elle a été écartée |
|---|---|
| `n_lines`, `mean_words_per_line` | Non retenues. Le nombre de lignes est calculé dans le script, mais il ne devient pas une colonne |
| `share_you` (you, your, you're…) | Signal faible (+0,04) ; le mot ne dit rien du ton |
| `share_exclam` (part de lignes avec « ! ») | Aucun signal (+0,001) ; 87 % des morceaux n'ont aucun « ! ». La valeur reflète la façon de transcrire, pas la musique |
| `lines_per_minute` | Fait doublon avec `words_per_minute` (0,80 à 0,88) |
| `mean_gap_s` | C'est exactement l'inverse de `lines_per_minute` (−0,999) |
| `std_gap_s`, et la variante `gap_cv` | Non retenues ; `std_gap_s` mélange régularité et débit |
| `has_synced` | Presque aucun signal parmi les morceaux chantés (+0,02) ; son information est déjà portée par `is_instrumental` et les NaN du rythme |
| `mean_word_length`, `share_i`, `title_share` | Métriques proposées en plus ; non retenues |

---

## Les fonctions, une par une

### `clean_text(text)`

**Rôle** : nettoyer le texte d'un morceau sans changer ce qui est chanté.

**Comment** :
1. Retire les balises entre crochets avec `re.sub(r"\[[^\]]*\]", "", text)`.
2. Remplace les apostrophes typographiques `’` et `‘` par `'`. Sinon, « you’re » et « you're » seraient deux mots différents.
3. Ramène les espaces multiples à un seul, ligne par ligne.
4. Remplace 3 sauts de ligne ou plus par une seule ligne vide, qui sépare les couplets.

### `clean_lyrics()`

**Rôle** : l'étape 0 décrite plus haut.

**Comment** :
- Elle lit le parquet LRCLIB et applique les filtres 1 à 5 avec `log_step`, la même fonction qu'en partie 2.
- Pour la langue, elle appelle `compute_language_confidence_in_parallel(textes, Language.ENGLISH)`, qui donne la confiance « anglais », et `detect_languages_in_parallel_of(textes)`, qui donne la langue la plus probable, gardée pour information.
- Elle écrit le journal, puis `lyrics_clean.parquet` avec les colonnes `track_id`, `duration_s`, `is_instrumental`, `has_synced`, `lyrics_clean`, `syncedLyrics`, `language` et `english_confidence`.

### `words(text)`

**Rôle** : découper un texte en mots, en minuscules.

**Comment** : l'expression `WORD_PATTERN = \w+(?:'\w+)*` prend les lettres et les chiffres, avec d'éventuelles apostrophes internes : « don't » et « rock'n'roll » comptent pour un seul mot. Les formes avec tiret sont coupées : « oh-oh » donne deux mots.

### `mattr(word_list, window=50)`, utilisée par `lexical_diversity`

**Rôle** : mesurer la diversité lexicale sans qu'elle dépende de la longueur du texte.

**Pourquoi pas le simple ratio mots différents / mots ?** Plus un texte est long, plus ses mots se répètent, donc plus ce ratio baisse. Il était corrélé à −0,43 avec `n_words`. Le MATTR ne l'est qu'à −0,02.

**Comment** :
- On fait glisser une fenêtre de 50 mots sur le texte (mots 1 à 50, puis 2 à 51, et ainsi de suite).
- Pour chaque fenêtre, on calcule la part de mots différents, puis on fait la moyenne.
- Un texte de 50 mots ou moins donne le ratio simple. Aucun mot donne NaN.

### `lines(text)`, utilisée par la répétition

**Rôle** : la liste des lignes du morceau, chacune ramenée à ses mots en minuscules.

**Comment** : « Oh, baby! » et « oh baby » deviennent la même ligne, `"oh baby"`. Les lignes sans aucun mot sont ignorées.

### `repeated_line_ratio(line_list)` et `top_line_share(line_list)`

**Rôle** : mesurer la répétition à l'échelle des lignes.

**Comment** :
- `repeated_line_ratio` = `1 − len(set(lignes)) / len(lignes)`. Par exemple, 40 lignes dont 25 différentes donnent 0,375.
- `top_line_share` = les apparitions de la ligne la plus fréquente, comptées avec `Counter(...).most_common(1)`, divisées par le nombre de lignes.
- Si aucune ligne n'est répétée, `top_line_share` vaut **0**. Sinon, la valeur ne dépendrait que de la longueur : 1/17 pour 17 lignes toutes différentes.
- Aucune ligne donne NaN.

### `share_of_words(word_list, word_set)`, utilisée par `share_vocables`

**Rôle** : la part des mots du morceau qui sont dans une liste.

**Comment** : on compte les mots de la liste, puis on divise par le nombre de mots. Aucun mot (instrumental) donne 0, comme toutes les métriques de style.

**La liste `VOCABLES` (29 mots)** : `oh, ohh, ooh, oooh, oo, ah, ahh, aah, yeah, yea, la, na, da, doo, ba, hey, uh, whoa, woah, woo, eh, ay, ayy, aye, ha, mm, mmm, hmm, baby`.
- Ce sont les formes les plus fréquentes du corpus, plus « baby », mot de remplissage typique de la pop. Sans « baby », la corrélation serait de +0,227 au lieu de +0,257.
- Mots écartés, car ambigus : `o` (« O holy night »), `yo` (parfois « your »), `nah` (« no ») et `huh`.

### `line_sentiment(text)`, utilisée par le sentiment

**Rôle** : le sentiment moyen des lignes du morceau.

**Ce que fait VADER** :
- VADER est un dictionnaire fixe d'environ 7 500 mots anglais, notés de −4 à +4 (« love » ≈ +3,2, « hate » ≈ −2,7).
- Des règles corrigent ces notes : la négation (« not good »), les intensifieurs (« very »), les MAJUSCULES, les « ! » et « but ».
- Pour une ligne, il renvoie `compound`, la somme des notes ramenée entre −1 et +1 par `somme / √(somme² + 15)`. Par exemple, « I love you » donne +0,64.
- Il renvoie aussi `pos` et `neg`, les parts positive et négative.

**Pourquoi ligne par ligne, puis la moyenne (et pas le texte entier d'un coup) ?** Les deux versions ont été mesurées.
- Sur une chanson entière, la somme des notes devient très grande et `compound` colle à ±1 : **59 % des morceaux dépassaient ±0,95**. Le score ne distinguait plus « un peu » de « très » positif.
- VADER est conçu pour des phrases courtes. Ligne par ligne, aucun morceau ne sature.
- Les deux versions classent les morceaux presque pareil (0,94), et la version ligne par ligne est 3 fois plus rapide.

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
- Si la dernière ligne tombe **après la fin du morceau Spotify** (145 morceaux), les paroles ont été synchronisées sur une autre version (live, version longue…), et la valeur dépasserait parfois 1. Elle vaut donc **NaN**.
- On ne connaît que le *début* de la dernière ligne : la valeur est un peu sous-estimée.

### `extract_features()`

**Rôle** : calculer les 12 métriques et écrire `lyrics_features.csv`.

**Comment** :
- Elle lit `lyrics_clean.parquet`.
- Elle découpe une seule fois les mots (`words`), les lignes (`lines`) et les horodatages (`sung_times`) de chaque morceau, puis toutes les métriques réutilisent ces découpages.
- Elle prend environ 80 s, dont 1 min pour VADER.

### `check_feature(features, name)`

**Rôle** : la vérification de chaque métrique, affichée dans le terminal.

**Comment** :
- Elle fait la jointure avec la table nettoyée sur `track_id`.
- Elle affiche `describe()`, le nombre de NaN, la corrélation de Spearman avec la danceability (tous les morceaux, puis les morceaux chantés seulement) et 3 exemples parmi les morceaux chantés. Les exemples sont pris à 10 %, 50 % et 90 % des valeurs triées.

**Pourquoi Spearman ?** Il compare les **rangs** des valeurs. Il mesure donc une relation qui monte ou qui descend, même si elle n'est pas en ligne droite, et il est peu sensible aux valeurs extrêmes.

### `summarize_features(features)`

**Rôle** : le récapitulatif final.

**Comment** :
- Pour chaque métrique, elle calcule le nombre de valeurs, le nombre de NaN et la corrélation de Spearman avec la danceability.
- Elle trie les métriques par force de la relation, en valeur absolue.
- Elle affiche le tableau, puis l'enregistre en CSV et en graphique : les barres bleues sont les corrélations positives, les rouges les négatives.

---

## Limites connues

- **Une partie des métriques manque pour plus de la moitié des morceaux.** Seuls 35 958 morceaux sur 81 186 ont des métriques. Les autres n'ont pas été trouvés sur LRCLIB ou ne sont pas en anglais. Leur danceability moyenne est de 0,571, contre 0,545 pour les morceaux présents. Un indicateur « paroles disponibles » (1 si le morceau est dans `lyrics_features.csv`, 0 sinon) pourra être créé **à la jointure**, dans l'expérience de la partie 3.
- **Des paroles LRCLIB sont parfois fausses.** 8 morceaux dépassent 400 mots par minute, ce qui est impossible à chanter. Par exemple, *Dutty Wine* compte 677 mots pour 52 s. Ils sont gardés tels quels.
- **Pour les 145 morceaux à synchronisation incohérente**, `vocal_coverage` vaut NaN, mais `intro_s` est gardée.
- **VADER ne comprend ni l'ironie, ni l'argot, ni le contexte musical.** *Mad World* a des paroles tristes, mais une danceability de 0,63.
- **Les transcriptions varient selon la personne qui les a faites** : refrains abrégés « (x2) », vocalises notées ou pas, découpage des lignes, synchronisation à la main.

---

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/4_features_data/lyrics_clean.parquet` | Paroles nettoyées : 35 958 morceaux (paroles anglaises et instrumentaux), avec `lyrics_clean`, `syncedLyrics`, `language`, `english_confidence`, `is_instrumental`, `has_synced` et `duration_s` |
| `data/4_features_data/lyrics_features.csv` | **La table des métriques** : `track_id` et les 12 métriques, une ligne par morceau. C'est elle qu'on joindra à la table nettoyée dans une expérience |
| `results/4_lyrics/lyrics_cleaning_log.csv` / `.png` | Le journal de l'étape 0, en CSV et en image |
| `results/4_lyrics/lyrics_correlations.csv` / `.png` | Le récapitulatif : corrélation de Spearman de chaque métrique avec la danceability |

---

## Outils communs utilisés (`src/outils/`)

Décrits en détail dans le README de la partie 1.

| Module | Ce qui sert ici |
|---|---|
| `config.py` | `LRCLIB_LYRICS_PATH`, `CLEAN_PATH`, `FEATURES_DIR`, `LYRICS_CLEAN_PATH`, `LYRICS_FEATURES_PATH`, `LYRICS_DIR`, `TARGET`, `ROOT` |
| `display.py` | `print_part`, `print_section`, `print_table` |
| `viz.py` | `render_table` (journal en image) et `plot_lyrics_correlations` (graphique du récapitulatif) |
| `p2_clean.py` | `log_step` (une étape du journal de nettoyage) |
