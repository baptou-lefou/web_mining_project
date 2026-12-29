# Partie 3 : collectes sur le web (scraping)

> **En bref** : on enrichit les morceaux de la table nettoyée avec trois sites. **LRCLIB** donne les paroles. **ListenBrainz** retrouve l'artiste avec certitude, et donne sa fiche, ses écoutes et les artistes similaires. **Wikipédia** donne sa biographie, ses genres et ses catégories. Ces données servent au jeu commun (partie 4), au text mining (partie 6), à l'analyse de liens (partie 7) et aux expériences (partie 8).

Pour chaque collecte, ce fichier décrit les étapes dans l'ordre, les fichiers produits, puis les fonctions du script, une par une.

## Vue d'ensemble

Besoins :
- la table nettoyée `data/2_clean/clean_dataset_spotify.csv` (81 186 morceaux), produite par la partie 2 ;
- le fichier `api_keys.txt` à la racine du projet, **jamais commité** (il est dans `.gitignore`). Son modèle sans valeurs est `api_keys.example.txt`. Il contient :
  - `LRCLIB_APP_ID` et `LRCLIB_CONTACT` : l'identifiant et l'adresse de contact envoyés à LRCLIB ;
  - `LISTENBRAINZ_TOKEN` : jeton gratuit, à créer sur https://listenbrainz.org/settings/.

| Ordre | Commande | Ce qu'elle collecte | Sorties | Durée |
|---|---|---|---|---|
| 1 | `uv run python src/p3_scraping/lrclib.py` | Les paroles | `data/3_scraped/lrclib/` | 13 à 14 h |
| 2 | `uv run python src/p3_scraping/lyrics_filter.py` | Rien : choisit les chansons en anglais ou instrumentales | `data/3_scraped/lrclib/lyrics_selection.csv` | 1 à 2 min |
| 3 | `uv run python src/p3_scraping/listenbrainz.py` | L'identité des artistes, leurs fiches, leurs écoutes, les artistes similaires | `data/3_scraped/listenbrainz/` | environ 4 h |
| 4 | `uv run python src/p3_scraping/wikipedia.py` | Les pages Wikipédia des artistes | `data/3_scraped/wikipedia/` | environ 4 h |

L'ordre compte : ListenBrainz ne demande que les chansons choisies par `lyrics_filter.py`, et Wikipédia a besoin des identifiants d'artistes trouvés par ListenBrainz. Wikipédia peut démarrer dès que `artists.csv` est complet, pendant que ListenBrainz cherche encore les artistes similaires.

---

## 1. LRCLIB : paroles des morceaux

Script : `src/p3_scraping/lrclib.py`. Terminal : une barre de progression sur les morceaux.

### Déroulement, pour chaque morceau

| Ordre | Appel | Ce qu'il fait |
|---|---|---|
| 1 | `GET /api/get` | Recherche exacte : titre, artiste principal, album et durée arrondie. Un 404 veut dire « non trouvé » |
| 2 | `GET /api/search` (titre, artiste) | Seulement si l'appel 1 ne trouve rien : on garde le résultat dont la durée est la plus proche, si l'écart est d'au plus 2 s |

Le fichier est sauvegardé tous les 10 morceaux (un arrêt en fait perdre 9 au plus).

### Fichier produit

`lyrics_lrclib.parquet` : une ligne par morceau traité.

| Information | Colonnes |
|---|---|
| Le morceau Spotify | `track_id`, `track_name`, `artists`, `main_artist`, `album_name`, `duration_s` |
| Le morceau trouvé sur LRCLIB | `lrclib_id`, `lrc_track_name`, `lrc_artist_name`, `lrc_album_name`, `lrc_duration`, `duration_diff` (écart de durée en secondes) |
| Comment il a été trouvé | `match_method` : `get`, `search` ou `not_found` |
| Les paroles | `plainLyrics` (texte), `syncedLyrics` (texte avec le temps de chaque ligne), `instrumental`, `lyrics_found`, `has_synced`, `n_lines` (nombre de lignes) |
| La date | `scraped_at` |

### Les fonctions de `p3_scraping/lrclib.py`, une par une

```
scrape_lrclib()
 ├─ load_tracks()        table nettoyée, durée en secondes
 ├─ load_done()          morceaux déjà collectés (reprise)
 ├─ make_session()       en-têtes demandés par LRCLIB
 └─ pour chaque morceau restant :
     ├─ find_lyrics()    /api/get, puis /api/search  (via call_api)
     ├─ make_row()       une ligne du fichier
     └─ save()           tous les 10 morceaux, et à l'arrêt
 puis print_summary()
```

| Fonction | Rôle | Comment |
|---|---|---|
| `load_tracks()` | Lire les morceaux à chercher | Lit 6 colonnes de la table nettoyée (`track_id`, `track_name`, `artists`, `main_artist`, `album_name`, `duration_ms`) et ajoute `duration_s = duration_ms / 1000`. S'arrête avec un message clair si la table manque |
| `make_session()` | Préparer les requêtes | Lit `api_keys.txt` avec `dotenv_values`, puis crée une `requests.Session` avec les en-têtes `Lrclib-App-Id` et `User-Agent` (nom du projet et adresse de contact). S'arrête si `LRCLIB_APP_ID` manque |
| `retry_after(response)` | Savoir combien de temps attendre après un refus | Lit l'en-tête `Retry-After` ; 30 s s'il est absent |
| `call_api(session, endpoint, params)` | Envoyer **une** requête en respectant les règles | Attend au moins 0,4 s depuis la requête précédente. Un 404 renvoie `None` (« non trouvé »). Un 429 ou un 503 : attente de `Retry-After` plus 0 à 3 s, puis nouvel essai (5 fois au plus). Une autre erreur serveur ou un délai dépassé : 3 nouvelles tentatives après 2, 4 puis 8 s, puis une erreur |
| `find_lyrics(session, track)` | Trouver les paroles d'un morceau | 1) `/api/get` avec le titre, l'artiste principal, l'album et la durée arrondie. 2) Sinon `/api/search` avec le titre et l'artiste : parmi les résultats à 2 s près, celui dont la durée est la plus proche. Renvoie `(résultat, méthode)`, la méthode valant `get`, `search` ou `not_found` |
| `make_row(track, result, method)` | Construire la ligne du fichier | Recopie le morceau Spotify et la réponse de LRCLIB. Une chaîne de paroles vide devient une valeur manquante. Calcule `lyrics_found`, `has_synced`, `duration_diff`, `n_lines` (lignes non vides) et `scraped_at` |
| `load_done()` | Reprendre là où on s'était arrêté | Relit le fichier parquet s'il existe, en liste de lignes ; sinon une liste vide |
| `save(rows)` | Enregistrer | Réécrit tout le fichier parquet. `lrclib_id` est mis en entier qui accepte les manques (`Int64`), `instrumental` en booléen |
| `print_summary(lyrics)` | Bilan | Part des morceaux trouvés par chaque méthode, avec paroles, avec paroles synchronisées, instrumentaux |
| `scrape_lrclib()` | Programme principal | Retire les `track_id` déjà présents, puis parcourt les autres avec une barre `tqdm`. Un morceau en erreur n'est pas enregistré : l'erreur s'affiche et il sera retenté à la relance. Le bloc `finally` fait une dernière sauvegarde, même après un Ctrl+C |

### Appels non gardés

| Appel | Pourquoi |
|---|---|
| `GET /api/get-cached` | Comme `/api/get`, mais seulement dans le cache de LRCLIB : déjà couvert |
| `GET /api/get/{id}` | Il faut déjà connaître l'identifiant LRCLIB |
| `GET /api/search?q=…` | Recherche libre, moins précise que la recherche par titre et artiste |

---

## 2. Choix des chansons : lesquelles ont des paroles utilisables ?

Script : `src/p3_scraping/lyrics_filter.py`. Il n'interroge aucun site et ne modifie aucune parole. Il dresse la liste des chansons à garder : celles qui ont des paroles **en anglais**, et les **instrumentaux**.

| Étape | Ce qui est retiré | Chansons retirées | Chansons restantes |
|---|---|---:|---:|
| 0. Fichier LRCLIB | Point de départ : un morceau de la table nettoyée par ligne | 0 | 81 186 |
| 1. Morceau non trouvé | Aucun résultat sur LRCLIB | 19 266 | 61 920 |
| 2. Trouvé, sans paroles | Ni paroles, ni marqué instrumental : rien à mesurer | 20 | 61 900 |
| 3. Paroles vides | Le texte ne contient que des balises, comme `[Chorus]` | 2 | 61 898 |
| 4. Langue non anglaise | Confiance « anglais » sous 0,5 (les instrumentaux ne passent pas ce test) | 25 940 | **35 958** |

Les 35 958 chansons gardées sont **30 105 chansons chantées en anglais** et **5 853 instrumentaux**.

**Les choix faits ici**
- **Instrumental** = marqué instrumental par LRCLIB **et** sans paroles. Si un morceau est marqué instrumental mais a des paroles, les paroles l'emportent.
- **Pas de longueur minimum** : une chanson très courte reste. Ses métriques sont simplement moins stables.
- **Langue** : le détecteur `lingua` est construit sur **toutes les langues**, pour ne pas forcer un choix entre quelques-unes. Il donne la confiance, entre 0 et 1, que le texte est en anglais. Le seuil de 0,5 change peu de chose : 99,5 % des chansons gardées dépassent même 0,9.

| Seuil | 0,3 | **0,5** | 0,7 | 0,9 |
|---|---:|---:|---:|---:|
| Chansons chantées gardées | 30 176 | **30 105** | 30 039 | 29 944 |
| En % des chansons gardées à 0,5 | 100,2 % | **100 %** | 99,8 % | 99,5 % |

### Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/3_scraped/lrclib/lyrics_selection.csv` | Une ligne par chanson gardée : `track_id`, `is_instrumental`, `language`, `english_confidence`. Les paroles n'y sont pas recopiées |
| `lyrics_filter_log.csv` / `.png` (ce dossier) | Le tableau des étapes ci-dessus |
| `language_thresholds.csv` / `.png` (ce dossier) | Le tableau des seuils de langue ci-dessus |

### La fonction

`filter_lyrics()` lit le parquet de LRCLIB, applique les filtres 1 à 4 et note chacun avec `log_step()`, la même fonction qu'en partie 2. Pour la langue, elle appelle `compute_language_confidence_in_parallel()`, qui donne la confiance « anglais », et `detect_languages_in_parallel_of()`, qui donne la langue la plus probable, gardée pour information.

---

## 3. ListenBrainz : retrouver chaque artiste

Script : `src/p3_scraping/listenbrainz.py`. Il interroge les 35 958 morceaux qui ont des paroles en anglais ou qui sont instrumentaux (la liste de `lyrics_filter.py`) : les autres ne peuvent pas entrer dans le jeu commun.

**Le principe** : un nom d'artiste ne suffit pas, car plusieurs artistes peuvent porter le même. On cherche donc une **chanson** de l'artiste. Si son titre, son artiste **et** sa durée concordent, on est sûr de l'artiste, et on garde son identifiant unique (le MBID, donné par MusicBrainz). Une seule chanson validée suffit pour toutes les chansons de cet artiste.

### Déroulement

| Étape | Appel | Ce qu'il fait |
|---|---|---|
| 1. Chansons | `POST /1/metadata/lookup/` (50 chansons par requête) | « Outlier, Bonobo » → la chanson proposée par ListenBrainz |
| | `GET /1/metadata/recording/` (50 par requête) | Sa fiche : durée, artistes, année, musiciens. Elle sert à vérifier la durée |
| | `POST /1/popularity/recording` (50 par requête) | Son nombre d'écoutes et d'auditeurs |
| 2. Fiches | `GET /1/metadata/artist/` (50 artistes par requête) | Type, sexe, pays, années, tags et liens externes |
| | `POST /1/popularity/artist` (50 par requête) | Ses écoutes et ses auditeurs |
| 3. Similaires | `GET labs.api.listenbrainz.org/similar-artists/json` (un artiste par requête) | Jusqu'à 100 artistes écoutés par les mêmes personnes, avec un score : la base du graphe de la partie 7 |

### Trois essais par chanson

Une chanson non validée est redemandée autrement, du plus précis au plus large (`ATTEMPTS`) :

| Essai | Artiste envoyé | Titre envoyé |
|---|---|---|
| 1 | Clean Bandit | Symphony (feat. Zara Larsson) |
| 2 | Clean Bandit | Symphony |
| 3 | Clean Bandit feat. Zara Larsson | Symphony |

### Résultat

| Mesure | Nombre |
|---|---:|
| Chansons demandées | 35 958 |
| Chansons validées (titre, artiste et durée) | 24 740 (69 %) |
| Artistes identifiés | 6 665 sur 9 129 (73 %) |
| Chansons dont l'artiste est identifié | 31 644 (88 %) |
| Artistes avec au moins un artiste similaire | 6 016 |
| Paires d'artistes similaires | 517 970 |
| Crédits de musiciens | 43 308 |

### Fichiers produits, dans `data/3_scraped/listenbrainz/`

| Fichier | Une ligne = | Colonnes |
|---|---|---|
| `songs.csv` | un morceau demandé (vide s'il n'est pas retrouvé) | `track_id`, `main_artist`, `artist_mbid`, `all_artist_mbids` (tous les artistes d'un duo, séparés par `\|`), `recording_mbid`, `release_year`, `gap_s` (écart de durée), `listens`, `listeners` |
| `credits.csv` | une personne créditée sur un morceau | `track_id`, `artist_mbid`, `artist_name`, `type`, `instrument` |
| `artists.csv` | un artiste identifié | `main_artist`, `artist_mbid`, `type`, `gender`, `area`, `begin_year`, `end_year`, `tags` (du plus voté au moins voté), `links` (`site=adresse`), `listens`, `listeners` |
| `similar_artists.csv` | une paire d'artistes | `artist_mbid`, `similar_mbid`, `similar_name`, `score` |

### Les fonctions, une par une

| Fonction | Rôle | Comment |
|---|---|---|
| `shorten(text)` | Raccourcir un titre | Retire ce qui est entre parenthèses ou crochets, et ce qui suit « - ». « Hello - Remastered » devient « Hello » |
| `simplify(text)` | Comparer deux noms | `shorten()`, puis minuscules, sans espaces ni ponctuation. « Hello (Live) » et « hello » deviennent identiques |
| `load_songs()` | Choisir les morceaux à demander | Table nettoyée, limitée aux chansons de `lyrics_selection.csv`. Prépare les colonnes des trois essais |
| `identify(songs, artist_column, title_column)` | Un essai pour un paquet de chansons | Demande les chansons, puis leurs fiches. Ne complète que celles dont le titre, l'artiste et la durée (à 5 s près) concordent |
| `find_artists(songs)` | Étape 1 | Par paquets de 50 : les trois essais, les écoutes, puis l'enregistrement dans `songs.csv` et `credits.csv` |
| `get_artists()` | Étape 2 | Si les chansons d'un même nom mènent à deux artistes, le moins fréquent est renommé avec « (2) », comme « Luciano (2) » : chacun garde sa propre fiche. 8 chansons sont dans ce cas. Demande ensuite la fiche et la popularité de chaque artiste |
| `get_similar_artists()` | Étape 3 | Un artiste par requête. Sans artiste similaire, une ligne vide est écrite pour ne pas reposer la question |

---

## 4. Wikipédia : lire la page de chaque artiste

Script : `src/p3_scraping/wikipedia.py`. Il a besoin de `artists.csv` (ListenBrainz).

### Comment on arrive à la bonne page

| Étape | Exemple |
|---|---|
| 1. ListenBrainz a donné l'identifiant de l'artiste | `9a709693-…` |
| 2. On demande à **Wikidata** qui porte cet identifiant (propriété `P434`), 100 artistes par question | page « Bonobo (musician) » |
| 3. On construit l'adresse | `https://en.wikipedia.org/wiki/Bonobo_(musician)` |
| 4. On télécharge la page et on l'enregistre en entier | `html/9a709693-….html.gz` |

On ne cherche jamais une page par le nom de l'artiste : la page « Bonobo » parle d'un singe.

### Ce qu'on lit dans la page, avec BeautifulSoup

| Zone | Balises | Colonnes |
|---|---|---|
| L'encadré à droite | `table.infobox` : `th` (nom de la rubrique) et `td` (valeur) | `genres`, `origin`, `years_active`, `start_year` (la première année), `labels`, `instruments`, `occupations`, `members`, `past_members` |
| L'introduction | les `p` placés avant le premier `h2` | `biography` |
| Les catégories, en bas | `#mw-normal-catlinks li` | `categories` |
| Le menu des langues | `li.interlanguage-link a` | `languages` |

Le reste de l'article n'est pas gardé dans le tableau. Mais **la page entière est sur le PC** : pour ajouter une information oubliée, il suffit de compléter `read_page()` et de relancer, sans rien retélécharger.

### Résultat

| Mesure | Nombre |
|---|---:|
| Identifiants d'artistes demandés | 6 651 |
| Avec une page en anglais | 4 844 (73 %) |
| Noms d'artistes qui ont une page et une biographie | 4 855 |
| Noms d'artistes avec au moins un genre | 4 626 |

Il y a un peu plus de noms que de pages : deux noms de Spotify peuvent mener au même artiste, comme « The Miracles » et « Smokey Robinson & The Miracles ».

### Fichiers produits, dans `data/3_scraped/wikipedia/`

| Fichier | Contenu |
|---|---|
| `page_titles.csv` | Pour chaque artiste : son numéro Wikidata et le titre de sa page (vide s'il n'a pas de page en anglais) |
| `html/` | Les pages entières, compressées, une par artiste (278 Mo). Pas sur GitHub, car trop lourd |
| `artists_wikipedia.csv` | Une ligne par artiste qui a une page : `main_artist`, `artist_mbid`, `wikidata_id`, `page_title`, `wikipedia_url`, et les colonnes du tableau ci-dessus. Une liste est séparée par `\|` |

### Les fonctions, une par une

| Fonction | Rôle | Comment |
|---|---|---|
| `get_titles()` | Étape 1 : trouver les pages | Envoie à Wikidata la question `QUESTION`, écrite en SPARQL. Si deux pages portent le même identifiant (une erreur de Wikidata, comme pour Neil Young), garde celle qui contient le nom de l'artiste |
| `get_html(mbid, address)` | Étape 2 : obtenir une page | La relit sur le PC si elle y est déjà ; sinon la télécharge, l'enregistre et attend 2 secondes |
| `read_page(html)` | Étape 3 : lire une page | Retire les notes `[1]`, puis lit les quatre zones ci-dessus |
| `get_pages()` | Enchaîner les étapes 2 et 3 | Traite chaque artiste, puis écrit `artists_wikipedia.csv` |

---

## Les trois fonctions partagées (`outils/web.py`)

| Fonction | Rôle | Comment |
|---|---|---|
| `ask(method, url, token, ...)` | Envoyer une requête | Si le site est occupé (429 ou 5xx) ou si Internet est coupé, attend 10 s, puis 20 s, puis 30 s… jusqu'à 10 essais. Si le site refuse la requête, le script s'arrête avec le message d'erreur |
| `ask_json(method, url, token, ...)` | Envoyer une requête dont la réponse est en JSON | Appelle `ask()`. ListenBrainz répond parfois « tout va bien » avec une réponse vide : dans ce cas, attend un peu et redemande |
| `add_rows(path, rows)` | Enregistrer au fur et à mesure | Ajoute des lignes à la fin d'un CSV, et le crée s'il n'existe pas |

---

## Les fichiers d'exemples

| Fichier | Contenu |
|---|---|
| `lrclib_endpoints.md` | Les 2 endpoints de LRCLIB utilisés par la collecte, avec un exemple réel de réponse |
| `listenbrainz_endpoints.md` | Les 6 endpoints de ListenBrainz utilisés par la collecte, avec un exemple réel de réponse |

---

## Comment c'est fait concrètement

### Politesse envers les sites

- **Une requête à la fois** par script, avec une pause : 0,4 s pour LRCLIB, 2 s entre deux pages Wikipédia. ListenBrainz accepte 30 requêtes par 10 s : au-delà, il répond 429 et le script attend.
- **Site occupé ou coupure d'Internet** : on attend, puis on redemande, jusqu'à 10 fois.
- Chaque requête porte un `User-Agent`, le nom sous lequel le script se présente.
- Le jeton ListenBrainz n'est envoyé qu'à `api.listenbrainz.org`.

### Requêtes par lots

ListenBrainz accepte 50 chansons ou 50 artistes dans une seule requête, et Wikidata 100 artistes. Comme la limite compte les requêtes et non les éléments, un lot de 50 coûte autant qu'une seule chanson. Les artistes similaires et les pages Wikipédia se demandent un par un.

### Vérification des correspondances

Un résultat n'est gardé que s'il correspond vraiment au morceau Spotify :
- **LRCLIB** : `/api/get` cherche avec le titre, l'artiste principal, l'album et la durée arrondie à la seconde. Pour `/api/search`, la durée doit être à 2 s près.
- **ListenBrainz** : le titre, l'artiste **et** la durée (à 5 s près) doivent concorder. L'écart est gardé dans `gap_s`.
- **Wikipédia** : la page est trouvée par l'identifiant de l'artiste, jamais par son nom.

### Reprise après un arrêt

Il suffit de relancer la même commande : ce qui est déjà enregistré est sauté.
- **LRCLIB** : le fichier parquet est réécrit tous les 10 morceaux et à l'arrêt (Ctrl+C).
- **ListenBrainz** : les lignes sont ajoutées à la fin des CSV après chaque lot. Un parquet devrait être réécrit en entier à chaque fois : d'où le choix du CSV.
- **Wikipédia** : une page déjà enregistrée sur le PC n'est pas retéléchargée.

### Règles sur les données

- **Aucune donnée sur les utilisateurs** : on garde seulement des nombres d'écoutes et d'auditeurs.
- **Une valeur absente reste vide** : rien n'est inventé.
- Le titre, l'artiste et la durée Spotify ne sont pas répétés partout : on les retrouve dans la table nettoyée avec `track_id`.
- Les données sont dans `data/3_scraped/`, partagé sur Git, sauf `wikipedia/html/` (trop lourd).
