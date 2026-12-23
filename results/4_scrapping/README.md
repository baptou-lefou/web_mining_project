# Partie 4 : collectes sur le web (scraping)

> **En bref** : on enrichit chaque morceau de la table nettoyée avec des informations trouvées sur le web. **LRCLIB** donne ses paroles ; **ListenBrainz et MusicBrainz** donnent des métadonnées, des popularités et les relations entre artistes. Ces données serviront aux expériences enrichies de la partie 3, au text mining et à l'analyse de liens.

Ce fichier suit chaque collecte **dans l'ordre où elle se déroule** : pour chaque étape, ce qui s'affiche dans le terminal, les appels envoyés, les fichiers créés ou complétés et leurs colonnes. Viennent ensuite les fonctions de chaque script, une par une, puis « Comment c'est fait concrètement » (limites des API, reprise, vérification des correspondances).

Choix arrêtés le 16/12/2026.

## Vue d'ensemble

Besoins :
- la table nettoyée `data/2_clean_data/clean_dataset_spotify.csv` (81 186 morceaux, sans filtre de langue), produite par la partie 2 ;
- le fichier `api_keys.txt` à la racine du projet, **jamais commité** (il est dans `.gitignore`). Son modèle sans valeurs est `api_keys.example.txt`. Il contient :
  - `LRCLIB_APP_ID` : identifiant d'application LRCLIB ;
  - `LRCLIB_CONTACT` : adresse de contact, mise dans l'en-tête `User-Agent` de toutes les requêtes ;
  - `LISTENBRAINZ_TOKEN` : jeton gratuit, à créer sur https://listenbrainz.org/settings/.

| Script | Rôle | Commande | Sorties | Durée estimée |
|---|---|---|---|---|
| `lrclib/lrclib_lyrics.py` | **Collecte 1** : paroles | `uv run python src/scrapping/lrclib/lrclib_lyrics.py` | `data/3_scraped_data/lrclib/` | environ 13 à 14 h |
| `listenbrainz/listenbrainz_metadata.py` | **Collecte 2** : métadonnées, popularité, relations entre artistes | `uv run python src/scrapping/listenbrainz/listenbrainz_metadata.py` | `data/3_scraped_data/listenbrainz/` | environ 7 à 15 h, selon la charge des serveurs |
| `lrclib/explore_lrclib_endpoints.py` | Teste les endpoints de LRCLIB (une requête chacun) et décrit ce qu'ils renvoient | `uv run python src/scrapping/lrclib/explore_lrclib_endpoints.py` | `results/4_scrapping/lrclib_endpoints.md` | quelques secondes |
| `listenbrainz/explore_listenbrainz_endpoints.py` | Idem pour les 24 endpoints publics de ListenBrainz et MusicBrainz (code HTTP avec et sans jeton, exemple de champs) | `uv run python src/scrapping/listenbrainz/explore_listenbrainz_endpoints.py` | `results/4_scrapping/listenbrainz_endpoints.md` | environ 1 min |

Les deux collectes sont indépendantes : on peut les lancer l'une après l'autre ou en même temps. Les deux scripts `explore_…` servent de documentation des API : ils ne sont pas nécessaires à la collecte, et leurs fichiers `.md` justifient le choix des appels gardés.

---

## 1. LRCLIB : paroles des morceaux

Script : `src/scrapping/lrclib/lrclib_lyrics.py`. Terminal : une barre de progression sur les morceaux.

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

### Les fonctions de `lrclib_lyrics.py`, une par une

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

## 2. ListenBrainz et MusicBrainz : métadonnées, popularité et relations entre artistes

Script : `src/scrapping/listenbrainz/listenbrainz_metadata.py`. Les appels sont numérotés dans l'ordre où la collecte les envoie. Chaque étape a besoin que la précédente soit complète : si une étape a des éléments en échec, le script s'arrête et demande de relancer la même commande.

### Étape 1 : les morceaux

Terminal : `1. Morceaux : … déjà traités, … à traiter`, puis une barre de progression **par lots de 50 morceaux** (environ 1 600 lots). Durée : 30 min à 2 h selon la vitesse du serveur.

| # | Appel | Fréquence | Ce qu'il fait |
|---|---|---|---|
| 1 | `POST /1/metadata/lookup/` | 1 requête pour 50 morceaux | « titre + artiste principal » → morceau MusicBrainz proposé (MBID) |
| 2 | `GET /1/metadata/recording/` (`inc=artist tag release`) | 1 requête pour 50 morceaux | Décrit chaque morceau proposé. Le MBID n'est accepté que si le **titre**, l'**artiste** et la **durée (± 5 s)** correspondent : sinon on garderait des versions live ou des remix |
| 3 | `POST /1/popularity/recording` | 1 requête par lot, pour les seuls morceaux retenus | Nombre d'écoutes et d'auditeurs du morceau |

Fichiers complétés après chaque lot (`recordings.csv` en dernier : c'est lui qui sert de repère pour la reprise) :

| Fichier | Une ligne = | Colonnes |
|---|---|---|
| `recordings.csv` | un morceau du dataset | `track_id` ; `match_status` (`matched`, `uncertain`, `not_found`) et `match_evidence` (critères remplis : `title`, `artist`, `duration`, et `spotify_link` si MusicBrainz donne un lien vers ce morceau Spotify) ; `recording_mbid`, `artist_mbids` et `mb_artist_names` (artistes crédités) ; `first_release_date` ; `total_listen_count`, `total_user_count` (popularité) ; `duration_diff_s` ; pour un morceau refusé, `proposed_recording_name` et `proposed_artist_credit` (pour vérifier le refus à la main) ; `collected_at` |
| `tags.csv` | un tag | `level` (`recording` = le morceau, `release_group` = son album), `mbid`, `track_id`, `tag`, `count` (nombre de votes), `genre_mbid` (rempli si le tag est un genre MusicBrainz), `collected_at` |
| `credits.csv` | un rôle sur un morceau retenu | `track_id`, `recording_mbid`, `artist_mbid`, `artist_name`, `type` (`vocal`, `instrument`, `performer`, `conductor`…), `instrument` (guitare, basse…), `collected_at`. Seulement les participants en plus de ceux qui signent le morceau |

Non gardés : le nom de l'album, les codes ISRC et les liens externes du morceau (Spotify, YouTube…).

### Étape 2 : les noms d'artistes

Terminal : `2. Noms d'artistes : … déjà traités, … à traiter`, puis une barre de progression **par lots de 10 noms** (environ 1 600 lots). Durée : environ 1,5 à 2 h (MusicBrainz n'accepte qu'une requête par seconde).

Chaque nom de la colonne `artists` (environ 30 000) reçoit un identifiant d'artiste (MBID), de deux façons, dans cet ordre :

| # | Appel | Fréquence | Ce qu'il fait |
|---|---|---|---|
| — | *(aucun appel)* | — | Le nom figure dans le crédit d'un morceau retenu à l'étape 1 : on prend son MBID (environ 45 % des noms). Ces noms sont écrits tout de suite |
| 4 | `GET musicbrainz.org/ws/2/artist/?query=artist:"A" OR …` | 1 requête pour 10 noms | Pour les autres noms : recherche du nom exact sur MusicBrainz. Le 1er résultat au nom identique est gardé ; les homonymes (environ 10 % des noms) sont comptés |

| Fichier | Une ligne = | Colonnes |
|---|---|---|
| `artist_name_matches.csv` | un nom d'artiste Spotify | `spotify_artist_name`, `artist_mbid`, `match_method` (`recording`, `name_search` ou `not_found`), `match_evidence` (morceau qui le prouve, `unique_name` ou `N_homonyms_first_kept`), `n_tracks_in_dataset`, `collected_at` |

C'est la **clé de jointure** entre le dataset Spotify (noms) et MusicBrainz (MBID).

### Étape 3 : les artistes

Terminal : `3. Artistes : … déjà traités, … à traiter`, puis une barre de progression **par lots de 10 artistes** (environ 2 700 lots). C'est l'étape la plus longue : environ 5 à 13 h.

Les artistes traités sont ceux de l'étape 2 et ceux crédités sur les morceaux retenus (featurings), environ 27 000.

| # | Appel | Fréquence | Ce qu'il fait |
|---|---|---|---|
| 5 | `GET /1/metadata/artist/` (`inc=tag`) | 1 requête pour 10 artistes | Fiche de l'artiste, ses tags (souvent ses genres) et ses liens externes |
| 6 | `POST /1/popularity/artist` | 1 requête pour 10 artistes | Nombre d'écoutes et d'auditeurs de l'artiste |
| 7 | `GET labs.api.listenbrainz.org/similar-artists/json` | 1 requête par artiste | Jusqu'à 100 artistes « écoutés par les mêmes personnes », avec un score : la base du **graphe des artistes**. Un artiste par requête : avec plusieurs, l'API mélange les résultats |
| 8 | `GET /1/popularity/top-recordings-for-artist/{mbid}` | 1 requête par artiste | Ses 20 morceaux les plus écoutés : le morceau du dataset est-il un tube de l'artiste ? |
| — | *(aucun appel)* | — | Collaborations documentées, déduites de l'étape 1 (`artist_mbids` de `recordings.csv`, et `credits.csv`) |

Fichiers complétés après chaque lot de 10 artistes (`artists.csv` en dernier : c'est le repère de la reprise) :

| Fichier | Une ligne = | Colonnes |
|---|---|---|
| `tags.csv` (suite) | un tag d'artiste | mêmes colonnes qu'à l'étape 1, avec `level = artist` et `track_id` vide |
| `artist_external_links.csv` | un lien d'un artiste | `artist_mbid`, `link_type` (wikidata, official homepage, discogs, réseaux sociaux…), `url`, `collected_at` |
| `artist_relationships.csv` | un couple d'artistes (le graphe) | `artist_source_mbid`, `artist_source_name`, `artist_target_mbid`, `artist_target_name`, `relationship_type`, `similarity_score`, `algorithm`, `source`, `target_in_dataset`, `collected_at`, `recording_mbid`, `track_id` |
| `artist_top_recordings.csv` | un morceau du top 20 d'un artiste | `artist_mbid`, `rank`, `recording_mbid`, `total_listen_count`, `in_dataset` (est-ce un morceau retenu du dataset ?), `collected_at` |
| `artists.csv` | un artiste | `artist_mbid`, `name`, `type` (personne, groupe…), `gender`, `area` (pays ou ville), `begin_year`, `end_year`, `total_listen_count`, `total_user_count`, `n_tracks_in_dataset`, `collected_at` |

Dans `artist_relationships.csv`, les sources ne sont jamais mélangées :

| `relationship_type` | `source` | Signification | Score |
|---|---|---|---|
| `similar_artist_labs` | `listenbrainz_labs_similar_artists` | Similarité algorithmique (co-écoute des utilisateurs). Ce n'est **ni une collaboration ni une influence** | oui, avec le nom de l'algorithme |
| `co_credited` | `musicbrainz_artist_credit` | Artistes qui signent ensemble un morceau (ex. « Katy Perry feat. Juicy J ») | non |
| `vocal`, `instrument`, `performer`… | `musicbrainz_recording_rels` | Un artiste a participé au morceau d'un autre, dans ce rôle | non |

`recording_mbid` et `track_id` ne sont remplis que pour les deux derniers types : ils donnent le morceau qui prouve la collaboration.

### Fin de la collecte

1. **Bilan** dans le terminal : morceaux retenus, incertains et non trouvés ; méthodes d'identification des noms et nombre d'homonymes ; nombre d'artistes ; relations par type ; requêtes en erreur.
2. **Copie en parquet** de chaque CSV dans le sous-dossier `parquet/` : c'est elle qu'il faut relire pour l'analyse (5 à 10 fois plus petite, plus rapide, types des colonnes gardés). Les CSV restent : ils servent à la reprise.
3. **Journal** `scraping_log.csv`, complété à chaque lancement (même interrompu) : une ligne par requête, avec `endpoint`, `parameters`, `http_code`, `status` (`ok`, `absent`, `auth_required`, `rate_limited`, `http_error`), `n_values`, `error`, `requested_at`.

Volume : environ 66 000 requêtes, dont 54 000 pour les appels 7 et 8.

### Appels non gardés

| Appel | Pourquoi |
|---|---|
| `GET /1/lb-radio/artist/{mbid}` | 2e liste d'artistes similaires (20 au plus), sans score. 81 % de ses couples sont déjà dans l'appel 7, pour 1 requête de plus par artiste (environ 2 à 6 h) |
| `GET /1/stats/artist/{mbid}/listeners` | Presque les mêmes totaux que l'appel 6, pour 1 requête par artiste. Renvoie aussi des pseudos d'utilisateurs (jamais gardés) |
| `GET /1/popularity/top-release-groups-for-artist/{mbid}` | Top des albums de l'artiste : 1 requête par artiste, apport faible |
| `GET /1/metadata/release_group/`, `POST /1/popularity/release-group`, `GET /1/stats/release-group/{mbid}/listeners` | Informations sur les albums, peu utiles pour le modèle |
| `GET /1/metadata/lookup/` | Même chose que l'appel 1, mais un morceau par requête |
| `GET /1/stats/sitewide/*` (8 endpoints) | Statistiques globales du site, sans lien avec nos morceaux |
| `GET /1/explore/fresh-releases/` | Nouveautés des derniers jours, sans lien avec nos morceaux |
| `GET /1/validate-token` | Vérification du jeton au démarrage, inutile : un jeton refusé fait de toute façon échouer l'appel 1 |

---

### Les fonctions de `listenbrainz_metadata.py`, une par une

```
scrape_listenbrainz()
 ├─ setup()                         clés, session, dossier de sortie
 ├─ load_tracks()                   table nettoyée
 ├─ étape 1 : scrape_tracks()       par lots de 50 : scrape_track_lot() -> track_rows() -> write_files()
 ├─ retained_recordings()           morceaux retenus, relus dans recordings.csv
 ├─ étape 2 : identify_artists()    artists_from_recordings(), puis search_artists() par 10 noms
 ├─ étape 3 : scrape_artists()      par lots de 10 : scrape_artist_lot() -> artist_rows() -> write_files()
 ├─ print_summary()                 bilan
 ├─ convert_to_parquet()            copies dans parquet/
 └─ (finally) scraping_log.csv      journal des requêtes, même après un arrêt
```

**Requêtes**

| Fonction | Rôle | Comment |
|---|---|---|
| `setup()` | Préparer la collecte | Lit `api_keys.txt` (`dotenv_values`). S'arrête avec un message qui explique où créer le jeton si `LISTENBRAINZ_TOKEN` manque. Crée la session HTTP avec le `User-Agent` et le dossier de sortie |
| `call_api(method, url, params, body, auth)` | **Point de passage de toutes les requêtes** | Appelle `send`, retire les données d'utilisateurs (`remove_private`), réduit les tops (`shorten`), note la requête dans le journal, et renvoie `(code HTTP, données JSON, date)` |
| `send(...)` | Envoyer une requête en respectant les limites | Pause minimale (0,2 s, ou 1,1 s pour MusicBrainz). Jeton ajouté seulement vers `api.listenbrainz.org`. Si `X-RateLimit-Remaining` vaut 0 : attente de la fin de la fenêtre. 429 ou 503 : attente puis nouvel essai (10 fois au plus). Autre erreur serveur ou délai dépassé : 3 nouvelles tentatives après 2, 4 puis 8 s |
| `reset_in(headers)` | Durée d'attente demandée | `X-RateLimit-Reset-In`, sinon `Retry-After`, sinon 10 s |
| `read_json(r)` | Lire la réponse | Le JSON, ou `None` si la réponse n'en contient pas (page d'erreur HTML) |
| `remove_private(data)` | **Protéger les utilisateurs** | Parcourt toute la réponse et retire les clés `listeners`, `user_name`, `user_id`, `musicbrainz_id` |
| `shorten(url, data)` | Alléger les tops d'artiste | L'API renvoie tout le catalogue de l'artiste : on ne garde que les 20 premiers morceaux, et seulement leur MBID et leurs écoutes |
| `request_status(status, data)` | Statut lisible pour le journal | `ok`, `absent` (404, 204 ou réponse vide), `auth_required` (401, 403), `rate_limited` (429, 503), `http_error` |
| `failed(status)` | La requête est-elle à retenter ? | Oui sans réponse, sur 401, 403, 429 ou une erreur serveur. Un 404 n'est pas un échec : l'élément est simplement absent |
| `fetch_lot(items, fetch)` | Envoyer un lot, en le coupant si besoin | Si l'API refuse le lot (400 ou 413), le coupe en deux et recommence sur chaque moitié, jusqu'à un seul élément. Renvoie la liste des `(éléments, données, date)`, ou `None` si une requête a échoué |
| `url_of(url, params)` | Adresse complète d'une requête GET | Utilisée par le script `explore_listenbrainz_endpoints.py` |

**Fichiers**

| Fonction | Rôle | Comment |
|---|---|---|
| `append(name, rows)` | Ajouter des lignes à un CSV | `to_csv(mode="a")`, avec l'en-tête seulement si le fichier est nouveau. Les colonnes viennent du dictionnaire `COLUMNS`, en haut du script |
| `write_files(files)` | Écrire les lignes d'un lot | Appelle `append` pour chaque fichier, dans l'ordre : le fichier repère de la reprise est toujours le dernier |
| `read(name, columns)` | Relire des colonnes d'un fichier de sortie | En texte, avec les cases vides en `""` ; `keep_default_na=False` évite qu'un artiste nommé « NA » ou « Null » devienne une valeur manquante. Tableau vide si le fichier n'existe pas |
| `number(n)` | Afficher un nombre | Avec une espace comme séparateur de milliers (`81 186`) |

**Étape 1 : les morceaux**

| Fonction | Rôle | Comment |
|---|---|---|
| `load_tracks()` | Lire les morceaux | 6 colonnes de la table nettoyée. La constante `N_TRACKS` permet de limiter la collecte aux N premiers morceaux pour un test rapide (`None` = tous) |
| `normalize(text)` | Rendre deux titres ou deux noms comparables | Minuscules ; accents retirés (`unicodedata`) ; « (…) », « […] » et « - … » retirés ; apostrophes retirées ; autre ponctuation remplacée par une espace |
| `same_title(a, b)` | Les titres correspondent-ils ? | Égaux une fois normalisés, ou l'un contenu dans l'autre en mots entiers |
| `check_match(track, meta)` | Vérifier le morceau proposé | Note les critères remplis : `title`, `artist` (un des artistes crédités figure dans `artists`), `duration` (à 5 s près), et en bonus `spotify_link`. Le morceau n'est retenu (`matched`) que si les trois premiers sont remplis ; sinon `uncertain` |
| `scrape_track_lot(lot)` | Traiter 50 morceaux | 1) `lookup` : une proposition de MBID par morceau, retrouvée grâce au champ `index` de la réponse. 2) `metadata/recording` des morceaux proposés. 3) `check_match`. 4) `popularity/recording` des morceaux retenus. Renvoie `None` si une requête a échoué : le lot sera retenté à la relance |
| `track_rows(...)` | Construire les lignes du lot | Pour un morceau refusé : son statut et ce que l'API proposait. Pour un morceau retenu : MBID, artistes crédités, date de sortie, popularité, puis ses tags (`tags.csv`) et ses rôles (`credits.csv`) |
| `scrape_tracks(tracks)` | Étape 1 complète | Saute les `track_id` déjà dans `recordings.csv`, traite le reste par lots de 50, écrit chaque lot réussi. Renvoie le nombre de morceaux en échec |

**Étape 2 : les noms d'artistes**

| Fonction | Rôle | Comment |
|---|---|---|
| `same_name(a, b)` | Deux noms désignent-ils le même artiste ? | Égaux une fois normalisés. Pour un nom fait seulement de ponctuation (ex. « !!! »), comparaison simple en minuscules |
| `retained_recordings()` | Relire les morceaux retenus | Lit `recordings.csv` et reforme, pour chaque morceau retenu, la liste `(MBID, nom)` de ses artistes crédités |
| `artists_from_recordings(tracks, retained)` | Identifier un nom **sans requête** | Si un nom de la colonne `artists` est identique au nom d'un artiste crédité sur ce morceau retenu, on prend son MBID (`match_method = recording`) |
| `name_query(name)` | Écrire la recherche d'un nom exact | `artist:"nom"`, avec les guillemets et barres obliques protégés |
| `search_artists(names)` | Chercher 10 noms en une requête | Une seule recherche MusicBrainz : `artist:"A" OR artist:"B" OR …`, 100 résultats. Pour chaque nom, on garde le 1er résultat au nom identique ; s'il y en a plusieurs, c'est noté `N_homonyms_first_kept` |
| `identify_artists(tracks, retained)` | Étape 2 complète | Liste les noms distincts de la colonne `artists`, saute ceux déjà traités, écrit d'abord ceux trouvés par un morceau, puis cherche les autres par lots de 10. Ajoute à chaque nom son nombre de morceaux dans le dataset |

**Étape 3 : les artistes**

| Fonction | Rôle | Comment |
|---|---|---|
| `credit_relations(retained, dataset)` | Préparer les collaborations | Pour chaque morceau retenu : un lien `co_credited` entre chaque paire d'artistes crédités ensemble, et un lien par rôle de `credits.csv` (vocal, instrument…) vers chaque artiste crédité. Un rôle tenu par un artiste déjà crédité est ignoré (déjà couvert par `co_credited`). Rangé par artiste source |
| `scrape_artist_lot(lot, info)` | Traiter 10 artistes | 2 requêtes pour tout le lot (`metadata/artist`, `popularity/artist`), puis `artist_rows` pour chacun |
| `artist_rows(mbid, meta, pop, info)` | Construire les lignes d'un artiste | 2 requêtes de plus : artistes similaires (labs), puis top des morceaux. Y ajoute ses collaborations préparées, ses tags, ses liens et sa fiche. Renvoie `None` si une requête a échoué |
| `scrape_artists(tracks, retained)` | Étape 3 complète | Liste les artistes (ceux de l'étape 2 et ceux crédités sur les morceaux retenus), compte leurs morceaux dans le dataset, prépare les collaborations, saute ceux déjà dans `artists.csv`, puis traite le reste par lots de 10 |

**Fin**

| Fonction | Rôle | Comment |
|---|---|---|
| `print_summary(n)` | Bilan | Relu dans les fichiers : statuts des morceaux, méthodes d'identification des noms, homonymes, nombre d'artistes, relations par type, requêtes en erreur |
| `convert_to_parquet()` | Copies pour l'analyse | Relit chaque CSV et l'écrit en `.parquet` dans `parquet/`, en affichant le gain de taille |
| `scrape_listenbrainz()` | Programme principal | Enchaîne les 3 étapes. S'arrête avec un message si l'étape 1 ou 2 a des éléments en échec, car l'étape suivante a besoin qu'elle soit complète. Le bloc `finally` ajoute le journal des requêtes à `scraping_log.csv`, même après une erreur ou un Ctrl+C |

---

## Les scripts de test des endpoints

Ils ne servent pas à la collecte : ils décrivent les API, pour justifier le choix des appels gardés. Chacun **réutilise** les fonctions de requête de sa collecte (même session, mêmes en-têtes, même protection des utilisateurs).

| Script | Fonction | Rôle et comment |
|---|---|---|
| `lrclib/explore_lrclib_endpoints.py` | `explore_endpoints()` | Appelle une fois chacun des 5 endpoints de lecture de LRCLIB avec l'exemple « Adele - Hello », et écrit `lrclib_endpoints.md` : un tableau (endpoint, code HTTP, utilisé ou non), puis pour chacun son rôle, la requête exacte, le code HTTP et un exemple des champs renvoyés |
| `listenbrainz/explore_listenbrainz_endpoints.py` | `explore_endpoints()` | Teste les 24 endpoints publics de la liste `ENDPOINTS` (exemple : Adele), d'abord **sans jeton**, puis avec si l'API répond 401 ou 403. Écrit `listenbrainz_endpoints.md` : code sans et avec jeton, jeton requis, utilisé ou non, et un exemple des champs |
| les deux | `example_fields(data)` | Parcourt une réponse JSON et liste chaque champ avec un exemple de valeur (texte coupé à 70 caractères). Seul le 1er élément d'une liste est décrit. Côté ListenBrainz, les clés d'utilisateurs sont sautées et un dictionnaire indexé par MBID n'est décrit qu'une fois |

---

## Comment c'est fait concrètement

### Politesse envers les API

- **Une requête à la fois**, avec une pause minimale entre deux requêtes :
  - LRCLIB : 0,4 s (150 requêtes par minute au plus) ;
  - ListenBrainz : 0,2 s, en respectant en plus ses en-têtes `X-RateLimit-*`. La limite est de 30 requêtes par 10 s : quand `X-RateLimit-Remaining` vaut 0, le script attend `X-RateLimit-Reset-In` secondes ;
  - MusicBrainz : 1,1 s (sa règle est d'au plus une requête par seconde).
- **Réponse 429 (trop de requêtes) ou 503 (serveur occupé)** : on attend le délai indiqué par l'API (`Retry-After`), plus un petit délai aléatoire, puis on réessaie.
- **Autre erreur serveur (5xx) ou délai dépassé** : 3 nouvelles tentatives, après 2, 4 puis 8 s.
- Chaque requête porte un `User-Agent` qui nomme le projet et donne une adresse de contact, comme les API le demandent.
- Le jeton ListenBrainz n'est envoyé qu'à `api.listenbrainz.org`, jamais à MusicBrainz ni à l'API labs.

### Requêtes par lots (ListenBrainz)

Plusieurs endpoints acceptent une liste d'éléments en une seule requête : 50 morceaux (appels 1 à 3), ou 10 noms ou artistes (appels 4 à 6). La limite de l'API compte les requêtes, pas les éléments : un lot de 50 coûte autant qu'un seul morceau. Si l'API refuse un lot (erreur 400 ou 413), la fonction `fetch_lot` le coupe en deux, jusqu'à un seul élément si besoin. Les appels 7 et 8 ne fonctionnent qu'un artiste à la fois.

### Vérification des correspondances

Un résultat n'est gardé que s'il correspond vraiment au morceau Spotify :
- **LRCLIB** : `/api/get` cherche avec le titre, l'artiste principal, l'album et la durée arrondie à la seconde. Pour `/api/search`, la durée doit être à 2 s près.
- **ListenBrainz** : le titre, l'artiste **et** la durée (à 5 s près) doivent correspondre. Les titres et les noms sont d'abord **normalisés** (fonction `normalize`) : minuscules, accents et apostrophes retirés, « (feat. …) », « [Live] » et « - Remastered … » retirés. Un titre peut aussi être contenu dans l'autre, en mots entiers.
- **MusicBrainz** (noms d'artistes) : le nom trouvé doit être identique une fois normalisé.

### Reprise après un arrêt

Il suffit de relancer la même commande : ce qui est déjà enregistré est sauté.
- **LRCLIB** : le fichier parquet est réécrit tous les 10 morceaux et à l'arrêt (Ctrl+C). À la relance, les `track_id` déjà présents sont sautés.
- **ListenBrainz** : les CSV sont **complétés** (lignes ajoutées à la fin) après chaque lot. Un fichier par étape sert de repère : `recordings.csv`, `artist_name_matches.csv` puis `artists.csv`. Il est écrit en dernier, après les autres fichiers du lot, et ce qui y figure est sauté à la relance. Un lot dont une requête a échoué n'est pas écrit du tout : il sera retenté.
- Les CSV permettent d'ajouter des lignes à la fin en un instant ; un parquet devrait être réécrit en entier. D'où le choix du CSV pendant la collecte, puis d'une copie en parquet à la fin.

### Règles sur les données

- **Aucune donnée sur les utilisateurs** : les clés JSON qui désignent des utilisateurs (`listeners`, `user_name`, `user_id`, `musicbrainz_id`) sont retirées de chaque réponse dès sa réception, avant toute écriture.
- **Une valeur absente reste vide** : rien n'est inventé.
- **Seules les colonnes utiles** au modèle, au graphe ou à la vérification sont gardées. Le titre, l'artiste et la durée Spotify ne sont pas répétés dans les fichiers ListenBrainz : on les retrouve dans la table nettoyée par `track_id`.
- **Chaque ligne porte sa date de collecte** (`collected_at` ou `scraped_at`), car les nombres d'écoutes augmentent chaque jour. L'adresse de chaque requête n'est pas répétée sur chaque ligne : elle est dans `scraping_log.csv` (ListenBrainz) et se reconstruit à partir du MBID.
- Les données collectées sont dans `data/3_scraped_data/`, partagé sur Git, sauf `artist_relationships.csv` (trop lourd pour GitHub) : la même table est dans `parquet/`.
