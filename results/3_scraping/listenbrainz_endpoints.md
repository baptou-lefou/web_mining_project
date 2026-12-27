# Endpoints ListenBrainz utilisés

Un endpoint est une adresse de l'API à laquelle on pose un type de question. Ce fichier décrit les 6 que la collecte utilise (`src/p3_scraping/listenbrainz.py`), dans l'ordre où elle les appelle, avec un exemple réel : Adele et sa chanson « Hello », demandés le 26/12/2026.

Les adresses en `/1` sont celles de https://api.listenbrainz.org/1 (jeton gratuit) ; `labs` est https://labs.api.listenbrainz.org (sans jeton). Aucune donnée sur les utilisateurs n'est gardée.

| Endpoint | Rôle | Par requête |
|---|---|---|
| `POST /1/metadata/lookup/` | Retrouver une chanson à partir de son titre et de son artiste | 50 chansons |
| `GET /1/metadata/recording/` | Lire la fiche de la chanson, pour vérifier sa durée | 50 chansons |
| `POST /1/popularity/recording` | Connaître la popularité d'une chanson | 50 chansons |
| `GET /1/metadata/artist/` | Lire la fiche d'un artiste | 50 artistes |
| `POST /1/popularity/artist` | Connaître la popularité d'un artiste | 50 artistes |
| `GET labs/similar-artists/json` | Trouver les artistes écoutés par les mêmes personnes | 1 artiste |

## `POST /1/metadata/lookup/`

- **À quoi il sert** : Retrouver une chanson à partir de son titre et de son artiste.
- **Ce qu'on garde** : `recording_mbid` (identifiant de la chanson) et les noms trouvés, pour les comparer aux nôtres
- **Exemple de requête** : `https://api.listenbrainz.org/1/metadata/lookup/` avec le corps `{"recordings": [{"artist_name": "Adele", "recording_name": "Hello"}]}`
- **Réponse** (textes coupés à 70 caractères) :
  - `[].artist_credit_id` : 497084
  - `[].artist_credit_name` : "Adele"
  - `[].artist_mbids[]` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].artist_name_arg` : "Adele"
  - `[].index` : 0
  - `[].recording_arg` : "Hello"
  - `[].recording_mbid` : "0a8e8d55-4b83-4f8a-9732-fbb5ded9f344"
  - `[].recording_name` : "Hello"
  - `[].recording_name_arg` : "Hello"
  - `[].release_mbid` : "2b4c1e9c-1904-4155-9df6-d1681ddef130"
  - `[].release_name` : "25"
  - `[].release_name_arg` : null

## `GET /1/metadata/recording/`

- **À quoi il sert** : Lire la fiche de la chanson, pour vérifier sa durée.
- **Ce qu'on garde** : la durée, l'année, les identifiants des artistes et les musiciens crédités
- **Exemple de requête** : `https://api.listenbrainz.org/1/metadata/recording/?recording_mbids=0a8e8d55-4b83-4f8a-9732-fbb5ded9f344&inc=artist+release`
- **Réponse** (textes coupés à 70 caractères) :
  - `<mbid>.artist.artist_credit_id` : 497084
  - `<mbid>.artist.artists[].area` : "United Kingdom"
  - `<mbid>.artist.artists[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `<mbid>.artist.artists[].begin_year` : 1988
  - `<mbid>.artist.artists[].gender` : "Female"
  - `<mbid>.artist.artists[].join_phrase` : ""
  - `<mbid>.artist.artists[].name` : "Adele"
  - `<mbid>.artist.artists[].rels.free streaming` : "https://www.deezer.com/artist/75798"
  - `<mbid>.artist.artists[].rels.lyrics` : "https://genius.com/artists/Adele"
  - `<mbid>.artist.artists[].rels.official homepage` : "https://www.adele.com/"
  - `<mbid>.artist.artists[].rels.purchase for download` : "https://www.beatport.com/artist/adele/105417"
  - `<mbid>.artist.artists[].rels.social network` : "https://www.instagram.com/adele/"
  - `<mbid>.artist.artists[].rels.streaming` : "https://tidal.com/artist/3521920"
  - `<mbid>.artist.artists[].rels.wikidata` : "https://www.wikidata.org/wiki/Q23215"
  - `<mbid>.artist.artists[].rels.youtube` : "https://www.youtube.com/channel/UCsRM0YB_dabtEPGPTKo-gcw"
  - `<mbid>.artist.artists[].type` : "Person"
  - `<mbid>.artist.name` : "Adele"
  - `<mbid>.recording.first_release_date` : "2015-10-23"
  - `<mbid>.recording.isrcs[]` : "GBBKS1500214"
  - `<mbid>.recording.length` : 295493
  - `<mbid>.recording.name` : "Hello"
  - `<mbid>.recording.rels[].artist_mbid` : "d6f3c7d7-3c95-4bf6-8647-0efeec36d704"
  - `<mbid>.recording.rels[].artist_name` : "Emile Haynie"
  - `<mbid>.recording.rels[].instrument` : "other instruments"
  - `<mbid>.recording.rels[].type` : "instrument"
  - `<mbid>.recording.url_rels[].type` : "streaming"
  - `<mbid>.recording.url_rels[].url` : "https://tidal.com/track/165814026"
  - `<mbid>.release.album_artist_name` : "Adele"
  - `<mbid>.release.caa_id` : 12266354356
  - `<mbid>.release.caa_release_mbid` : "0fd7b9f9-5921-42c1-bb90-1a3f76b7b628"
  - `<mbid>.release.mbid` : "2b4c1e9c-1904-4155-9df6-d1681ddef130"
  - `<mbid>.release.name` : "25"
  - `<mbid>.release.release_group_mbid` : "5537624c-3d2f-4f5c-8099-df916082c85c"
  - `<mbid>.release.year` : 2015

## `POST /1/popularity/recording`

- **À quoi il sert** : Connaître la popularité d'une chanson.
- **Ce qu'on garde** : le nombre d'écoutes et d'auditeurs
- **Exemple de requête** : `https://api.listenbrainz.org/1/popularity/recording` avec le corps `{"recording_mbids": ["0a8e8d55-4b83-4f8a-9732-fbb5ded9f344"]}`
- **Réponse** (textes coupés à 70 caractères) :
  - `[].recording_mbid` : "0a8e8d55-4b83-4f8a-9732-fbb5ded9f344"
  - `[].total_listen_count` : 89178
  - `[].total_user_count` : 10004

## `GET /1/metadata/artist/`

- **À quoi il sert** : Lire la fiche d'un artiste.
- **Ce qu'on garde** : le type, le sexe, le pays, les années, les tags et les liens externes
- **Exemple de requête** : `https://api.listenbrainz.org/1/metadata/artist/?artist_mbids=cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493&inc=tag`
- **Réponse** (textes coupés à 70 caractères) :
  - `[].area` : "United Kingdom"
  - `[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].begin_year` : 1988
  - `[].gender` : "Female"
  - `[].mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].name` : "Adele"
  - `[].rels.free streaming` : "https://www.deezer.com/artist/75798"
  - `[].rels.lyrics` : "https://genius.com/artists/Adele"
  - `[].rels.official homepage` : "https://www.adele.com/"
  - `[].rels.purchase for download` : "https://www.beatport.com/artist/adele/105417"
  - `[].rels.social network` : "https://www.instagram.com/adele/"
  - `[].rels.streaming` : "https://tidal.com/artist/3521920"
  - `[].rels.wikidata` : "https://www.wikidata.org/wiki/Q23215"
  - `[].rels.youtube` : "https://www.youtube.com/channel/UCsRM0YB_dabtEPGPTKo-gcw"
  - `[].tag.artist[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].tag.artist[].count` : 1
  - `[].tag.artist[].genre_mbid` : "31be54b2-4d0c-42df-aa44-c496c7b4c3c3"
  - `[].tag.artist[].tag` : "r&b"
  - `[].type` : "Person"

## `POST /1/popularity/artist`

- **À quoi il sert** : Connaître la popularité d'un artiste.
- **Ce qu'on garde** : le nombre d'écoutes et d'auditeurs
- **Exemple de requête** : `https://api.listenbrainz.org/1/popularity/artist` avec le corps `{"artist_mbids": ["cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"]}`
- **Réponse** (textes coupés à 70 caractères) :
  - `[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].total_listen_count` : 28135271
  - `[].total_user_count` : 323790

## `GET labs/similar-artists/json`

- **À quoi il sert** : Trouver les artistes écoutés par les mêmes personnes.
- **Ce qu'on garde** : l'identifiant, le nom et le score de chaque artiste similaire (100 au plus)
- **Exemple de requête** : `https://labs.api.listenbrainz.org/similar-artists/json?artist_mbids=cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493&algorithm=session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30`
- **Nombre de résultats** : 100
- **Réponse** (textes coupés à 70 caractères) :
  - `[].artist_mbid` : "cc197bad-dc9c-440d-a5b5-d52ba2e14234"
  - `[].name` : "Coldplay"
  - `[].comment` : ""
  - `[].type` : "Group"
  - `[].gender` : null
  - `[].score` : 5932
  - `[].reference_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
