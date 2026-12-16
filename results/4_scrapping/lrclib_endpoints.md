# Endpoints LRCLIB testés

API : https://lrclib.net/api. Généré le 16/12/2026 par `src/scrapping/lrclib/explore_lrclib_endpoints.py`.

LRCLIB ne demande pas de jeton : la collecte envoie seulement les en-têtes `Lrclib-App-Id` et `User-Agent` (avec une adresse de contact). Les endpoints d'écriture (`POST /api/request-challenge`, `POST /api/publish`) ne sont pas testés.

| Endpoint | Code HTTP | Utilisé dans la collecte |
|---|---|---|
| `GET /api/get` | 200 | oui (1er essai) |
| `GET /api/get-cached` | 404 | non |
| `GET /api/get/{id}` | 200 | non |
| `GET /api/search (track_name, artist_name)` | 200 | oui (si /get ne trouve rien) |
| `GET /api/search (q)` | 200 | non |

## `GET /api/get`

- Rôle : Correspondance exacte : titre, artiste, album et durée (± 2 s).
- Requête : `https://lrclib.net/api/get?track_name=Hello&artist_name=Adele&album_name=25&duration=295`
- Code HTTP : 200
- Champs renvoyés (exemple, textes coupés à 70 caractères) :
  - `id` : 197097
  - `name` : "Hello"
  - `trackName` : "Hello"
  - `artistName` : "Adele"
  - `albumName` : "25"
  - `duration` : 296.0
  - `instrumental` : false
  - `hasWordSync` : true
  - `plainLyrics` : "Hello, it's me \nI was wondering if after all these years you'd like 
  - `syncedLyrics` : "[00:06.04]Hello, it's me \n[00:11.70]I was wondering if after all the
  - `lyricsfile` : "version: \"1.0\"\nmetadata:\n  title: Hello\n  artist: Adele\n  album

## `GET /api/get-cached`

- Rôle : Comme /get, mais seulement dans la base de LRCLIB (sans chercher ailleurs).
- Requête : `https://lrclib.net/api/get-cached?track_name=Hello&artist_name=Adele&album_name=25&duration=295`
- Code HTTP : 404
- Aucune donnée renvoyée.

## `GET /api/get/{id}`

- Rôle : Un morceau par son identifiant LRCLIB (il faut déjà le connaître).
- Requête : `https://lrclib.net/api/get/197097`
- Code HTTP : 200
- Champs renvoyés (exemple, textes coupés à 70 caractères) :
  - `id` : 197097
  - `name` : "Hello"
  - `trackName` : "Hello"
  - `artistName` : "Adele"
  - `albumName` : "25"
  - `duration` : 296.0
  - `instrumental` : false
  - `hasWordSync` : true
  - `plainLyrics` : "Hello, it's me \nI was wondering if after all these years you'd like 
  - `syncedLyrics` : "[00:06.04]Hello, it's me \n[00:11.70]I was wondering if after all the
  - `lyricsfile` : "version: \"1.0\"\nmetadata:\n  title: Hello\n  artist: Adele\n  album

## `GET /api/search (track_name, artist_name)`

- Rôle : Recherche par titre et artiste : plusieurs résultats, la collecte garde la durée la plus proche (± 2 s).
- Requête : `https://lrclib.net/api/search?track_name=Hello&artist_name=Adele`
- Code HTTP : 200
- Nombre de résultats : 20
- Champs renvoyés (exemple, textes coupés à 70 caractères) :
  - `[].id` : 7136713
  - `[].name` : "Hello"
  - `[].trackName` : "Hello"
  - `[].artistName` : "Adele, Adele"
  - `[].albumName` : "Hello"
  - `[].duration` : 296.0
  - `[].instrumental` : false
  - `[].hasWordSync` : true
  - `[].plainLyrics` : "Hello, it's me\nI was wondering if after all these years you'd like t
  - `[].syncedLyrics` : "[00:05.84] Hello, it's me\n[00:11.40] I was wondering if after all th
  - `[].lyricsfile` : "version: '1.0'\nmetadata:\n  title: Hello\n  artist: Adele, Adele\n  

## `GET /api/search (q)`

- Rôle : Recherche libre dans le titre, l'artiste et l'album.
- Requête : `https://lrclib.net/api/search?q=Adele+Hello`
- Code HTTP : 200
- Nombre de résultats : 20
- Champs renvoyés (exemple, textes coupés à 70 caractères) :
  - `[].id` : 35538591
  - `[].name` : "hello   adele"
  - `[].trackName` : "hello   adele"
  - `[].artistName` : "adele"
  - `[].albumName` : "adele 25"
  - `[].duration` : 295.0
  - `[].instrumental` : false
  - `[].hasWordSync` : true
  - `[].plainLyrics` : "Hello, it's me\nI was wondering if after all these years you'd like t
  - `[].syncedLyrics` : "[00:06.21] Hello, it's me\n[00:11.89] I was wondering if after all th
  - `[].lyricsfile` : "version: '1.0'\nmetadata:\n  title: hello   adele\n  artist: adele\n 
