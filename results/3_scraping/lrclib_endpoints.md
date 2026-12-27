# Endpoints LRCLIB utilisés

Un endpoint est une adresse de l'API à laquelle on pose un type de question. Ce fichier décrit les 2 que la collecte utilise (`src/p3_scraping/lrclib.py`), avec un exemple réel : « Hello » d'Adele, demandé le 26/12/2026.

Adresse de l'API : https://lrclib.net/api. Elle ne demande pas de jeton.

| Endpoint | Rôle | Quand |
|---|---|---|
| `GET /api/get` | Recherche exacte | 1er essai |
| `GET /api/search` | Recherche par titre et artiste | 2e essai, si le premier ne trouve rien |

## `GET /api/get`

- **À quoi il sert** : Recherche exacte : titre, artiste, album et durée (± 2 s).
- **Ce qu'on garde** : `plainLyrics` (paroles), `syncedLyrics` (paroles avec le moment de chaque ligne) et `instrumental`
- **Exemple de requête** : `https://lrclib.net/api/get?track_name=Hello&artist_name=Adele&album_name=25&duration=295`
- **Réponse** (textes coupés à 70 caractères) :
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

## `GET /api/search`

- **À quoi il sert** : Recherche par titre et artiste. Elle donne plusieurs résultats : on garde celui dont la durée est la plus proche (± 2 s).
- **Ce qu'on garde** : les mêmes informations
- **Exemple de requête** : `https://lrclib.net/api/search?track_name=Hello&artist_name=Adele`
- **Nombre de résultats** : 20
- **Réponse** (textes coupés à 70 caractères) :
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
