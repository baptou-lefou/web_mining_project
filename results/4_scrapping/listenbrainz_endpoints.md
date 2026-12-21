# Endpoints ListenBrainz (et recherche MusicBrainz) testés

`{LABS}` = https://labs.api.listenbrainz.org, `{MB}` = https://musicbrainz.org/ws/2.

Généré le 16/12/2026 par `src/scrapping/listenbrainz/explore_listenbrainz_endpoints.py`.

Seuls des endpoints publics, non liés à un utilisateur, sont testés. Aucune donnée d'utilisateur n'est gardée.

| Endpoint | Code sans jeton | Code avec jeton | Jeton requis | Utilisé dans la collecte |
|---|---|---|---|---|
| `POST /1/metadata/lookup/` | 401 | 200 | oui | oui |
| `GET /1/metadata/lookup/` | 200 | - | non | non |
| `GET /1/metadata/recording/` | 200 | - | non | oui |
| `GET /1/metadata/artist/` | 200 | - | non | oui |
| `GET /1/metadata/release_group/` | 200 | - | non | non |
| `POST /1/popularity/recording` | 200 | - | non | oui |
| `POST /1/popularity/artist` | 200 | - | non | oui |
| `POST /1/popularity/release-group` | 200 | - | non | non |
| `GET /1/popularity/top-recordings-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493` | 200 | - | non | oui |
| `GET /1/popularity/top-release-groups-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493` | 200 | - | non | non |
| `GET /1/stats/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493/listeners` | 200 | - | non | non |
| `GET /1/stats/release-group/0d8b973c-fcff-4830-b645-a877b8a9a08f/listeners` | 200 | - | non | non |
| `GET /1/stats/sitewide/artists` | 200 | - | non | non |
| `GET /1/stats/sitewide/recordings` | 200 | - | non | non |
| `GET /1/stats/sitewide/releases` | 200 | - | non | non |
| `GET /1/stats/sitewide/release-groups` | 200 | - | non | non |
| `GET /1/stats/sitewide/listening-activity` | 200 | - | non | non |
| `GET /1/stats/sitewide/artist-activity` | 200 | - | non | non |
| `GET /1/stats/sitewide/era-activity` | 200 | - | non | non |
| `GET /1/stats/sitewide/artist-map` | 200 | - | non | non |
| `GET /1/explore/fresh-releases/` | 200 | - | non | non |
| `GET /1/lb-radio/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493` | 200 | - | non | non |
| `GET {LABS}/similar-artists/json` | 200 | - | non | oui |
| `GET {MB}/artist/` | 200 | - | non | oui |

## `POST /1/metadata/lookup/`

- Requête : `https://api.listenbrainz.org/1/metadata/lookup/`, corps `{"recordings": [{"artist_name": "Adele", "recording_name": "Hello"}]}`
- Code HTTP sans jeton : 401, avec jeton : 200
- Champs renvoyés (exemple) :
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

## `GET /1/metadata/lookup/`

- Requête : `https://api.listenbrainz.org/1/metadata/lookup/?artist_name=Adele&recording_name=Hello`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `artist_credit_name` : "Adele"
  - `artist_mbids[]` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `recording_mbid` : "0a8e8d55-4b83-4f8a-9732-fbb5ded9f344"
  - `recording_name` : "Hello"
  - `release_mbid` : "2b4c1e9c-1904-4155-9df6-d1681ddef130"
  - `release_name` : "25"

## `GET /1/metadata/recording/`

- Requête : `https://api.listenbrainz.org/1/metadata/recording/?recording_mbids=12e2e456-5d1c-44e1-9eae-f745c2ce604a&inc=artist+tag+release`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `<mbid>.artist.artist_credit_id` : 1221180
  - `<mbid>.artist.artists[].area` : "United States"
  - `<mbid>.artist.artists[].artist_mbid` : "122d63fc-8671-43e4-9752-34e846d62a9c"
  - `<mbid>.artist.artists[].begin_year` : 1984
  - `<mbid>.artist.artists[].gender` : "Female"
  - `<mbid>.artist.artists[].join_phrase` : " feat. "
  - `<mbid>.artist.artists[].name` : "Katy Perry"
  - `<mbid>.artist.artists[].rels.free streaming` : "https://www.deezer.com/artist/144227"
  - `<mbid>.artist.artists[].rels.lyrics` : "https://www.musixmatch.com/artist/Katy-Perry"
  - `<mbid>.artist.artists[].rels.official homepage` : "https://www.katyperry.com/"
  - `<mbid>.artist.artists[].rels.purchase for download` : "https://www.qobuz.com/us-en/interpreter/katy-perry/67294"
  - `<mbid>.artist.artists[].rels.purchase for mail-order` : "https://www.cdjapan.co.jp/person/700304467"
  - `<mbid>.artist.artists[].rels.social network` : "https://www.tiktok.com/@katyperry"
  - `<mbid>.artist.artists[].rels.streaming` : "https://www.qobuz.com/us-en/interpreter/katy-perry/67294"
  - `<mbid>.artist.artists[].rels.wikidata` : "https://www.wikidata.org/wiki/Q42493"
  - `<mbid>.artist.artists[].rels.youtube` : "https://www.youtube.com/channel/UCYvmuw-JtVrTZQ-7Y4kd63Q"
  - `<mbid>.artist.artists[].type` : "Person"
  - `<mbid>.artist.name` : "Katy Perry feat. Juicy J"
  - `<mbid>.recording.first_release_date` : "2013-09-17"
  - `<mbid>.recording.isrcs[]` : "USUM71311296"
  - `<mbid>.recording.length` : 215613
  - `<mbid>.recording.name` : "Dark Horse"
  - `<mbid>.recording.rels[].artist_mbid` : "1c29b6ea-a5a5-487c-bd23-5ff7f0c80cf2"
  - `<mbid>.recording.rels[].artist_name` : "Dr. Luke"
  - `<mbid>.recording.rels[].type` : "instrument"

## `GET /1/metadata/artist/`

- Requête : `https://api.listenbrainz.org/1/metadata/artist/?artist_mbids=cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493&inc=tag`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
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

## `GET /1/metadata/release_group/`

- Requête : `https://api.listenbrainz.org/1/metadata/release_group/?release_group_mbids=0d8b973c-fcff-4830-b645-a877b8a9a08f&inc=tag`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `<mbid>.release_group.caa_id` : 11418683802
  - `<mbid>.release_group.caa_release_mbid` : "4e1ea22d-be8f-4cbc-9099-dd75919ebd32"
  - `<mbid>.release_group.date` : "2013-10-21"
  - `<mbid>.release_group.name` : "PRISM"
  - `<mbid>.release_group.rels[]` : liste vide
  - `<mbid>.release_group.type` : "Album"
  - `<mbid>.tag.artist[].artist_mbid` : "122d63fc-8671-43e4-9752-34e846d62a9c"
  - `<mbid>.tag.artist[].count` : 6
  - `<mbid>.tag.artist[].genre_mbid` : "797e2e85-5ffd-495c-a757-8b4079052f0e"
  - `<mbid>.tag.artist[].tag` : "pop rock"
  - `<mbid>.tag.release_group[].count` : 1
  - `<mbid>.tag.release_group[].genre_mbid` : "0e3fc579-2d24-4f20-9dae-736e1ec78798"
  - `<mbid>.tag.release_group[].tag` : "rock"

## `POST /1/popularity/recording`

- Requête : `https://api.listenbrainz.org/1/popularity/recording`, corps `{"recording_mbids": ["12e2e456-5d1c-44e1-9eae-f745c2ce604a"]}`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `[].recording_mbid` : "12e2e456-5d1c-44e1-9eae-f745c2ce604a"
  - `[].total_listen_count` : 45469
  - `[].total_user_count` : 5812

## `POST /1/popularity/artist`

- Requête : `https://api.listenbrainz.org/1/popularity/artist`, corps `{"artist_mbids": ["cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"]}`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].total_listen_count` : 28135271
  - `[].total_user_count` : 323790

## `POST /1/popularity/release-group`

- Requête : `https://api.listenbrainz.org/1/popularity/release-group`, corps `{"release_group_mbids": ["0d8b973c-fcff-4830-b645-a877b8a9a08f"]}`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `[].release_group_mbid` : "0d8b973c-fcff-4830-b645-a877b8a9a08f"
  - `[].total_listen_count` : 295091
  - `[].total_user_count` : 16605

## `GET /1/popularity/top-recordings-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493`

- Requête : `https://api.listenbrainz.org/1/popularity/top-recordings-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493`
- Code HTTP sans jeton : 200
- L'API renvoie tout le catalogue de l'artiste : la collecte ne garde que les 20 premiers éléments et les champs ci-dessous.
- Champs renvoyés (exemple) :
  - `[].recording_mbid` : "1a13c710-4b7e-4701-8968-cd61f2e58110"
  - `[].recording_name` : "Rolling in the Deep"
  - `[].release_name` : "21"
  - `[].length` : 228293
  - `[].total_listen_count` : 4025593
  - `[].total_user_count` : 233462

## `GET /1/popularity/top-release-groups-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493`

- Requête : `https://api.listenbrainz.org/1/popularity/top-release-groups-for-artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `[].artist.artist_credit_id` : 497084
  - `[].artist.artists[].area` : "United Kingdom"
  - `[].artist.artists[].artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `[].artist.artists[].begin_year` : 1988
  - `[].artist.artists[].gender` : "Female"
  - `[].artist.artists[].join_phrase` : ""
  - `[].artist.artists[].name` : "Adele"
  - `[].artist.artists[].rels.free streaming` : "https://www.deezer.com/artist/75798"
  - `[].artist.artists[].rels.lyrics` : "https://genius.com/artists/Adele"
  - `[].artist.artists[].rels.official homepage` : "https://www.adele.com/"
  - `[].artist.artists[].rels.purchase for download` : "https://www.beatport.com/artist/adele/105417"
  - `[].artist.artists[].rels.social network` : "https://www.instagram.com/adele/"
  - `[].artist.artists[].rels.streaming` : "https://tidal.com/artist/3521920"
  - `[].artist.artists[].rels.wikidata` : "https://www.wikidata.org/wiki/Q23215"
  - `[].artist.artists[].rels.youtube` : "https://www.youtube.com/channel/UCsRM0YB_dabtEPGPTKo-gcw"
  - `[].artist.artists[].type` : "Person"
  - `[].artist.name` : "Adele"
  - `[].release.caa_id` : 3222560647
  - `[].release.caa_release_mbid` : "768bc7f7-6b91-4b57-8a7b-1508636719e6"
  - `[].release.date` : "2011-01-19"
  - `[].release.name` : "21"
  - `[].release.rels[]` : liste vide
  - `[].release.type` : "Album"
  - `[].release_color.blue` : 68
  - `[].release_color.green` : 67

## `GET /1/stats/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493/listeners`

- Requête : `https://api.listenbrainz.org/1/stats/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493/listeners`
- Code HTTP sans jeton : 200
- La liste `listeners` (pseudos d'utilisateurs) est retirée de la réponse dès sa réception : elle n'est jamais gardée.
- Champs renvoyés (exemple) :
  - `payload.artist_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `payload.artist_name` : "Adele"
  - `payload.from_ts` : 1009843200
  - `payload.last_updated` : 1792921650
  - `payload.range` : "all_time"
  - `payload.to_ts` : 1792889532
  - `payload.total_listen_count` : 1230162
  - `payload.total_user_count` : 24146

## `GET /1/stats/release-group/0d8b973c-fcff-4830-b645-a877b8a9a08f/listeners`

- Requête : `https://api.listenbrainz.org/1/stats/release-group/0d8b973c-fcff-4830-b645-a877b8a9a08f/listeners`
- Code HTTP sans jeton : 200
- La liste `listeners` (pseudos d'utilisateurs) est retirée de la réponse dès sa réception : elle n'est jamais gardée.
- Champs renvoyés (exemple) :
  - `payload.artist_mbids[]` : "122d63fc-8671-43e4-9752-34e846d62a9c"
  - `payload.artist_name` : "Katy Perry"
  - `payload.caa_id` : 11418683802
  - `payload.caa_release_mbid` : "4e1ea22d-be8f-4cbc-9099-dd75919ebd32"
  - `payload.from_ts` : 1009843200
  - `payload.last_updated` : 1792921932
  - `payload.range` : "all_time"
  - `payload.release_group_mbid` : "0d8b973c-fcff-4830-b645-a877b8a9a08f"
  - `payload.release_group_name` : "PRISM"
  - `payload.to_ts` : 1792889532
  - `payload.total_listen_count` : 263621
  - `payload.total_user_count` : 11964

## `GET /1/stats/sitewide/artists`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/artists?range=month&count=5`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.artists[].artist_mbid` : "0d79fe8e-ba27-4859-bb8c-2f255f346853"
  - `payload.artists[].artist_name` : "BTS"
  - `payload.artists[].listen_count` : 721711
  - `payload.count` : 5
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797400711
  - `payload.offset` : 0
  - `payload.range` : "month"
  - `payload.to_ts` : 1796083200
  - `payload.total_artist_count` : 1844413

## `GET /1/stats/sitewide/recordings`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/recordings?range=month&count=5`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.count` : 5
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797401217
  - `payload.offset` : 0
  - `payload.range` : "month"
  - `payload.recordings[].artist_mbids[]` : "0d79fe8e-ba27-4859-bb8c-2f255f346853"
  - `payload.recordings[].artist_name` : "BTS"
  - `payload.recordings[].caa_id` : 44649457301
  - `payload.recordings[].caa_release_mbid` : "9643849e-1d87-49eb-bbf0-53336942d1b5"
  - `payload.recordings[].listen_count` : 259576
  - `payload.recordings[].recording_mbid` : "6f33dc05-cdc0-4a2f-8039-e8fed082eec6"
  - `payload.recordings[].release_mbid` : "bfa4553e-fa39-44b2-b17e-14f2875d352f"
  - `payload.recordings[].release_name` : "ARIRANG"
  - `payload.recordings[].track_name` : "SWIM"
  - `payload.to_ts` : 1796083200
  - `payload.total_recording_count` : 9364567

## `GET /1/stats/sitewide/releases`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/releases?range=month&count=5`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.count` : 5
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797400841
  - `payload.offset` : 0
  - `payload.range` : "month"
  - `payload.releases[].artist_mbids[]` : "0d79fe8e-ba27-4859-bb8c-2f255f346853"
  - `payload.releases[].artist_name` : "BTS"
  - `payload.releases[].caa_id` : 44649429843
  - `payload.releases[].caa_release_mbid` : "2f9b427d-cc6e-4465-9f70-9d2109381db0"
  - `payload.releases[].listen_count` : 330343
  - `payload.releases[].release_mbid` : "bfa4553e-fa39-44b2-b17e-14f2875d352f"
  - `payload.releases[].release_name` : "ARIRANG"
  - `payload.to_ts` : 1796083200
  - `payload.total_release_count` : 3693526

## `GET /1/stats/sitewide/release-groups`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/release-groups?range=month&count=5`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.count` : 5
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797401387
  - `payload.offset` : 0
  - `payload.range` : "month"
  - `payload.release_groups[].artist_mbids[]` : "0d79fe8e-ba27-4859-bb8c-2f255f346853"
  - `payload.release_groups[].artist_name` : "BTS"
  - `payload.release_groups[].caa_id` : 44649429843
  - `payload.release_groups[].caa_release_mbid` : "2f9b427d-cc6e-4465-9f70-9d2109381db0"
  - `payload.release_groups[].listen_count` : 335447
  - `payload.release_groups[].release_group_mbid` : "21159e3f-172e-43f6-aa7d-8e06a81fea49"
  - `payload.release_groups[].release_group_name` : "ARIRANG"
  - `payload.to_ts` : 1796083200
  - `payload.total_release_group_count` : 3585241

## `GET /1/stats/sitewide/listening-activity`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/listening-activity?range=month`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.from_ts` : 1790812800
  - `payload.last_updated` : 1797401464
  - `payload.listening_activity[].from_ts` : 1790812800
  - `payload.listening_activity[].listen_count` : 1653455
  - `payload.listening_activity[].time_range` : "01 October 2026"
  - `payload.listening_activity[].to_ts` : 1790899199
  - `payload.range` : "month"
  - `payload.to_ts` : 1796083200

## `GET /1/stats/sitewide/artist-activity`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/artist-activity?range=month`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.artist_activity[].albums[].listen_count` : 668571
  - `payload.artist_activity[].albums[].name` : "ARIRANG"
  - `payload.artist_activity[].albums[].release_group_mbid` : "21159e3f-172e-43f6-aa7d-8e06a81fea49"
  - `payload.artist_activity[].artist_mbid` : null
  - `payload.artist_activity[].listen_count` : 1769204
  - `payload.artist_activity[].name` : "BTS"
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797401387
  - `payload.range` : "month"
  - `payload.to_ts` : 1796083200

## `GET /1/stats/sitewide/era-activity`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/era-activity?range=month`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.era_activity[].listen_count` : 2
  - `payload.era_activity[].year` : 1884
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797401518
  - `payload.range` : "month"
  - `payload.to_ts` : 1796083200

## `GET /1/stats/sitewide/artist-map`

- Requête : `https://api.listenbrainz.org/1/stats/sitewide/artist-map?range=month`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.artist_map[].artist_count` : 530
  - `payload.artist_map[].artists[].artist_mbid` : "f59c5520-5f46-4d2c-b2c4-822eabf53419"
  - `payload.artist_map[].artists[].artist_name` : "Linkin Park"
  - `payload.artist_map[].artists[].listen_count` : 172862
  - `payload.artist_map[].country` : "USA"
  - `payload.artist_map[].listen_count` : 9318306
  - `payload.from_ts` : 1793491200
  - `payload.last_updated` : 1797400712
  - `payload.range` : "month"
  - `payload.to_ts` : 1796083200

## `GET /1/explore/fresh-releases/`

- Requête : `https://api.listenbrainz.org/1/explore/fresh-releases/?days=3`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `payload.releases[].artist_credit_name` : "Acidgvrl"
  - `payload.releases[].artist_mbids[]` : "264ab4d8-9b83-4c37-8c2a-a3fcdc11e6f0"
  - `payload.releases[].caa_id` : 46940600645
  - `payload.releases[].caa_release_mbid` : "abe25eb9-90a2-479b-8b2f-f5b98ed56316"
  - `payload.releases[].listen_count` : 0
  - `payload.releases[].release_date` : "2026-12-13"
  - `payload.releases[].release_group_mbid` : "f0dde26e-0bea-4443-87c6-ae8ada535d21"
  - `payload.releases[].release_group_primary_type` : "Single"
  - `payload.releases[].release_mbid` : "abe25eb9-90a2-479b-8b2f-f5b98ed56316"
  - `payload.releases[].release_name` : "Abusive"
  - `payload.releases[].release_tags[]` : "acidgvrl"
  - `payload.total_count` : 306

## `GET /1/lb-radio/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493`

- Requête : `https://api.listenbrainz.org/1/lb-radio/artist/cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493?mode=easy&max_similar_artists=20&max_recordings_per_artist=5&pop_begin=0&pop_end=100`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `<mbid>[].recording_mbid` : "9c825b7d-138e-4928-b061-ea55db1f9b7b"
  - `<mbid>[].similar_artist_mbid` : "012151a8-0f9a-44c9-997f-ebd68b5389f9"
  - `<mbid>[].similar_artist_name` : "Imagine Dragons"
  - `<mbid>[].total_listen_count` : 8111

## `GET {LABS}/similar-artists/json`

- Requête : `https://labs.api.listenbrainz.org/similar-artists/json?artist_mbids=cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493&algorithm=session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30`
- Code HTTP sans jeton : 200
- Champs renvoyés (exemple) :
  - `[].artist_mbid` : "cc197bad-dc9c-440d-a5b5-d52ba2e14234"
  - `[].name` : "Coldplay"
  - `[].comment` : ""
  - `[].type` : "Group"
  - `[].gender` : null
  - `[].score` : 5932
  - `[].reference_mbid` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"

## `GET {MB}/artist/`

- Requête : `https://musicbrainz.org/ws/2/artist/?query=artist%3A%22Adele%22&fmt=json&limit=10`
- Code HTTP sans jeton : 200
- API MusicBrainz (même organisation que ListenBrainz), au plus 1 requête / s ; elle répond souvent 503 (« serveur occupé ») : la collecte attend puis réessaie.
- Champs renvoyés (exemple) :
  - `created` : "2026-12-16T07:51:41.681Z"
  - `count` : 151
  - `offset` : 0
  - `artists[].id` : "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"
  - `artists[].type` : "Person"
  - `artists[].type-id` : "b6e035f4-3ce9-331c-97df-83397230b0df"
  - `artists[].score` : 100
  - `artists[].gender-id` : "93452b5a-a947-30c8-934f-6a4056b151c2"
  - `artists[].name` : "Adele"
  - `artists[].sort-name` : "Adele"
  - `artists[].gender` : "female"
  - `artists[].country` : "GB"
  - `artists[].area.id` : "8a754a16-0027-3a29-b6d7-2b40ea0481ed"
  - `artists[].area.type` : "Country"
  - `artists[].area.type-id` : "06dd0ae4-8c74-30bb-b43d-95dcedf961de"
  - `artists[].area.name` : "United Kingdom"
  - `artists[].area.sort-name` : "United Kingdom"
  - `artists[].area.life-span.ended` : null
  - `artists[].begin-area.id` : "e944407f-dc30-419d-81f7-a991d92a56ef"
  - `artists[].begin-area.type` : "City"
  - `artists[].begin-area.type-id` : "6fd8f29a-3d0a-32fc-980d-ea697b69da78"
  - `artists[].begin-area.name` : "Tottenham"
  - `artists[].begin-area.sort-name` : "Tottenham"
  - `artists[].begin-area.life-span.ended` : null
  - `artists[].disambiguation` : "UK soul/jazz singer"
