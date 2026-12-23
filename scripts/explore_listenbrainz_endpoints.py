"""Test des endpoints publics de ListenBrainz (et de la recherche MusicBrainz) : ce que chacun
renvoie vraiment, son code HTTP et s'il faut un jeton.

Lancement : uv run python scripts/explore_listenbrainz_endpoints.py
Besoin : api_keys.txt à la racine, avec LISTENBRAINZ_TOKEN (pour réessayer avec le jeton).
Sortie : results/3_scraping/listenbrainz_endpoints.md (réécrit à chaque lancement).

Seuls des endpoints publics, non liés à un utilisateur, sont testés, avec un exemple (Adele).
Les pseudos et listes d'auditeurs sont retirés des réponses (par call_api) et jamais décrits.
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

# On réutilise les adresses, les paramètres et les fonctions de requête de la collecte
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))  # dossier src/
from p3_scraping.listenbrainz import (API, LABS, LABS_ALGORITHM, MB, PRIVATE_KEYS, RECORDING_INC, TOP_N,
                                     call_api, config, setup, url_of)

ADELE = "cc2c9c3c-b7bc-4b8b-84d8-4fbd8779e493"         # artiste
HELLO = "12e2e456-5d1c-44e1-9eae-f745c2ce604a"         # morceau (Adele - Hello)
ALBUM_25 = "0d8b973c-fcff-4830-b645-a877b8a9a08f"      # groupe de sorties (Adele - 25)
STATS = {"range": "month", "count": 5}
RADIO_PARAMS = {"mode": "easy", "max_similar_artists": 20, "max_recordings_per_artist": 5, "pop_begin": 0, "pop_end": 100}

# (méthode, adresse, paramètres GET, corps POST, utilisé dans la collecte ?)
ENDPOINTS = [
    ("POST", f"{API}/metadata/lookup/", None, {"recordings": [{"artist_name": "Adele", "recording_name": "Hello"}]}, "oui"),
    ("GET", f"{API}/metadata/lookup/", {"artist_name": "Adele", "recording_name": "Hello"}, None, "non"),
    ("GET", f"{API}/metadata/recording/", {"recording_mbids": HELLO, "inc": RECORDING_INC}, None, "oui"),
    ("GET", f"{API}/metadata/artist/", {"artist_mbids": ADELE, "inc": "tag"}, None, "oui"),
    ("GET", f"{API}/metadata/release_group/", {"release_group_mbids": ALBUM_25, "inc": "tag"}, None, "non"),
    ("POST", f"{API}/popularity/recording", None, {"recording_mbids": [HELLO]}, "oui"),
    ("POST", f"{API}/popularity/artist", None, {"artist_mbids": [ADELE]}, "oui"),
    ("POST", f"{API}/popularity/release-group", None, {"release_group_mbids": [ALBUM_25]}, "non"),
    ("GET", f"{API}/popularity/top-recordings-for-artist/{ADELE}", None, None, "oui"),
    ("GET", f"{API}/popularity/top-release-groups-for-artist/{ADELE}", None, None, "non"),
    ("GET", f"{API}/stats/artist/{ADELE}/listeners", None, None, "non"),
    ("GET", f"{API}/stats/release-group/{ALBUM_25}/listeners", None, None, "non"),
    ("GET", f"{API}/stats/sitewide/artists", STATS, None, "non"),
    ("GET", f"{API}/stats/sitewide/recordings", STATS, None, "non"),
    ("GET", f"{API}/stats/sitewide/releases", STATS, None, "non"),
    ("GET", f"{API}/stats/sitewide/release-groups", STATS, None, "non"),
    ("GET", f"{API}/stats/sitewide/listening-activity", {"range": "month"}, None, "non"),
    ("GET", f"{API}/stats/sitewide/artist-activity", {"range": "month"}, None, "non"),
    ("GET", f"{API}/stats/sitewide/era-activity", {"range": "month"}, None, "non"),
    ("GET", f"{API}/stats/sitewide/artist-map", {"range": "month"}, None, "non"),
    ("GET", f"{API}/explore/fresh-releases/", {"days": 3}, None, "non"),
    ("GET", f"{API}/lb-radio/artist/{ADELE}", RADIO_PARAMS, None, "non"),
    ("GET", f"{LABS}/similar-artists/json", {"artist_mbids": ADELE, "algorithm": LABS_ALGORITHM}, None, "oui"),
    ("GET", f"{MB}/artist/", {"query": 'artist:"Adele"', "fmt": "json", "limit": 10}, None, "oui"),
]


def example_fields(data, path="", out=None):
    """Liste des (chemin du champ, exemple de valeur) d'une réponse JSON.
    On ne décrit que le 1er élément des listes et le 1er MBID des dictionnaires indexés par MBID."""
    out = [] if out is None else out
    if isinstance(data, dict):
        items = list(data.items())
        if items and all(re.fullmatch(r"[0-9a-f-]{36}", k) for k, _ in items):
            items = [("<mbid>", items[0][1])]  # dictionnaire {mbid: ...} : un seul exemple
        for k, v in items:
            if k not in PRIVATE_KEYS:
                example_fields(v, f"{path}.{k}" if path else k, out)
    elif isinstance(data, list):
        if data:
            example_fields(data[0], f"{path}[]", out)
        else:
            out.append((f"{path}[]", "liste vide"))
    else:
        out.append((path, json.dumps(data, ensure_ascii=False)[:70]))
    return out


def explore_endpoints():
    """Teste chaque endpoint, d'abord sans jeton puis avec si l'API le demande, et écrit le .md."""
    setup()
    summary, details = [], []
    for method, url, params, body, used in tqdm(ENDPOINTS, desc="Endpoints", unit="endpoint"):
        status, data, _ = call_api(method, url, params, body, auth=False)
        status_token = ""
        if status in (401, 403):  # on réessaie avec le jeton
            status_token, data, _ = call_api(method, url, params, body, auth=True)
        needs_token = "oui" if status in (401, 403) else "non"
        name = f"{method} {url.replace(API, '/1').replace(LABS, '{LABS}').replace(MB, '{MB}')}"
        summary.append(f"| `{name}` | {status} | {status_token or '-'} | {needs_token} | {used} |")

        fields = example_fields(data)[:25] if data else []
        details.append(f"\n## `{name}`\n")
        details.append(f"- Requête : `{url_of(url, params) if params else url}`" + (f", corps `{json.dumps(body)}`" if body else ""))
        details.append(f"- Code HTTP sans jeton : {status}" + (f", avec jeton : {status_token}" if status_token else ""))
        if "/listeners" in url:
            details.append("- La liste `listeners` (pseudos d'utilisateurs) est retirée de la réponse dès sa "
                           "réception : elle n'est jamais gardée.")
        if "/top-recordings-for-artist/" in url:
            details.append(f"- L'API renvoie tout le catalogue de l'artiste : la collecte ne garde que les {TOP_N} "
                           "premiers éléments et les champs ci-dessous.")
        if url.startswith(MB):
            details.append("- API MusicBrainz (même organisation que ListenBrainz), au plus 1 requête / s ; "
                           "elle répond souvent 503 (« serveur occupé ») : la collecte attend puis réessaie.")
        details.append("- Champs renvoyés (exemple) :" if fields else "- Aucune donnée renvoyée.")
        details += [f"  - `{path}` : {value}" for path, value in fields]

    lines = ["# Endpoints ListenBrainz (et recherche MusicBrainz) testés", "",
             f"`{{LABS}}` = {LABS}, `{{MB}}` = {MB}.", "",
             f"Généré le {datetime.now():%d/%m/%Y} par `scripts/explore_listenbrainz_endpoints.py`.", "",
             "Seuls des endpoints publics, non liés à un utilisateur, sont testés. "
             "Aucune donnée d'utilisateur n'est gardée.", "",
             "| Endpoint | Code sans jeton | Code avec jeton | Jeton requis | Utilisé dans la collecte |",
             "|---|---|---|---|---|", *summary, *details, ""]
    config.LISTENBRAINZ_ENDPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.LISTENBRAINZ_ENDPOINTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"{config.LISTENBRAINZ_ENDPOINTS_PATH.relative_to(config.ROOT)} écrit")


if __name__ == "__main__":
    explore_endpoints()
