"""Test des endpoints de lecture de LRCLIB : ce que chacun renvoie vraiment et son code HTTP.

Lancement : uv run python scripts/explore_lrclib_endpoints.py
Besoin : api_keys.txt à la racine, avec LRCLIB_APP_ID et LRCLIB_CONTACT.
Sortie : results/3_scraping/lrclib_endpoints.md (réécrit à chaque lancement).

Exemple : Adele - Hello (album 25, 295 s). LRCLIB n'a pas de jeton ni de données d'utilisateurs.
Les endpoints d'écriture (POST /api/request-challenge et /api/publish, pour publier des paroles)
ne sont pas testés.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# On réutilise la session de la collecte (en-têtes Lrclib-App-Id et User-Agent)
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))  # dossier src/
from p3_scraping.lrclib import config, make_session

# Accents corrects dans la console Windows
sys.stdout.reconfigure(encoding="utf-8")

API = config.LRCLIB_API
HELLO = {"track_name": "Hello", "artist_name": "Adele", "album_name": "25", "duration": 295}


def example_fields(data, path="", out=None):
    """Liste des (chemin du champ, exemple de valeur) d'une réponse JSON (1er élément des listes)."""
    out = [] if out is None else out
    if isinstance(data, dict):
        for k, v in data.items():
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
    """Appelle chaque endpoint de lecture une fois et écrit le .md."""
    session = make_session()
    found_id = None
    summary, details = [], []
    # (nom, paramètres, utilisé dans la collecte ?, rôle)
    endpoints = [
        ("get", HELLO, "oui (1er essai)", "Correspondance exacte : titre, artiste, album et durée (± 2 s)."),
        ("get-cached", HELLO, "non", "Comme /get, mais seulement dans la base de LRCLIB (sans chercher ailleurs)."),
        ("get/{id}", None, "non", "Un morceau par son identifiant LRCLIB (il faut déjà le connaître)."),
        ("search", {"track_name": "Hello", "artist_name": "Adele"}, "oui (si /get ne trouve rien)",
         "Recherche par titre et artiste : plusieurs résultats, la collecte garde la durée la plus proche (± 2 s)."),
        ("search", {"q": "Adele Hello"}, "non", "Recherche libre dans le titre, l'artiste et l'album."),
    ]
    for name, params, used, role in endpoints:
        path = f"get/{found_id}" if name == "get/{id}" else name
        r = session.get(f"{API}/{path}", params=params, timeout=20)
        try:
            data = r.json()
        except ValueError:
            data = None
        if name == "get" and isinstance(data, dict):
            found_id = data.get("id")  # sert à tester /get/{id}
        shown = f"/api/{name}" + (f" ({', '.join(params)})" if name == "search" else "")
        summary.append(f"| `GET {shown}` | {r.status_code} | {used} |")
        details.append(f"\n## `GET {shown}`\n")
        details.append(f"- Rôle : {role}")
        details.append(f"- Requête : `{r.url}`")
        details.append(f"- Code HTTP : {r.status_code}")
        if isinstance(data, list):
            details.append(f"- Nombre de résultats : {len(data)}")
        fields = example_fields(data)[:25] if data else []
        details.append("- Champs renvoyés (exemple, textes coupés à 70 caractères) :" if fields else "- Aucune donnée renvoyée.")
        details += [f"  - `{field}` : {value}" for field, value in fields]
        time.sleep(0.4)  # même rythme que la collecte

    lines = ["# Endpoints LRCLIB testés", "",
             f"API : {API}. Généré le {datetime.now():%d/%m/%Y} par "
             "`scripts/explore_lrclib_endpoints.py`.", "",
             "LRCLIB ne demande pas de jeton : la collecte envoie seulement les en-têtes `Lrclib-App-Id` et "
             "`User-Agent` (avec une adresse de contact). Les endpoints d'écriture (`POST /api/request-challenge`, "
             "`POST /api/publish`) ne sont pas testés.", "",
             "| Endpoint | Code HTTP | Utilisé dans la collecte |", "|---|---|---|", *summary, *details, ""]
    config.LRCLIB_ENDPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.LRCLIB_ENDPOINTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"{config.LRCLIB_ENDPOINTS_PATH.relative_to(config.ROOT)} écrit")


if __name__ == "__main__":
    explore_endpoints()
