"""Trois petites fonctions partagées par les scripts de scraping."""
import time

import pandas as pd
import requests

HEADERS = {"User-Agent": "WebMiningStudentBot/3.0"}   # le nom sous lequel on se présente aux sites
BUSY = (429, 500, 502, 503, 504)                      # 429 = trop de requêtes, 5xx = site en panne


def ask(method, url, token=None, **options):
    """Envoie une requête et renvoie la réponse. Si le site est occupé, attend et recommence."""
    headers = HEADERS if token is None else {**HEADERS, "Authorization": f"Token {token}"}
    for attempt in range(1, 11):
        try:
            response = requests.request(method, url, headers=headers, timeout=60, **options)
        except requests.RequestException:   # coupure d'Internet : on attend, puis on recommence
            time.sleep(10 * attempt)
            continue
        if response.status_code not in BUSY:
            response.raise_for_status()   # arrête le script si le site refuse la requête
            return response
        time.sleep(10 * attempt)
    raise SystemExit(f"Le site ne répond plus : {url}. Relance le script plus tard, il reprendra où il en était.")


def ask_json(method, url, token=None, **options):
    """Comme ask(), pour une réponse en JSON. Il arrive qu'un site réponde vide : on redemande."""
    for attempt in range(1, 11):
        try:
            return ask(method, url, token, **options).json()
        except requests.JSONDecodeError:
            time.sleep(5 * attempt)
    raise SystemExit(f"Le site répond vide : {url}. Relance le script plus tard, il reprendra où il en était.")


def add_rows(path, rows):
    """Ajoute des lignes à la fin d'un fichier CSV, et le crée s'il n'existe pas encore."""
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
