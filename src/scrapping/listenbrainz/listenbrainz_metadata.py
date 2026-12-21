"""Scraping ListenBrainz : identifiants MusicBrainz, métadonnées, popularité et relations entre artistes.

Lancement : uv run python src/scrapping/listenbrainz/listenbrainz_metadata.py
Besoins :
  - la table nettoyée data/2_clean_data/clean_dataset_spotify.csv (lancer d'abord p2_clean.py) ;
  - le fichier api_keys.txt à la racine, avec LISTENBRAINZ_TOKEN (jeton gratuit sur
    https://listenbrainz.org/settings/) et LRCLIB_CONTACT (adresse mise dans le User-Agent).

Le test des endpoints (ce que renvoie chacun, jeton requis ou non) est dans un script à part :
explore_listenbrainz_endpoints.py -> results/4_scrapping/listenbrainz_endpoints.md.

Étapes :
  1. Morceaux, par lots de TRACK_LOT : titre + artiste principal -> MBID du morceau (POST /metadata/lookup/).
     Le MBID n'est accepté que si le titre, l'artiste ET la durée (± 5 s) correspondent.
     Pour les morceaux retenus : métadonnées (/metadata/recording) et popularité (/popularity/recording).
  2. Noms d'artistes : chaque nom de la colonne artists reçoit un MBID, d'abord grâce à un morceau
     retenu (le nom figure dans son crédit), sinon par une recherche MusicBrainz par nom seul,
     SAVE_EVERY noms par requête (homonymes possibles : notés dans artist_name_matches.csv).
  3. Artistes (ceux de l'étape 2 et ceux crédités sur les morceaux retenus), par lots de SAVE_EVERY :
     - métadonnées, tags, liens (/metadata/artist) et popularité (/popularity/artist), par lots ;
     - relations entre artistes, sans jamais mélanger les sources : similarité algorithmique
       (co-écoute des utilisateurs) de l'API labs (avec score), et crédits documentés sur les
       morceaux (rôles et co-crédits). La similarité n'est ni une collaboration ni une influence ;
     - morceaux les plus écoutés de l'artiste (les TOP_N premiers).
     Non collectés, pour gagner du temps (une requête par artiste chacun) : /stats/artist/{mbid}/listeners,
     qui redonne presque les mêmes totaux que /popularity/artist, le top des albums, et lb-radio
     (2e liste d'artistes similaires, sans score, dont 81 % des couples sont déjà dans labs).
     Liste et choix de tous les appels : results/4_scrapping/README.md.

Aucune donnée sur les utilisateurs de ListenBrainz n'est collectée : les pseudos et les listes
d'auditeurs sont retirés de chaque réponse dès sa réception.

Le jeton est envoyé à chaque requête vers api.listenbrainz.org (certains endpoints l'exigent
selon les jours, pour freiner les robots) ; jamais à MusicBrainz ni à l'API labs.

Politesse envers l'API : une requête à la fois. On respecte les en-têtes X-RateLimit-* :
si X-RateLimit-Remaining vaut 0, on attend X-RateLimit-Reset-In secondes. Sur un 429, on attend
puis on réessaie ; sur une erreur 5xx ou un timeout, 3 nouvelles tentatives avec un délai croissant.
MusicBrainz : au plus une requête par seconde ; un 503 (« serveur occupé ») est attendu puis retenté.

Reprise (comme pour LRCLIB) : les fichiers CSV sont complétés au fur et à mesure, après chaque lot
de morceaux et tous les SAVE_EVERY noms ou artistes. À la relance, ce qui est déjà dans
recordings.csv, artist_name_matches.csv et artists.csv est sauté. Un élément dont une requête a
échoué n'est pas écrit : il sera retenté à la relance. Pour tout recommencer, supprimer le dossier.

Sorties (data/3_scraped_data/listenbrainz/), une ligne par :
  - recordings.csv : morceau du dataset (statut de la recherche, MBID, date de sortie, popularité ;
    pour un morceau refusé, ce que l'API avait proposé) ;
  - tags.csv : tag d'un morceau, de son album ou d'un artiste (colonne level) ;
  - credits.csv : rôle d'un artiste sur un morceau retenu (vocal, instrument…) ;
  - artist_name_matches.csv : nom d'artiste Spotify (et son MBID) ;
  - artists.csv : artiste (fiche et popularité) ;
  - artist_external_links.csv : lien d'un artiste (Wikidata, site officiel…) ;
  - artist_relationships.csv : couple d'artistes (similarité labs ou crédit) ;
  - artist_top_recordings.csv : morceau du top TOP_N d'un artiste ;
  - scraping_log.csv : requête envoyée (adresse, code HTTP, date).
Seules les colonnes utiles au modèle, au graphe ou à la vérification sont gardées. collected_at date
chaque valeur (les écoutes augmentent chaque jour) ; l'adresse de chaque requête est dans scraping_log.csv.
À la fin, chaque fichier est copié en .parquet dans le sous-dossier parquet/ : c'est cette copie qu'il
faut relire pour l'analyse (plus petite et plus rapide). Les CSV servent à la reprise.
Une valeur absente reste vide : rien n'est inventé.
"""
import json
import random
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
from dotenv import dotenv_values
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[2]))  # dossier src/, pour importer outils
from outils import config  # noqa: E402

# Accents corrects dans la console Windows (messages et erreurs)
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

API = config.LISTENBRAINZ_API
LABS = config.LISTENBRAINZ_LABS_API
MB = config.MUSICBRAINZ_API
OUT = config.LISTENBRAINZ_DIR

N_TRACKS = None               # None = tous les morceaux ; un nombre (ex. 200) pour un test rapide
TRACK_LOT = 50                # morceaux par lot : 3 requêtes (environ 1 s), lot enregistré dès qu'il est fini
SAVE_EVERY = 10               # noms et artistes : enregistrés tous les 10 (un arrêt en fait perdre 9 au plus)
MIN_INTERVAL_S = 0.2          # pause minimale entre deux requêtes
MB_MIN_INTERVAL_S = 1.1       # MusicBrainz : au plus une requête par seconde
TIMEOUT_S = 30                # délai maximum d'attente d'une réponse
MAX_RETRIES = 3               # nouvelles tentatives sur une erreur 5xx ou un timeout
MAX_RATE_LIMIT_WAITS = 10     # attentes maximum sur des 429 / 503 avant d'abandonner la requête
DURATION_TOLERANCE_MS = 5000  # écart de durée accepté entre Spotify et MusicBrainz (± 5 s)

# Similarité de l'API labs (expérimentale) : le nom de l'algorithme peut changer, il est gardé en colonne
LABS_ALGORITHM = "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
RECORDING_INC = "artist tag release"
TOP_N = 20                    # morceaux les plus écoutés gardés par artiste

# Clés JSON qui désignent des utilisateurs : jamais gardées ni décrites
PRIVATE_KEYS = {"listeners", "user_name", "user_id", "musicbrainz_id"}

# Colonnes de chaque fichier de sortie (le titre, l'artiste et la durée Spotify sont dans la table
# nettoyée : on les retrouve par track_id)
COLUMNS = {
    "recordings.csv": ["track_id", "match_status", "match_evidence", "recording_mbid", "artist_mbids",
                       "mb_artist_names", "first_release_date", "total_listen_count", "total_user_count",
                       "duration_diff_s",
                       # morceau refusé : ce que l'API proposait (pour vérifier à la main)
                       "proposed_recording_name", "proposed_artist_credit", "collected_at"],
    "tags.csv": ["level", "mbid", "track_id", "tag", "count", "genre_mbid", "collected_at"],
    "credits.csv": ["track_id", "recording_mbid", "artist_mbid", "artist_name", "type", "instrument", "collected_at"],
    "artist_name_matches.csv": ["spotify_artist_name", "artist_mbid", "match_method", "match_evidence",
                                "n_tracks_in_dataset", "collected_at"],
    "artists.csv": ["artist_mbid", "name", "type", "gender", "area", "begin_year", "end_year",
                    "total_listen_count", "total_user_count", "n_tracks_in_dataset", "collected_at"],
    "artist_external_links.csv": ["artist_mbid", "link_type", "url", "collected_at"],
    "artist_relationships.csv": ["artist_source_mbid", "artist_source_name", "artist_target_mbid",
                                 "artist_target_name", "relationship_type", "similarity_score", "algorithm",
                                 "source", "target_in_dataset", "collected_at",
                                 # en plus : morceau d'origine (pour les crédits)
                                 "recording_mbid", "track_id"],
    "artist_top_recordings.csv": ["artist_mbid", "rank", "recording_mbid", "total_listen_count", "in_dataset",
                                  "collected_at"],
}

session = None       # session HTTP (créée dans setup)
token = None         # jeton ListenBrainz
log_rows = []        # journal des requêtes envoyées (écrit dans scraping_log.csv)
last_request = 0.0   # heure de la dernière requête


# --- Requêtes ------------------------------------------------------------------------------
def setup():
    """Lit les clés et crée la session HTTP. S'arrête si le jeton manque."""
    global session, token
    keys = dotenv_values(config.API_KEYS_PATH)
    token = keys.get("LISTENBRAINZ_TOKEN")
    if not token:
        raise SystemExit(
            f"LISTENBRAINZ_TOKEN manquant dans {config.API_KEYS_PATH.name} (à la racine du projet).\n"
            "Crée un jeton gratuit sur https://listenbrainz.org/settings/ puis ajoute la ligne :\n"
            "LISTENBRAINZ_TOKEN=ton_jeton"
        )
    contact = keys.get("LRCLIB_CONTACT")
    session = requests.Session()
    session.headers["User-Agent"] = f"danceability-webmining/0.1 ({contact})" if contact else "danceability-webmining/0.1"
    OUT.mkdir(parents=True, exist_ok=True)


def call_api(method, url, params=None, body=None, auth=True):
    """Envoie une requête et la note dans le journal. Renvoie (code HTTP, données JSON, date)."""
    status, data, error = send(method, url, params, body, auth)
    data = shorten(url, remove_private(data))  # sans pseudos, et listes « top » réduites
    fetched_at = datetime.now().isoformat(timespec="seconds")
    log_rows.append({"endpoint": url, "parameters": json.dumps(params or body, ensure_ascii=False),
                     "http_code": status, "status": request_status(status, data),
                     "n_values": len(data) if isinstance(data, (list, dict)) else 0,
                     "error": error, "requested_at": fetched_at})
    return status, data, fetched_at


def send(method, url, params, body, auth):
    """Une requête HTTP avec le respect des limites et les nouvelles tentatives.
    Renvoie (code HTTP ou None, données JSON ou None, message d'erreur ou None)."""
    global last_request
    # Le jeton ListenBrainz n'est envoyé qu'à api.listenbrainz.org
    headers = {"Authorization": f"Token {token}"} if auth and url.startswith(API) else {}
    retries = rate_limit_waits = 0
    while True:
        interval = MB_MIN_INTERVAL_S if url.startswith(MB) else MIN_INTERVAL_S
        wait = interval - (time.time() - last_request)
        if wait > 0:
            time.sleep(wait)
        last_request = time.time()

        try:
            r = session.request(method, url, params=params, json=body, headers=headers, timeout=TIMEOUT_S)
        except requests.RequestException as e:  # timeout, coupure réseau
            r, error = None, type(e).__name__

        if r is not None:
            # Plus aucune requête autorisée dans la fenêtre en cours : on attend sa fin
            if r.headers.get("X-RateLimit-Remaining") == "0":
                time.sleep(reset_in(r.headers) + 0.5)
            # 429 (trop de requêtes) ou 503 (serveur occupé, fréquent pour la recherche MusicBrainz)
            if r.status_code in (429, 503) and rate_limit_waits < MAX_RATE_LIMIT_WAITS:
                rate_limit_waits += 1
                time.sleep(reset_in(r.headers) + random.uniform(0.5, 2))  # petit aléa en plus
                continue
            if r.status_code < 500:
                error = None if r.ok else r.text[:200]
                return r.status_code, read_json(r), error
            error = f"HTTP {r.status_code}"

        # Erreur serveur ou timeout : nouvelle tentative après 2, 4 puis 8 s
        if retries < MAX_RETRIES:
            retries += 1
            time.sleep(2 ** retries)
            continue
        return (r.status_code if r is not None else None), None, error


def reset_in(headers):
    """Secondes à attendre avant la prochaine fenêtre de requêtes."""
    return float(headers.get("X-RateLimit-Reset-In") or headers.get("Retry-After") or 10)


def read_json(r):
    """Corps JSON de la réponse, ou None s'il n'y en a pas (page d'erreur HTML…)."""
    try:
        return r.json()
    except ValueError:
        return None


def remove_private(data):
    """Retire de la réponse toute clé qui désigne des utilisateurs (pseudos, listes d'auditeurs)."""
    if isinstance(data, dict):
        return {k: remove_private(v) for k, v in data.items() if k not in PRIVATE_KEYS}
    if isinstance(data, list):
        return [remove_private(x) for x in data]
    return data


def shorten(url, data):
    """Le top des morceaux d'un artiste liste tout son catalogue (environ 200 Ko pour Adele) :
    on ne garde que les TOP_N premiers éléments et les champs utiles."""
    if not ("/top-recordings-for-artist/" in url and isinstance(data, list)):
        return data
    return [{f: r.get(f) for f in ["recording_mbid", "total_listen_count"]} for r in data[:TOP_N]]


def request_status(status, data):
    """Statut lisible d'une requête, pour le journal."""
    if status == 200:
        return "ok" if data else "absent"
    if status in (204, 404):
        return "absent"
    if status in (401, 403):
        return "auth_required"
    if status in (429, 503):
        return "rate_limited"
    return "http_error"


def failed(status):
    """La requête a-t-elle échoué (à retenter plus tard) ? 404 ou 204 = « absent », pas un échec."""
    return status is None or status in (401, 403, 429) or status >= 500


def fetch_lot(items, fetch):
    """Appelle fetch(items) ; si l'API refuse (400 ou 413, souvent car trop d'éléments), on coupe
    en deux. Renvoie la liste des (éléments, données, date), ou None si une requête a échoué."""
    status, data, fetched_at = fetch(items)
    if status in (400, 413) and len(items) > 1:
        half = len(items) // 2
        first, second = fetch_lot(items[:half], fetch), fetch_lot(items[half:], fetch)
        return None if first is None or second is None else first + second
    if failed(status):
        return None
    return [(items, data if status == 200 else None, fetched_at)]


def url_of(url, params):
    """Adresse complète d'une requête GET (utilisée par explore_listenbrainz_endpoints.py)."""
    return f"{url}?{urlencode(params)}"


# --- Fichiers de sortie -------------------------------------------------------------------------
def append(name, rows):
    """Ajoute des lignes à la fin d'un fichier CSV (créé avec son en-tête s'il n'existe pas)."""
    if not rows:
        return
    path = OUT / name
    pd.DataFrame(rows, columns=COLUMNS[name]).to_csv(path, mode="a", header=not path.exists(), index=False)


def write_files(files):
    """Écrit les lignes d'un lot dans chaque fichier, dans l'ordre de files. Le fichier qui sert de
    repère pour la reprise (recordings.csv ou artists.csv) est le dernier : il n'est écrit qu'après les autres."""
    for name, rows in files.items():
        append(name, rows)


def number(n):
    """Nombre avec une espace comme séparateur de milliers (ex. 81 186)."""
    return f"{n:,}".replace(",", " ")


def read(name, columns):
    """Colonnes d'un fichier de sortie, en texte (case vide = ""). Tableau vide si le fichier n'existe pas.
    keep_default_na=False : un artiste nommé « NA » ou « Null » reste un nom, pas une valeur manquante."""
    path = OUT / name
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)


# --- 1. Morceaux ---------------------------------------------------------------------------------
def load_tracks():
    """Morceaux de la table nettoyée (non modifiée)."""
    if not config.CLEAN_PATH.exists():
        raise FileNotFoundError(f"Table nettoyée introuvable : {config.CLEAN_PATH.relative_to(config.ROOT)}. "
                                "Lance d'abord la partie 2 : uv run python src/p2_clean.py")
    columns = ["track_id", "track_name", "artists", "main_artist", "album_name", "duration_ms"]
    tracks = pd.read_csv(config.CLEAN_PATH, usecols=columns)
    return tracks if N_TRACKS is None else tracks.head(N_TRACKS)


def normalize(text):
    """Minuscules, sans accents, sans « (feat. …) », « [Live] » ni « - Remastered … »."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))  # retire les accents
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text)   # (feat. …), (Remastered 2011), [Live]…
    text = text.split(" - ")[0]                     # « - Remastered 2011 », « - Radio Edit »…
    text = re.sub(r"['’`´]", "", text)               # apostrophes retirées : « O’Connor » = « OConnor »
    text = re.sub(r"[\W_]+", " ", text)              # autre ponctuation -> espace
    return " ".join(text.split())


def same_title(spotify_title, mb_title):
    """Titres égaux, ou l'un contenu dans l'autre (mots entiers), une fois normalisés."""
    a, b = normalize(spotify_title), normalize(mb_title)
    if not a or not b:
        return False
    return a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} "


def check_match(track, meta):
    """Compare le morceau Spotify et le morceau MusicBrainz proposé. Renvoie (statut, preuves)."""
    if meta is None:
        return "uncertain", "no_metadata"
    rec = meta["recording"]
    spotify_artists = {normalize(a) for a in str(track.artists).split(";")}
    evidence = []
    if same_title(track.track_name, rec.get("name")):
        evidence.append("title")
    if any(normalize(a["name"]) in spotify_artists for a in meta["artist"]["artists"]):
        evidence.append("artist")
    if rec.get("length") is not None and abs(rec["length"] - track.duration_ms) <= DURATION_TOLERANCE_MS:
        evidence.append("duration")
    # Bonus : MusicBrainz donne un lien vers ce morceau Spotify précis
    if any(u["url"].rstrip("/").endswith(f"/track/{track.track_id}") for u in rec.get("url_rels") or []):
        evidence.append("spotify_link")
    matched = {"title", "artist", "duration"} <= set(evidence)
    return ("matched" if matched else "uncertain"), ";".join(evidence)


def scrape_track_lot(lot):
    """Un lot de morceaux : identification, métadonnées et popularité des retenus.
    Renvoie les lignes de chaque fichier, ou None si une requête a échoué (lot retenté à la relance)."""
    # Identification : titre + artiste principal -> proposition de ListenBrainz
    items = lot[["track_id", "main_artist", "track_name"]].values.tolist()
    lookups = fetch_lot(items, lambda batch: call_api(
        "POST", f"{API}/metadata/lookup/",
        body={"recordings": [{"artist_name": artist, "recording_name": title} for _, artist, title in batch]}))
    if lookups is None:
        return None
    proposals, lookup_date = {}, {}
    for batch, data, fetched_at in lookups:
        for track_id, _, _ in batch:
            lookup_date[track_id] = fetched_at
        for position, result in enumerate(data or []):
            # La réponse donne la position du morceau dans le lot (« index ») ; sinon, même ordre que l'envoi
            i = result.get("index", position)
            if result.get("recording_mbid"):
                proposals[batch[i][0]] = result

    # Métadonnées des morceaux proposés
    meta = {}
    proposed = list(dict.fromkeys(p["recording_mbid"] for p in proposals.values()))
    if proposed:
        results = fetch_lot(proposed, lambda batch: call_api(
            "GET", f"{API}/metadata/recording/", params={"recording_mbids": ",".join(batch), "inc": RECORDING_INC}))
        if results is None:
            return None
        for _, data, fetched_at in results:
            meta.update({mbid: (m, fetched_at) for mbid, m in (data or {}).items()})

    # Vérification : titre, artiste et durée
    status_of = {}
    for track in lot.itertuples():
        proposal = proposals.get(track.track_id)
        if proposal is None:
            status_of[track.track_id] = ("not_found", "")
        else:
            m = meta.get(proposal["recording_mbid"], (None, None))[0]
            status_of[track.track_id] = check_match(track, m)

    # Popularité des morceaux retenus
    popularity = {}
    retained = list(dict.fromkeys(proposals[t]["recording_mbid"] for t, (s, _) in status_of.items() if s == "matched"))
    if retained:
        results = fetch_lot(retained, lambda batch: call_api(
            "POST", f"{API}/popularity/recording", body={"recording_mbids": batch}))
        if results is None:
            return None
        for _, data, _ in results:
            popularity.update({p["recording_mbid"]: p for p in data or []})
    return track_rows(lot, proposals, lookup_date, meta, status_of, popularity)


def track_rows(lot, proposals, lookup_date, meta, status_of, popularity):
    """Lignes des fichiers des morceaux. recordings.csv est en dernier : c'est le repère de la reprise."""
    files = {name: [] for name in ["tags.csv", "credits.csv", "recordings.csv"]}
    for track in lot.itertuples():
        proposal = proposals.get(track.track_id)
        status, evidence = status_of[track.track_id]
        m, fetched_at = meta.get(proposal["recording_mbid"], (None, None)) if proposal else (None, None)
        rec = m["recording"] if m else {}
        diff = (rec["length"] - track.duration_ms) / 1000 if rec.get("length") is not None else None
        row = {"track_id": track.track_id, "match_status": status, "match_evidence": evidence, "duration_diff_s": diff}

        if status != "matched":
            # Aucun MBID sans justification : on garde seulement ce que l'API proposait
            files["recordings.csv"].append({
                **row, "proposed_recording_name": proposal.get("recording_name") if proposal else None,
                "proposed_artist_credit": proposal.get("artist_credit_name") if proposal else None,
                "collected_at": lookup_date[track.track_id]})
            continue

        mbid = proposal["recording_mbid"]
        artists = m["artist"]["artists"]
        pop = popularity.get(mbid, {})
        files["recordings.csv"].append({
            **row, "recording_mbid": mbid,
            # artistes crédités : MBID et noms dans le même ordre (servent aux étapes 2 et 3)
            "artist_mbids": ";".join(a["artist_mbid"] for a in artists),
            "mb_artist_names": ";".join(a["name"] for a in artists),
            "first_release_date": rec.get("first_release_date"),
            "total_listen_count": pop.get("total_listen_count"), "total_user_count": pop.get("total_user_count"),
            "collected_at": fetched_at})
        # Tags du morceau et de son album (groupe de sorties) ; ceux des artistes sont ajoutés à l'étape 3
        album_mbid = (m.get("release") or {}).get("release_group_mbid")
        for level, level_mbid in [("recording", mbid), ("release_group", album_mbid)]:
            for t in m.get("tag", {}).get(level, []):
                files["tags.csv"].append({"level": level, "mbid": level_mbid, "track_id": track.track_id,
                                          "tag": t["tag"], "count": t.get("count"),
                                          "genre_mbid": t.get("genre_mbid"), "collected_at": fetched_at})
        for r in rec.get("rels") or []:  # rôles des artistes sur le morceau (vocal, instrument…)
            files["credits.csv"].append({
                "track_id": track.track_id, "recording_mbid": mbid, "artist_mbid": r.get("artist_mbid"),
                "artist_name": r.get("artist_name"), "type": r.get("type"), "instrument": r.get("instrument"),
                "collected_at": fetched_at})
    return files


def scrape_tracks(tracks):
    """Étape 1, par lots de TRACK_LOT morceaux. Renvoie le nombre de morceaux en échec."""
    done = set(read("recordings.csv", ["track_id"]).track_id)
    todo = tracks[~tracks.track_id.isin(done)]
    print(f"\n1. Morceaux : {number(len(done))} déjà traités, {number(len(todo))} à traiter")
    n_failed = 0
    for start in tqdm(range(0, len(todo), TRACK_LOT), desc="1. Morceaux", unit="lot"):
        lot = todo.iloc[start:start + TRACK_LOT]
        files = scrape_track_lot(lot)
        if files is None:
            n_failed += len(lot)
            tqdm.write(f"  lot de {len(lot)} morceaux en échec : il sera retenté à la relance")
            continue
        write_files(files)
    return n_failed


# --- 2. Noms d'artistes -----------------------------------------------------------------------------
def same_name(a, b):
    """Noms identiques une fois normalisés (casse, accents, ponctuation)."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:  # nom fait seulement de ponctuation (ex. « !!! ») : comparaison simple
        return str(a).strip().lower() == str(b).strip().lower()
    return na == nb


def retained_recordings():
    """Morceaux retenus (relus dans recordings.csv), avec leurs artistes crédités [(MBID, nom)]."""
    rec = read("recordings.csv", ["track_id", "match_status", "recording_mbid", "artist_mbids",
                                  "mb_artist_names", "collected_at"])
    retained = []
    for r in rec[rec.match_status == "matched"].itertuples():
        mbids, names = r.artist_mbids.split(";"), r.mb_artist_names.split(";")
        if len(names) != len(mbids):  # un nom contenait « ; » : on garde les MBID, sans les noms
            names = [None] * len(mbids)
        retained.append({"track_id": r.track_id, "recording_mbid": r.recording_mbid,
                         "credited": list(zip(mbids, names)), "collected_at": r.collected_at})
    return retained


def artists_from_recordings(tracks, retained):
    """Nom Spotify -> MBID grâce aux morceaux retenus : le nom figure dans le crédit du morceau."""
    found = {}
    artists_of = dict(zip(tracks.track_id, tracks.artists))
    for r in retained:
        for name in str(artists_of.get(r["track_id"], "")).split(";"):
            for mbid, credited_name in r["credited"]:
                if name not in found and credited_name and same_name(name, credited_name):
                    found[name] = {"spotify_artist_name": name, "artist_mbid": mbid, "match_method": "recording",
                                   "match_evidence": f"credited on recording {r['recording_mbid']}",
                                   "collected_at": r["collected_at"]}
    return found


def name_query(name):
    """Recherche MusicBrainz d'un nom exact, avec les guillemets et barres obliques protégés."""
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'artist:"{escaped}"'


def search_artists(names):
    """Recherche MusicBrainz par nom seul, pour plusieurs noms en une requête : artist:"A" OR artist:"B"…
    Les noms exacts ont le meilleur score, ils arrivent donc en tête de la réponse (vérifié le 16/12/2026 :
    sur 30 noms, mêmes résultats qu'avec une requête par nom, 2,4 fois plus vite).
    Pour chaque nom, on garde le 1er résultat au nom identique (MusicBrainz classe les résultats par
    pertinence) ; le nombre d'homonymes est noté dans match_evidence.
    Si MusicBrainz refuse la requête (400), fetch_lot la coupe en deux, jusqu'à un nom par requête.
    Renvoie une ligne par nom, ou None si une requête a échoué (noms retentés à la relance)."""
    results = fetch_lot(names, lambda batch: call_api(
        "GET", f"{MB}/artist/", params={"query": " OR ".join(name_query(n) for n in batch), "fmt": "json", "limit": 100}))
    if results is None:
        return None
    rows = []
    for batch, data, fetched_at in results:
        for name in batch:
            row = {"spotify_artist_name": name, "collected_at": fetched_at}
            same = [a for a in (data or {}).get("artists", []) if same_name(name, a["name"])]
            if not same:
                rows.append({**row, "match_method": "not_found"})
                continue
            rows.append({**row, "artist_mbid": same[0]["id"], "match_method": "name_search",
                         "match_evidence": "unique_name" if len(same) == 1 else f"{len(same)}_homonyms_first_kept"})
    return rows


def identify_artists(tracks, retained):
    """Étape 2 : chaque nom de la colonne artists -> MBID, par un morceau retenu, sinon par nom seul.
    artist_name_matches.csv est complété après chaque recherche de SAVE_EVERY noms.
    Renvoie le nombre de noms en échec."""
    names = list(dict.fromkeys(n for x in tracks.artists for n in str(x).split(";") if n.strip()))
    done = set(read("artist_name_matches.csv", ["spotify_artist_name"]).spotify_artist_name)
    todo = [n for n in names if n not in done]
    print(f"\n2. Noms d'artistes : {number(len(done))} déjà traités, {number(len(todo))} à traiter")
    found = artists_from_recordings(tracks, retained)
    n_tracks = tracks.artists.str.split(";").explode().value_counts()
    # Noms trouvés grâce à un morceau retenu : écrits tout de suite (aucune requête)
    rows = [found[n] for n in todo if n in found]
    for row in rows:
        row["n_tracks_in_dataset"] = n_tracks.get(row["spotify_artist_name"], 0)
    append("artist_name_matches.csv", rows)

    # Les autres : recherche par nom, SAVE_EVERY noms par requête
    to_search = [n for n in todo if n not in found]
    n_failed = 0
    for start in tqdm(range(0, len(to_search), SAVE_EVERY), desc=f"2. Recherche par nom (lots de {SAVE_EVERY})", unit="lot"):
        lot = to_search[start:start + SAVE_EVERY]
        rows = search_artists(lot)
        if rows is None:
            n_failed += len(lot)
            continue
        for row in rows:
            row["n_tracks_in_dataset"] = n_tracks.get(row["spotify_artist_name"], 0)
        append("artist_name_matches.csv", rows)
    return n_failed


# --- 3. Artistes ------------------------------------------------------------------------------------
def credit_relations(retained, dataset):
    """Collaborations documentées sur les morceaux retenus : co-crédits et rôles (rels, tels quels).
    Renvoie {MBID de l'artiste source: lignes}, écrites avec le lot de cet artiste."""
    roles = read("credits.csv", ["recording_mbid", "type", "artist_mbid", "artist_name"])
    roles = roles[roles.artist_mbid != ""]
    roles_of = {mbid: group.to_dict("records") for mbid, group in roles.groupby("recording_mbid")}

    by_source = {}
    for r in retained:
        mbid = r["recording_mbid"]
        common = {"algorithm": None, "similarity_score": None, "collected_at": r["collected_at"],
                  "recording_mbid": mbid, "track_id": r["track_id"]}
        credited = r["credited"]
        rows = []
        # Artistes crédités ensemble sur le morceau (ex. « Katy Perry feat. Juicy J »)
        for i, (a_mbid, a_name) in enumerate(credited):
            for b_mbid, b_name in credited[i + 1:]:
                rows.append({"artist_source_mbid": a_mbid, "artist_source_name": a_name,
                             "artist_target_mbid": b_mbid, "artist_target_name": b_name,
                             "relationship_type": "co_credited", "source": "musicbrainz_artist_credit",
                             "target_in_dataset": b_mbid in dataset, **common})
        # Rôles d'autres artistes sur le morceau (vocal, instrument, producer…)
        credited_mbids = {a_mbid for a_mbid, _ in credited}
        for role in roles_of.get(mbid, []):
            if role["artist_mbid"] in credited_mbids:
                continue  # rôle d'un artiste déjà crédité : déjà couvert par co_credited
            for a_mbid, a_name in credited:
                rows.append({"artist_source_mbid": a_mbid, "artist_source_name": a_name,
                             "artist_target_mbid": role["artist_mbid"], "artist_target_name": role["artist_name"],
                             "relationship_type": role["type"], "source": "musicbrainz_recording_rels",
                             "target_in_dataset": role["artist_mbid"] in dataset, **common})
        for row in rows:
            by_source.setdefault(row["artist_source_mbid"], []).append(row)
    return by_source


def scrape_artist_lot(lot, info):
    """Un lot d'artistes : métadonnées, popularité, similarité, crédits et top des morceaux.
    Renvoie (lignes de chaque fichier, nombre d'artistes en échec) ; (None, taille du lot) si tout le lot a échoué."""
    # Deux requêtes pour tout le lot
    meta, popularity = {}, {}
    results = fetch_lot(lot, lambda batch: call_api(
        "GET", f"{API}/metadata/artist/", params={"artist_mbids": ",".join(batch), "inc": "tag"}))
    if results is None:
        return None, len(lot)
    for _, data, fetched_at in results:
        meta.update({a["artist_mbid"]: (a, fetched_at) for a in data or []})

    results = fetch_lot(lot, lambda batch: call_api(
        "POST", f"{API}/popularity/artist", body={"artist_mbids": batch}))
    if results is None:
        return None, len(lot)
    for _, data, _ in results:
        popularity.update({p["artist_mbid"]: p for p in data or []})

    # artists.csv en dernier : c'est le repère de la reprise
    files = {name: [] for name in ["tags.csv", "artist_external_links.csv", "artist_relationships.csv",
                                   "artist_top_recordings.csv", "artists.csv"]}
    n_failed = 0
    for mbid in lot:
        rows = artist_rows(mbid, meta.get(mbid, ({}, None)), popularity.get(mbid, {}), info)
        if rows is None:
            n_failed += 1
            continue
        for name in files:
            files[name] += rows[name]
    return files, n_failed


def artist_rows(mbid, meta, pop, info):
    """Lignes de chaque fichier pour un artiste (2 requêtes de plus), ou None si l'une a échoué."""
    a, fetched_at = meta
    name = a.get("name")
    rows = {"artist_relationships.csv": []}

    # Similarité de l'API labs (co-écoute, avec score). Un artiste par requête : avec plusieurs
    # artistes, l'API mélange les résultats (lignes en double, d'autres manquantes), vérifié le 16/12/2026
    labs_params = {"artist_mbids": mbid, "algorithm": LABS_ALGORITHM}
    status, data, labs_date = call_api("GET", f"{LABS}/similar-artists/json", params=labs_params)
    if failed(status):
        return None
    for s in (data if status == 200 and isinstance(data, list) else []):
        rows["artist_relationships.csv"].append({
            "artist_source_mbid": mbid, "artist_source_name": name,
            "artist_target_mbid": s["artist_mbid"], "artist_target_name": s.get("name"),
            "relationship_type": "similar_artist_labs", "similarity_score": s.get("score"),
            "algorithm": LABS_ALGORITHM, "source": "listenbrainz_labs_similar_artists",
            "target_in_dataset": s["artist_mbid"] in info["dataset"], "collected_at": labs_date})

    # Collaborations documentées (déjà connues grâce aux morceaux retenus, sans requête)
    rows["artist_relationships.csv"] += info["credits"].get(mbid, [])

    # Morceaux les plus écoutés de l'artiste
    url = f"{API}/popularity/top-recordings-for-artist/{mbid}"
    status, data, top_date = call_api("GET", url)
    if failed(status):
        return None
    tops = data if status == 200 and isinstance(data, list) else []
    rows["artist_top_recordings.csv"] = [
        {"artist_mbid": mbid, "rank": rank, **r,
         "in_dataset": r["recording_mbid"] in info["retained_mbids"],  # morceau retenu du dataset ?
         "collected_at": top_date}
        for rank, r in enumerate(tops, start=1)]

    # genre_mbid n'existe que si le tag est un genre MusicBrainz : sinon la case reste vide
    rows["tags.csv"] = [{"level": "artist", "mbid": mbid, "track_id": None, "tag": t["tag"], "count": t.get("count"),
                         "genre_mbid": t.get("genre_mbid"), "collected_at": fetched_at}
                        for t in a.get("tag", {}).get("artist", [])]
    rows["artist_external_links.csv"] = [{"artist_mbid": mbid, "link_type": link_type, "url": link,
                                          "collected_at": fetched_at}
                                         for link_type, link in (a.get("rels") or {}).items()]
    rows["artists.csv"] = [{
        "artist_mbid": mbid, "name": name, "type": a.get("type"), "gender": a.get("gender"),
        "area": a.get("area"), "begin_year": a.get("begin_year"), "end_year": a.get("end_year"),
        "total_listen_count": pop.get("total_listen_count"), "total_user_count": pop.get("total_user_count"),
        "n_tracks_in_dataset": info["n_tracks"].get(mbid, 0), "collected_at": fetched_at}]
    return rows


def scrape_artists(tracks, retained):
    """Étape 3, par lots de SAVE_EVERY artistes. Renvoie le nombre d'artistes en échec."""
    name_rows = read("artist_name_matches.csv", ["spotify_artist_name", "artist_mbid"])
    name_rows = name_rows[name_rows.artist_mbid != ""]

    # Artistes : ceux des noms Spotify, plus ceux crédités sur les morceaux retenus (ex. featuring)
    credited = [a_mbid for r in retained for a_mbid, _ in r["credited"]]
    artist_mbids = list(dict.fromkeys(list(name_rows.artist_mbid) + credited))
    dataset = set(artist_mbids)

    # Nombre de morceaux du dataset par artiste (par son nom Spotify ou son crédit)
    mbid_of = dict(zip(name_rows.spotify_artist_name, name_rows.artist_mbid))
    credited_of = {r["track_id"]: {a_mbid for a_mbid, _ in r["credited"]} for r in retained}
    n_tracks = {}
    for t in tracks.itertuples():
        mbids = {mbid_of[n] for n in str(t.artists).split(";") if n in mbid_of} | credited_of.get(t.track_id, set())
        for mbid in mbids:
            n_tracks[mbid] = n_tracks.get(mbid, 0) + 1

    info = {"dataset": dataset, "n_tracks": n_tracks,
            "credits": credit_relations(retained, dataset),
            "retained_mbids": {r["recording_mbid"] for r in retained}}

    done = set(read("artists.csv", ["artist_mbid"]).artist_mbid)
    todo = [m for m in artist_mbids if m not in done]
    print(f"\n3. Artistes : {number(len(done))} déjà traités, {number(len(todo))} à traiter")
    n_failed = 0
    for start in tqdm(range(0, len(todo), SAVE_EVERY), desc=f"3. Artistes (lots de {SAVE_EVERY})", unit="lot"):
        files, n_lot_failed = scrape_artist_lot(todo[start:start + SAVE_EVERY], info)
        n_failed += n_lot_failed
        if files is not None:
            write_files(files)
    return n_failed


# --- Copie en parquet -----------------------------------------------------------------------------
def convert_to_parquet():
    """Copie parquet de chaque fichier CSV dans le sous-dossier parquet/, pour l'analyse : 5 à 10 fois plus
    petite, plus rapide à relire, et les types des colonnes sont gardés. Les CSV restent : ce sont eux qui
    servent à la reprise (on peut ajouter des lignes à la fin d'un CSV, pas d'un parquet)."""
    print("\nCopie en parquet :")
    (OUT / "parquet").mkdir(exist_ok=True)
    for name in COLUMNS:
        csv_path = OUT / name
        if not csv_path.exists():
            continue
        parquet_path = OUT / "parquet" / csv_path.with_suffix(".parquet").name
        pd.read_csv(csv_path, low_memory=False).to_parquet(parquet_path, index=False)
        print(f"  {parquet_path.name} : {csv_path.stat().st_size / 1e6:.1f} Mo en CSV -> "
              f"{parquet_path.stat().st_size / 1e6:.1f} Mo")


# --- Programme principal -----------------------------------------------------------------------------
def scrape_listenbrainz():
    setup()
    try:
        tracks = load_tracks()

        # Chaque étape a besoin que la précédente soit complète (MBID des morceaux, puis des artistes)
        n_failed = scrape_tracks(tracks)
        if n_failed:
            raise SystemExit(f"\n{n_failed} morceaux en échec : relance la même commande pour les retenter "
                             "(le reste est déjà enregistré).")
        retained = retained_recordings()
        n_failed = identify_artists(tracks, retained)
        if n_failed:
            raise SystemExit(f"\n{n_failed} noms d'artistes en échec : relance la même commande pour les retenter.")
        n_failed = scrape_artists(tracks, retained)
        print_summary(len(tracks))
        convert_to_parquet()
        if n_failed:
            print(f"\n{n_failed} artistes en échec : relance la même commande pour les retenter.")
    finally:
        # Journal des requêtes envoyées pendant ce lancement (ajouté à la suite des précédents)
        log_path = OUT / "scraping_log.csv"
        if log_rows:
            pd.DataFrame(log_rows).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def print_summary(n):
    """Bilan de la collecte, relu dans les fichiers de sortie."""
    def counts(name, column):  # « valeur nombre, valeur nombre… » d'une colonne
        return ", ".join(f"{k} {number(v)}" for k, v in read(name, [column])[column].value_counts().items())

    print(f"\nBilan sur {number(n)} morceaux :")
    print("  morceaux :", counts("recordings.csv", "match_status"))
    print("  noms d'artistes Spotify :", counts("artist_name_matches.csv", "match_method"))
    homonyms = read("artist_name_matches.csv", ["match_evidence"]).match_evidence.str.contains("homonyms").sum()
    print(f"    dont {homonyms} trouvés par nom avec des homonymes (1er résultat gardé)")
    print(f"  artistes (MBID) collectés : {number(len(read('artists.csv', ['artist_mbid'])))}")
    print("  relations entre artistes :", counts("artist_relationships.csv", "relationship_type"))
    n_errors = sum(r["status"] not in ("ok", "absent") for r in log_rows)
    print(f"  requêtes de ce lancement : {number(len(log_rows))}, dont {n_errors} en erreur (voir scraping_log.csv)")


if __name__ == "__main__":
    scrape_listenbrainz()
