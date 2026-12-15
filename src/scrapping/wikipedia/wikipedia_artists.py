"""Collecte HTML des artistes Wikipédia (BeautifulSoup, sans API).

Depuis la racine du projet :
  uv run python src/scrapping/wikipedia/wikipedia_artists.py --limit 50
  uv run python src/scrapping/wikipedia/wikipedia_artists.py --all
Les données sont enregistrées dans data/3_scraped_data/wikipedia/.
"""
import argparse
import json
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
CLEAN_PATH = ROOT / 'data/2_clean_data/clean_dataset_spotify.csv'
OUT = ROOT / 'data/3_scraped_data/wikipedia'
BASE = 'https://en.wikipedia.org'
BOT = 'WebMiningStudentBot'
HEADERS = {'User-Agent': BOT + '/2.0 (https://github.com/baptou-lefou/web_mining_project)'}
DELAY = 2.0

# Exceptions identifiées manuellement : ne pas inventer d'autres correspondances.
OVERRIDES = {'Pritam': 'Pritam_Chakraborty'}
# Pistes de recherche : le filtre d'identité reste actif.
TITLE_HINTS = {'Scooter': 'Scooter_(band)',
               'Charlie Brown Jr.': 'Charlie_Brown_Jr._(band)',
               'A.R. Rahman': 'A._R._Rahman'}
RELATIONS = {'members', 'current members', 'past members', 'associated acts',
             'spinoffs', 'spinoff of', 'former members', 'member of', 'formerly of'}
MUSIC = re.compile(r'\b(?:singers?|musicians?|composers?|rappers?|bands?|songwriters?|'
                   r'pianists?|guitarists?|drummers?|vocalists?|orchestras?|choirs?|'
                   r'music(?:al)? (?:groups?|duos?|ensembles?|artists?|producers?|directors?)|'
                   r'record producers?|disc jockeys?|djs?|duos?|quartets?|trios?|'
                   r'conductors?|instrumentalists?|violinists?|recording artists?|idol groups?|girl groups?|boy bands?|vocal groups?)\b', re.I)
BAD_TITLE = re.compile(r'\bdiscograph(?:y|ies)\b|\(.*\b(?:film|tv series|television series|'
                       r'album|song|soundtrack|disambiguation|episode|video game)\b.*\)$|'
                       r'^(?:list of|index of)\b', re.I)
FIELDS = {'origin': ('origin',), 'birth_info': ('born', 'birth place', 'birthplace'),
          'genres': ('genres', 'genre'), 'years_active': ('years active',),
          'labels': ('labels', 'label'), 'instruments': ('instruments', 'instrument'),
          'occupations': ('occupations', 'occupation'), 'members': ('members', 'current members'),
          'past_members': ('past members', 'former members')}
ARTIST_COLUMNS = ['main_artist', 'n_tracks', 'status', 'match_method', 'page_title',
                  'wikipedia_url', 'scraped_at', 'infobox_found', *FIELDS, 'start_year',
                  'biography', 'n_links', 'infobox_json', 'candidate_titles']
LINK_COLUMNS = ['source', 'target', 'relation', 'source_url', 'target_url', 'target_verified']


def normalize(text):
    """Comparaison insensible à la casse, aux accents et aux espaces."""
    text = unicodedata.normalize('NFKD', text.casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(text.replace('_', ' ').split())


def normalize_name(text):
    # Ignore la ponctuation des initiales et les espaces, conserve les chiffres.
    return re.sub(r'[.\s]+', '', normalize(text))


def start_year(value):
    # Une décennie n'est pas une année exacte : 1940s–1964 -> valeur manquante.
    year = re.match(r'^\s*(\d{4})(?![\w])', value or '')
    return int(year.group(1)) if year else None


def article_url(title):
    return BASE + '/wiki/' + quote(title.replace(' ', '_'), safe='')


def wiki_link(base, href):
    """URL d'article uniquement, sans fragment ni paramètre."""
    p = urlsplit(urljoin(base, href))
    if p.scheme != 'https' or p.netloc != 'en.wikipedia.org' or not p.path.startswith('/wiki/'):
        return None
    if ':' in unquote(p.path[6:]) or p.query:
        return None
    return BASE + p.path


class WikiClient:
    """Une seule requête à la fois, vérification robots.txt et redirections."""
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.last = 0.0
        self.delay = DELAY
        response = self.request(BASE + '/robots.txt')
        response.raise_for_status()
        self.robots = RobotFileParser()
        self.robots.parse(response.text.lstrip('\ufeff').splitlines())
        self.delay = max(DELAY, self.robots.crawl_delay(BOT) or 0)

    def request(self, url):
        time.sleep(max(0, self.delay - (time.monotonic() - self.last)))
        started = time.monotonic()
        try:
            response = self.session.get(url, timeout=30, allow_redirects=False)
        finally:
            self.last = time.monotonic()
        if self.last - started > 1:
            self.last += max(0, 5 - self.delay)
        return response

    def get(self, url):
        for _ in range(6):
            url = wiki_link(BASE, url)
            if not url or not self.robots.can_fetch(BOT, url):
                return None
            response = self.request(url)
            if response.is_redirect:
                url = urljoin(url, response.headers['Location'])
                continue
            if response.status_code == 404:
                return None
            # Toute autre erreur HTTP interrompt la collecte. Pas de contournement.
            response.raise_for_status()
            if 'html' not in response.headers.get('Content-Type', '').lower():
                raise RuntimeError('Réponse non HTML : ' + url)
            return response
        return None


def parse_page(response):
    """Extraction de l'article HTML et des relations de l'infobox."""
    soup = BeautifulSoup(response.text, 'html.parser')
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    title = re.sub(r'\s+[-–—]\s+Wikipedia$', '', title, flags=re.I)
    for ref in soup.select('sup.reference, sup.mw-ref'):
        ref.decompose()
    content = (soup.select_one('section[data-mw-section-id="0"]') or
               soup.select_one('.mw-parser-output') or soup.select_one('#mw-content-text') or soup.body)
    paragraphs, aliases = [], set()
    if content:
        # Uniquement les paragraphes précédant le premier véritable intertitre.
        for node in content.find_all(['p', 'h2']):
            if node.name == 'h2':
                break
            if node.find_parent(['table', 'nav', 'aside']):
                continue
            text = node.get_text(' ', strip=True)
            if len(text) >= 40:
                if not paragraphs:
                    aliases = {normalize(b.get_text(' ', strip=True)) for b in node.select('b, strong')}
                paragraphs.append(text)
            if len(paragraphs) == 3:
                break
    infobox = soup.select_one('table.infobox')
    fields, links = {}, []
    if infobox:
        for row in infobox.select('tr'):
            if row.find_parent('table') is not infobox:
                continue
            label = row.find('th', recursive=False)
            value = row.find('td', recursive=False)
            if not label or not value:
                continue
            key = normalize(label.get_text(' ', strip=True))
            # Ne pas écraser la première rubrique par une seconde (ex. YouTube).
            fields.setdefault(key, value.get_text(' ', strip=True))
            if key in RELATIONS:
                for a in value.select('a[href]'):
                    if a.get('href', '').startswith('#'):
                        continue
                    target_url = wiki_link(response.url, a['href'])
                    target = a.get_text(' ', strip=True)
                    if (target and target_url and target_url != wiki_link(BASE, response.url)
                            and not BAD_TITLE.search(unquote(urlsplit(target_url).path[6:]).replace('_', ' '))
                            and normalize(target) not in {'list', 'see list', 'full list'}):
                        item = {'target': target, 'relation': key, 'target_url': target_url,
                                'target_verified': False}
                        if item not in links:
                            links.append(item)
    # Alternatives : liens d'articles présents dans les listes musicales ou notes d'homonymie.
    candidates = []
    if content:
        for node in content.select('li, .hatnote, .dablink'):
            if node.find_parent(['table', 'nav', 'aside']) or not MUSIC.search(node.get_text(' ', strip=True)):
                continue
            for a in node.select('a[href]'):
                candidate = wiki_link(response.url, a['href'])
                if candidate and candidate not in candidates:
                    candidates.append(candidate)
                    break
    return {'title': title, 'url': response.url, 'fields': fields, 'infobox_found': infobox is not None,
            'biography': '\n'.join(paragraphs), 'lead': paragraphs[0] if paragraphs else '',
            'aliases': aliases, 'links': links, 'candidates': candidates}


def match(artist, page):
    """Heuristique conservatrice : titre exact ou alias en gras + métier musical."""
    title, fields = page['title'], page['fields']
    if BAD_TITLE.search(title) or {'no. of episodes', 'no. of seasons', 'camera setup'} & fields.keys():
        return False
    if len({'studio albums', 'compilation albums', 'singles', 'extended plays', 'soundtrack albums'} & fields.keys()) >= 2:
        return False
    # Retirer seulement un qualificatif musical final, jamais un numéro (III, Jr...).
    base_title = re.sub(r'\s*\((?:musician|singer|band|rapper|composer|dj|group|duo|pianist|guitarist|record producer)\)$', '', title, flags=re.I)
    name = normalize_name(artist)
    exact = (name == normalize_name(base_title)
             or name in {normalize_name(a) for a in page['aliases']}
             or (artist in OVERRIDES and normalize_name(OVERRIDES[artist]) == normalize_name(base_title)))
    return bool(exact and page['lead'] and MUSIC.search(page['lead'][:900]))


def find_artist(client, artist):
    """URL directe, exception vérifiée, puis quelques liens d'homonymie."""
    first = article_url(OVERRIDES.get(artist, TITLE_HINTS.get(artist, artist)))
    pending = [(first, 'manual_override' if artist in OVERRIDES else ('title_hint' if artist in TITLE_HINTS else 'direct'))]
    seen, titles = set(), []
    accepted = []
    while pending and len(seen) < 3:
        url, method = pending.pop(0)
        if url in seen:
            continue
        seen.add(url)
        response = client.get(url)
        if response is None:
            continue
        page = parse_page(response)
        titles.append(page['title'])
        if match(artist, page):
            if method in ('direct', 'manual_override', 'title_hint'):
                return page, method, titles
            accepted.append((page, method))
        elif method == 'direct':
            # N'essayer que les liens dont le titre contient le nom recherché.
            name = normalize(artist)
            for target in page['candidates']:
                target_name = normalize(unquote(urlsplit(target).path[6:]))
                if re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', target_name):
                    pending.append((target, 'article_link'))
    if len(accepted) == 1:
        return accepted[0][0], accepted[0][1], titles
    return None, None, titles


def collect_artist(client, artist, count):
    page, method, titles = find_artist(client, artist)
    row = dict.fromkeys(ARTIST_COLUMNS)
    row.update(main_artist=artist, n_tracks=int(count), status='matched' if page else 'unmatched',
               match_method=method, scraped_at=datetime.now(timezone.utc).isoformat(),
               candidate_titles=json.dumps(titles, ensure_ascii=False))
    if page is None:
        return row, []
    row.update(page_title=page['title'], wikipedia_url=page['url'], infobox_found=page['infobox_found'],
               biography=page['biography'], n_links=len(page['links']),
               infobox_json=json.dumps(page['fields'], ensure_ascii=False))
    for column, keys in FIELDS.items():
        row[column] = next((page['fields'][k] for k in keys if k in page['fields']), None)
    row['start_year'] = start_year(row['years_active'])
    links = [dict(link, source=artist, source_url=page['url']) for link in page['links']]
    return row, links


def export(db):
    """Exports depuis la sauvegarde SQLite (une ligne par artiste traité)."""
    rows, links = [], []
    for record, edges in db.execute('SELECT record, edges FROM artists ORDER BY rowid'):
        rows.append(json.loads(record))
        links.extend(json.loads(edges))
    artists = pd.DataFrame(rows, columns=ARTIST_COLUMNS)
    artists['start_year'] = artists['start_year'].astype('Int64')
    artists['n_links'] = artists['n_links'].astype('Int64')
    edges = pd.DataFrame(links, columns=LINK_COLUMNS)
    for name, frame in [('artists_wikipedia.csv', artists), ('artist_links.csv', edges),
                        ('artists_wikipedia.parquet', artists)]:
        path = OUT / name
        tmp = path.with_suffix(path.suffix + '.tmp')
        if name.endswith('.parquet'):
            frame.to_parquet(tmp, index=False)
        else:
            frame.to_csv(tmp, index=False, encoding='utf-8-sig')
        tmp.replace(path)
    print('\nArtistes traités :', len(artists), '| correspondances :', int((artists.status == 'matched').sum()),
          '| liens candidats :', len(edges))
    print('Fichiers :', OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int, default=50, help='Nombre total d’artistes visés, par fréquence décroissante')
    group.add_argument('--all', action='store_true', help='Traiter toute la liste')
    group.add_argument('--random-sample', type=int, help='Échantillon aléatoire reproductible (graine 42)')
    refresh = parser.add_mutually_exclusive_group()
    refresh.add_argument('--refresh', action='store_true', help='Retraiter les artistes sélectionnés')
    refresh.add_argument('--retry-unmatched', action='store_true', help='Retenter les artistes non identifiés')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit doit être positif')
    tracks = pd.read_csv(CLEAN_PATH, usecols=['main_artist'])
    counts = tracks['main_artist'].value_counts()
    # Tri stable pour retrouver le même échantillon à chaque relance.
    counts = counts.sort_index().sort_values(ascending=False, kind='stable')
    if args.random_sample is not None:
        if not 1 <= args.random_sample <= len(counts):
            parser.error('--random-sample hors limites')
        selected = counts.sample(n=args.random_sample, random_state=42)
    else:
        selected = counts if args.all else counts.head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / 'checkpoint.sqlite3')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS artists (name TEXT PRIMARY KEY, record TEXT, edges TEXT)')
        done = {name: json.loads(record)['status'] for name, record in
                db.execute('SELECT name, record FROM artists')}
        todo = [(a, n) for a, n in selected.items()
                if args.refresh or a not in done or
                (args.retry_unmatched and done[a] == 'unmatched')]
        if todo:
            client = WikiClient()
            for i, (artist, count) in enumerate(tqdm(todo, desc='Wikipédia', unit='artiste'), 1):
                row, links = collect_artist(client, artist, count)
                with db:
                    db.execute('INSERT OR REPLACE INTO artists VALUES (?, ?, ?)',
                               (artist, json.dumps(row, ensure_ascii=False), json.dumps(links, ensure_ascii=False)))
                tqdm.write(f"{artist}: {row['status']} | {row['page_title'] or '-'} | {row['n_links'] or 0} liens")
                if i % 100 == 0:
                    export(db)
        else:
            print('Tous les artistes sélectionnés sont déjà traités.')
    except KeyboardInterrupt:
        print('\nArrêt manuel. Reprise possible.')
    except requests.RequestException as exc:
        print('\nErreur réseau/HTTP. Collecte interrompue ; relancer après résolution :', exc)
        if getattr(exc, 'response', None) is not None:
            print('Retry-After :', exc.response.headers.get('Retry-After', 'non indiqué'))
    finally:
        try:
            export(db)
        finally:
            db.close()


if __name__ == '__main__':
    main()
