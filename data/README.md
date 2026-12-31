# Les données

Les données ne sont pas suivies par Git. Elles se téléchargent dans la Release du projet : **[data.zip](https://github.com/baptou-lefou/web_mining_project/releases/latest/download/data.zip)** (1,1 Go). Pour les installer, placer `data.zip` à la racine du projet, puis lancer :

```bash
uv run python -m zipfile -e data.zip data
```

Le fichier contient tout le dossier `data/`. Les pages Wikipédia entières et le BERT fine-tuné en prennent la plus grande partie, mais ne servent pas à relancer les autres étapes.

Chaque dossier est produit par les scripts de `src/` qui portent le même numéro.

| Dossier | Contenu | Détail |
|---|---|---|
| `1_raw/` | Le jeu de données Spotify téléchargé sur [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (114 000 lignes) | [Partie 1](../results/1_exploration/README.md) |
| `2_clean/` | Les 81 186 morceaux gardés après le nettoyage | [Partie 2](../results/2_cleaning/README.md) |
| `3_scraped/lrclib/` | Les paroles, et la liste des chansons utilisables | [Partie 3](../results/3_scraping/README.md) |
| `3_scraped/listenbrainz/` | L'identifiant des artistes, leur fiche, leurs écoutes et les artistes similaires | [Partie 3](../results/3_scraping/README.md) |
| `3_scraped/wikipedia/` | L'adresse de la page de chaque artiste, sa biographie, ses genres et ses catégories | [Partie 3](../results/3_scraping/README.md) |
| `4_common_dataset/` | **La table commune** : 26 319 morceaux, avec le découpage train / test | [Partie 4](../results/4_common_dataset/README.md) |
| `5_features/` | Les paroles nettoyées et leurs 10 variables | [Partie 5](../results/5_features/lyrics/README.md) |
| `6_text_mining/` | Les vecteurs des paroles (TF-IDF, Doc2Vec, BERT) et des biographies (BERT) | [Partie 6](../results/6_text_mining/lyrics/README.md) |
| `7_link_analysis/` | Les mesures de chaque artiste dans le graphe et son vecteur DeepWalk | [Partie 7](../results/7_link_analysis/README.md) |

**Pourquoi les partager ?** La collecte dure environ 22 heures, et les sites peuvent changer. Avec ces fichiers, le reste du projet se relance sans la refaire.

**À qui appartiennent-elles ?** La licence MIT du dépôt ne couvre que le code. Les paroles appartiennent à leurs auteurs. Les textes de Wikipédia sont sous licence [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/deed.fr) : l'adresse de chaque page est dans `artists_wikipedia.csv`. Ces données ne servent ici qu'à un travail universitaire.

## CSV ou Parquet ?

| Format | Pour quoi | Exemples |
|---|---|---|
| **CSV** | Les tables qu'on veut ouvrir et lire | `clean_dataset_spotify.csv`, `common_dataset.csv`, `artists_wikipedia.csv`, `lyrics_features.csv` |
| **Parquet** | Les textes longs et les vecteurs | `lyrics_clean.parquet`, `lyrics_tfidf.parquet`, `lyrics_doc2vec.parquet`, `lyrics_bert.parquet` |

- **Le CSV est lisible par tout le monde** : il s'ouvre dans VS Code ou Excel, sans écrire de code. Pour une petite table, Parquet ne ferait presque rien gagner.
- **Parquet compresse les données** : les paroles collectées prennent 98 Mo, au lieu de 195 Mo en CSV.
- **Parquet garde les textes vides** : dans un CSV, un texte vide est relu comme une valeur manquante. Or nos scripts reconnaissent un instrumental à son texte vide : avec un CSV, ils le prendraient pour une chanson.
- **On ne perd rien en lisibilité** : des paroles sur plusieurs lignes, ou 1 000 colonnes de nombres, ne se lisent pas à l'œil dans un CSV.
