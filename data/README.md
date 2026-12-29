# Les données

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
| `7_link_analysis/` | Les liens entre les artistes, leurs mesures et leur vecteur DeepWalk | [Partie 7](../results/7_link_analysis/README.md) |

**Pourquoi les partager ?** La collecte dure environ 22 heures, et les sites peuvent changer. Avec ces fichiers, le reste du projet se relance sans la refaire.

**À qui appartiennent-elles ?** La licence MIT du dépôt ne couvre que le code. Les paroles appartiennent à leurs auteurs. Les textes de Wikipédia sont sous licence [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/deed.fr) : l'adresse de chaque page est dans `artists_wikipedia.csv`. Ces données ne servent ici qu'à un travail universitaire.
