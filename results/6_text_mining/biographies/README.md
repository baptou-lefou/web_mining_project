# Partie 6 : text mining des biographies

> **En bref** : **BERT** lit la biographie Wikipédia de chaque artiste et la transforme en un vecteur de **256 nombres**, exactement comme pour les paroles. Dans la [partie 8](../../8_experiments/README.md), ces nombres deviennent des variables de plus pour XGBoost, tels quels ou réduits par une PCA.

| | |
|---|---|
| **Script** | `src/p6_text_mining/biographies_bert.py` |
| **Lancement** | `uv run python src/p6_text_mining/biographies_bert.py` (moins de 2 minutes avec une carte graphique) |
| **Entrées** | `data/3_scraped/wikipedia/artists_wikipedia.csv` (biographies, partie 3) et `data/4_common_dataset/common_dataset.csv` (liste des artistes) |
| **Sortie** | `data/6_text_mining/biographies_bert.parquet` : `main_artist` et les 256 nombres de BERT (`bert_0` à `bert_255`), une ligne par artiste |

---

## Les étapes

```
load_biographies()   4 698 artistes, chacun avec sa biographie
save_vectors()       BERT lit chaque biographie  ->  256 nombres par artiste
```

| Fonction | Rôle |
|---|---|
| `load_biographies` | Lit la biographie de chaque artiste du jeu commun. C'est le début de sa page Wikipédia (109 mots en médiane) |
| `save_vectors` | Fait lire les biographies à BERT, puis enregistre les vecteurs. Le calcul lui-même est `compute_vectors`, la fonction déjà utilisée pour les paroles |

Si le fichier de sortie existe déjà, il n'est pas recalculé. Pour le refaire, il faut le supprimer.

**Le modèle BERT et ses réglages sont ceux des paroles** (`modernbert-embed-base`, 256 dimensions) : les raisons sont dans le [README des paroles](../lyrics/README.md). Il n'est **pas fine-tuné** : il ne connaît pas la danceability, il résume seulement le sens du texte.

**Un exemple** : la biographie de Slayer commence par « an American thrash metal band… ». BERT en fait 256 nombres. Toutes les chansons de Slayer reçoivent ensuite ces mêmes 256 nombres.

---

## Une biographie par artiste, pas par chanson

C'est la grande différence avec les paroles. Le train compte 18 952 chansons, mais seulement **3 759 biographies**.

Avec 256 colonnes, XGBoost peut donc s'en servir pour reconnaître un artiste et retenir sa danceability habituelle. Cela ne sert à rien pour un nouvel artiste. Or, dans nos plis et dans le test, les artistes sont **toujours nouveaux**. C'est pour cela que la partie 8 essaie aussi de réduire ces nombres avec une **PCA**, à 90 % puis à 80 % de la variance.

## Peut-on relire ces vecteurs dans une validation croisée ?

**Oui.** BERT est déjà entraîné et on ne le modifie pas : le vecteur d'une biographie ne dépend que de son texte. Il est donc le même dans tous les plis.

La PCA, elle, apprend sur les biographies. Elle est donc réapprise dans chaque pli, dans les scripts de la partie 8.

---

## Ce que ça apporte à XGBoost

Mesuré dans la partie 8 (expérience [`baseline_vs_biographies`](../../8_experiments/baseline_vs_biographies/interpretation.md)), en plus de la baseline et des 12 variables des paroles :

| Ce qu'on ajoute | Colonnes | RMSE en CV | Effet sur l'erreur | Plis améliorés | RMSE test |
|---|---:|---:|---:|---:|---:|
| Rien (sans biographie) | – | **0,1248** | – | – | **0,1274** |
| Les 256 nombres de BERT | 256 | 0,1284 | +2,9 % | 0 sur 5 | 0,1296 |
| Une PCA qui garde 90 % de la variance | 150 | 0,1273 | +2,0 % | 1 sur 5 | 0,1278 |
| Une PCA qui garde 80 % de la variance | 108 | 0,1276 | +2,2 % | 1 sur 5 | 0,1283 |

**La biographie n'aide pas** une fois les 12 variables présentes. La PCA limite la perte, sans la supprimer.

C'est aussi le cas quand on ajoute la biographie à un modèle qui lit déjà les paroles, avec [Doc2Vec](../../8_experiments/baseline_vs_doc2vec_biographies/interpretation.md) ou avec le [BERT fine-tuné](../../8_experiments/baseline_vs_best_texts/interpretation.md).

## Limites

- **Une biographie décrit l'artiste, pas la chanson** : elle ne distingue pas deux chansons du même artiste.
- **Les biographies sont courtes** : c'est le début de la page Wikipédia, 109 mots en médiane.
- **Les dimensions de BERT ne s'interprètent pas** : on ne sait pas quels mots de la biographie comptent.
