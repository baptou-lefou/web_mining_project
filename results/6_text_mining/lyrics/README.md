# Partie 6 : text mining des paroles

> **En bref** : un modèle ne lit pas du texte, seulement des nombres. Cette partie transforme les paroles en nombres, en deux temps : le **prétraitement** nettoie chaque texte et le réduit à une liste de mots propres, puis le **TF-IDF** transforme cette liste en un vecteur de 1 000 poids, un par mot.

## Les deux scripts et leur rôle

| | Script 1 : `lyrics_preprocessing.py` | Script 2 : `lyrics_tfidf.py` |
|---|---|---|
| **Rôle** | Préparer le texte | Transformer le texte en nombres |
| **Entrée** | Les paroles brutes : `data/4_common_dataset/lyrics_clean.parquet` | Les mots propres : `data/6_text_mining/lyrics_lemmas.parquet` |
| **Sortie** | `data/6_text_mining/lyrics_lemmas.parquet` : une suite de mots par morceau | `data/6_text_mining/lyrics_tfidf.parquet` : 1 000 nombres par morceau |
| **Exemple** | « I'm dancing, oh! » → `dance oh` | `dance oh` → `tfidf_dance` et `tfidf_oh` positifs, les 998 autres à 0 |
| **Cours** | Exercice 6 | Exercice 7 |
| **Lancement** | `uv run python src/p6_text_mining/lyrics_preprocessing.py` (1 min 30) | `uv run python src/p6_text_mining/lyrics_tfidf.py` (15 s) |

Ils sont séparés parce que le prétraitement ne sert pas qu'au TF-IDF, et que le TF-IDF peut ainsi être relancé sans tout renettoyer. Les deux portent sur les 23 690 morceaux du jeu commun : 20 732 chantés et 2 958 instrumentaux, sans texte.

---

## Script 1 : le prétraitement

| Étape | Fonction | Ce qu'elle fait | Mots différents (train) |
|---|---|---|---:|
| – | – | Texte brut, coupé aux espaces | 112 979 |
| 1 | `describe_corpus` | Décrit le corpus : taille, provenance, doublons, qualité. Ne change rien | – |
| 2a | `clean_documents` | Minuscules, contractions développées (« can't » → « can not »), ponctuation, chiffres et alphabets non latins retirés | 44 622 |
| 2b | `tokenize_documents` | Coupe le texte en mots avec `nltk.word_tokenize` | 44 618 |
| 2c | `remove_stopwords` | Retire les mots vides (the, you, and…) et les lettres seules | 44 455 |
| 2d | `lemmatize_documents` | Ramène chaque mot à sa forme de base (« dancing » → « dance ») avec WordNet | 34 808 |
| 2e | `filter_by_frequency` | Choisit les seuils de fréquence, réutilisés par le script 2 | 9 159 |
| – | `save_lemmas` | Enregistre les mots de l'étape 2d. Pas ceux de 2e : le filtre doit pouvoir être refait dans chaque pli d'une validation croisée | – |

**Les choix**

| Choix | Pourquoi | Tableau |
|---|---|---|
| Garder les vocalises (oh, yeah, baby) | Elles distinguent les morceaux dansants : danceability de 0,604 avec « yeah », 0,521 sans | `stopwords_vocalises` |
| WordNet plutôt que Porter | Les mots restent lisibles (« baby » et non « babi ») et « general » n'est pas confondu avec « generous » | `lemmatization_comparison` |
| `min_df = 5` | Retire 74 % des mots, trop rares, mais seulement 3,3 % du texte | `min_df_choice` |
| `max_df = 0,5` | Ne retire que « go » et « know ». À 0,3, on perdrait « love » et « oh » | `max_df_choice` |

---

## Script 2 : le TF-IDF

**L'idée** : un mot pèse lourd dans une chanson s'il y est fréquent (TF) et rare dans les autres (IDF). On utilise la version de scikit-learn, un peu différente de celle du cours : voir plus bas.

| Fonction | Rôle |
|---|---|
| `load_lemmas` | Lit les mots propres du script 1 |
| `justify_max_features` | Produit le tableau qui justifie les 1 000 mots |
| `learn_tfidf` | Apprend les 1 000 mots et leurs IDF, sur le train seulement |
| `save_vectors` | Calcule le vecteur de tous les morceaux et l'enregistre |

**Pas de fuite vers le test** : les mots et leurs IDF sont appris sur le train seulement. Dans une validation croisée, il faudra appeler `learn_tfidf` sur la partie entraînement de chaque pli.

**Lignes à zéro** : 2 964 morceaux, soit les 2 958 instrumentaux et 6 morceaux chantés qui n'ont aucun des 1 000 mots.

### La formule du cours et celle de scikit-learn

Avec N = nombre de chansons, et n = nombre de chansons qui contiennent le mot :

| | Cours (exercice 7) | Notre code (scikit-learn) |
|---|---|---|
| **TF** : le mot est-il fréquent dans la chanson ? | Occurrences ÷ nombre de mots de la chanson (fréquence relative) | Occurrences (fréquence absolue) |
| **IDF** : le mot est-il rare ailleurs (spécifique) ? | log(N / n) | log((1 + N) / (1 + n)) + 1 |
| **Score** | TF × IDF | TF × IDF, puis division par la norme L2 du vecteur de la chanson |
| **Effet de la longueur de la chanson** | Annulé par la division dans le TF | Annulé par la division finale |
| **Mot présent dans toutes les chansons** | Score de 0 | Petit score, à cause du + 1 |
| **Score maximum** | **Peut dépasser 1** | **1** |

- **L'idée est la même** : un score est élevé si le mot est fréquent dans la chanson et rare dans les autres. Dans les deux cas, on raisonne au final en fréquence relative.
- **Pourquoi le score du cours peut dépasser 1** : le TF ne dépasse jamais 1, mais l'IDF n'a pas de plafond (jusqu'à 6,63 sur nos 1 000 mots). Il suffit d'un mot rare et très répété : avec la formule du cours, « rave » aurait un score de 0,80 × 5,75 = 4,60 dans *Rave After Rave*. C'est très rare : 0,08 % des scores non nuls (calcul fait à part, sur le train).
- **Pourquoi le nôtre ne le peut pas** : après la division par la norme, les carrés des scores d'une chanson s'additionnent pour donner 1. Un score de 1 veut dire que la chanson ne contient qu'un seul des 1 000 mots.
- **Pourquoi garder scikit-learn** : c'est l'outil utilisé dans l'exercice 10c du cours, et avoir tous les scores entre 0 et 1 rend les chansons faciles à comparer.

### Sur quels textes le TF-IDF apprend-il ?

Sur les **16 598 morceaux chantés du train** : les 18 952 morceaux du train, moins les 2 354 instrumentaux, qui n'ont pas de paroles. Il calcule ensuite le vecteur des 23 690 morceaux, test et instrumentaux compris.

**Et les remix et les lives ?** On les garde. Leurs paroles sont les mêmes que l'original, mais pas leur musique, donc pas forcément leur danceability. Il y a 342 copies de ce type dans le train, soit 2 % : les retirer pour apprendre le TF-IDF ne change pas l'erreur (0,1428 dans les deux cas, mesure faite à part).

### Pourquoi apprendre sur le train seulement ?

Le test sert à savoir ce que vaut le modèle sur des chansons qu'il n'a jamais vues. Il doit donc rester inconnu pendant toute la préparation, sinon il y a une fuite de données et le score n'est plus fiable.

Le TF-IDF apprend deux choses, qui dépendent des textes qu'on lui donne :

1. **les 1 000 mots gardés** : avec le test, un mot pourrait être choisi parce qu'il est fréquent dans le test ;
2. **le poids de chaque mot (IDF)** : il dépend du nombre de chansons qui contiennent le mot, donc le test influencerait tous les poids.

| Étape | Train | Test |
|---|---|---|
| Apprendre les mots et leurs poids (`fit`) | oui | **non** |
| Calculer les vecteurs (`transform`) | oui | oui |

Les chansons du test reçoivent donc un vecteur, mais avec les mots et les poids du train. Un mot du test qui n'est pas dans les 1 000 est ignoré, comme ce serait le cas pour une chanson qui sort demain.

**Pourquoi sans les instrumentaux ?** Ils n'ont aucun mot à apprendre, mais ils compteraient comme des chansons et fausseraient l'IDF, qui dépend du nombre total de textes.

### Pourquoi 1 000 mots ?

On classe les mots du plus fréquent au plus rare, et on regarde ce qu'on garde du texte si on s'arrête aux 300 premiers, aux 500 premiers, etc.

| Mots gardés | Part du texte couverte | Occurrences du mot le plus rare gardé |
|---:|---:|---:|
| 300 | 63,3 % | 1 316 |
| 500 | 72,8 % | 706 |
| **1 000** | **83,3 %** | **275** |
| 2 000 | 91,1 % | 95 |
| 9 159 (tous) | 100 % | 5 |

**Comment lire la ligne 1 000** : en gardant les 1 000 mots les plus fréquents, on garde 83,3 % du texte du train qui reste après le prétraitement (sans les mots vides ni les mots trop rares ou trop répandus, et en comptant les répétitions). Le moins fréquent de ces 1 000 mots y apparaît encore 275 fois.

Les 1 000 mots les plus fréquents couvrent l'essentiel du texte, et chacun est assez fréquent pour que le modèle apprenne dessus. En garder 2 000 doublerait la taille des vecteurs pour couvrir 8 points de plus. C'est un compromis, pas un optimum exact.

### Pourquoi des unigrammes ?

Un unigramme est un mot seul (« let »), un bigramme une suite de deux mots (« let go »). Mesure faite à part le 23/12/2026, sur les 16 598 morceaux chantés du train : TF-IDF seul, 5 plis groupés par artiste, TF-IDF réappris dans chaque pli.

| Vecteurs | RMSE, régression Ridge | RMSE, XGBoost (150 arbres) |
|---|---:|---:|
| **Unigrammes, 1 000 colonnes** | **0,1421** | **0,1419** |
| Unigrammes + bigrammes, 1 000 colonnes | 0,1425 | 0,1421 |
| Unigrammes, 2 000 colonnes | 0,1416 | 0,1415 |
| Unigrammes + bigrammes, 2 000 colonnes | 0,1418 | 0,1418 |
| Unigrammes, tous | 0,1418 | non mesuré |
| Unigrammes + bigrammes, tous | 0,1410 | non mesuré |

- **À taille égale, les bigrammes n'apportent rien** : ils font même très légèrement moins bien, car chacun prend la place d'un mot plus utile.
- **Ils aident un peu si on les garde tous** : 0,6 % d'erreur en moins, sur les 5 plis. Mais il faut alors environ 47 000 colonnes, au lieu de 9 000 pour tous les mots seuls.
- **Beaucoup répètent une information déjà présente** : les 5 bigrammes les plus fréquents sont « oh oh », « la la », « na na », « yeah yeah » et « ooh ooh ».
- **Ils sont rares** : 74 % des bigrammes n'apparaissent que dans une seule chanson, contre 49 % des mots.

---

## Fichiers de ce dossier

Chaque tableau existe en CSV et en image.

| Fichier | Contenu |
|---|---|
| `corpus_summary` | Taille, provenance, doublons et qualité du corpus |
| `words_per_document.png` | Nombre de mots par morceau |
| `stopwords_vocalises`, `lemmatization_comparison`, `min_df_choice`, `max_df_choice` | Justification des choix du prétraitement |
| `document_frequency.png` | Dans combien de morceaux apparaît chaque mot, avec les deux seuils |
| `vocabulary_reduction` | Nombre de mots différents après chaque étape |
| `max_features_choice` | Justification des 1 000 mots |

## Limites

- **L'ordre des mots est perdu**, et avec lui la négation : « not love » devient « love ».
- **Les synonymes sont des colonnes sans lien** : « start » et « begin » n'ont rien en commun pour le TF-IDF.
- **Une ligne de zéros révèle un instrumental** : une partie de ce qu'apportera le TF-IDF viendra de là.
