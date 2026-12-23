# Partie 6 : text mining des paroles

> **En bref** : un modèle ne lit pas du texte, seulement des nombres. Cette partie transforme les paroles en nombres, en deux temps. Le **prétraitement** nettoie chaque texte et le réduit à une liste de mots propres. Cette liste devient ensuite un vecteur, de deux façons différentes : le **TF-IDF** donne 1 000 poids, un par mot, et **Doc2Vec** donne 50 nombres appris par un petit réseau de neurones.

## Les trois scripts et leur rôle

| | Script 1 : `lyrics_preprocessing.py` | Script 2 : `lyrics_tfidf.py` | Script 3 : `lyrics_doc2vec.py` |
|---|---|---|---|
| **Rôle** | Préparer le texte | Compter les mots importants | Apprendre un résumé chiffré du texte |
| **Entrée** | Les paroles brutes : `data/4_common_dataset/lyrics_clean.parquet` | Les mots propres : `data/6_text_mining/lyrics_lemmas.parquet` | Les mêmes mots propres |
| **Sortie** (dans `data/6_text_mining/`) | `lyrics_lemmas.parquet` : une suite de mots par morceau | `lyrics_tfidf.parquet` : 1 000 nombres par morceau | `lyrics_doc2vec.parquet` : 50 nombres par morceau |
| **Exemple** | « I'm dancing, oh! » → `dance oh` | `dance oh` → `tfidf_dance` et `tfidf_oh` positifs, les 998 autres à 0 | `dance oh` → 50 nombres, tous différents de 0 |
| **Cours** | Exercice 6 | Exercice 7 | Exercice 8a |
| **Lancement** | `uv run python src/p6_text_mining/lyrics_preprocessing.py` (1 min 30) | `uv run python src/p6_text_mining/lyrics_tfidf.py` (15 s) | `uv run python src/p6_text_mining/lyrics_doc2vec.py` (2 min) |

Le prétraitement est séparé parce qu'il sert aux deux représentations : on peut les recalculer sans tout renettoyer. Les trois scripts portent sur les 23 690 morceaux du jeu commun : 20 732 chantés et 2 958 instrumentaux, sans texte.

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
| 2e | `filter_by_frequency` | Choisit les seuils de fréquence, réutilisés par le script 2 (et le minimum de 5 par le script 3) | 9 159 |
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
- **Pourquoi le score du cours peut dépasser 1** : le TF ne dépasse jamais 1, mais l'IDF n'a pas de plafond. Il suffit d'un mot rare et très répété dans une chanson.
- **Pourquoi le nôtre ne le peut pas** : après la division par la norme, les carrés des scores d'une chanson s'additionnent pour donner 1. Un score de 1 veut dire que la chanson ne contient qu'un seul des 1 000 mots.
- **Pourquoi garder scikit-learn** : c'est l'outil utilisé dans l'exercice 10c du cours, et avoir tous les scores entre 0 et 1 rend les chansons faciles à comparer.

### Sur quels textes le TF-IDF apprend-il ?

Sur les **16 598 morceaux chantés du train** : les 18 952 morceaux du train, moins les 2 354 instrumentaux, qui n'ont pas de paroles. Il calcule ensuite le vecteur des 23 690 morceaux, test et instrumentaux compris.

**Et les remix et les lives ?** On les garde. Leurs paroles sont les mêmes que l'original, mais pas leur musique, donc pas forcément leur danceability. Un même texte peut donc compter plusieurs fois dans l'apprentissage, mais c'est rare : 346 copies sur les 20 732 morceaux chantés (`corpus_summary`).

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

Un unigramme est un mot seul (« let »), un bigramme une suite de deux mots (« let go »). On garde des unigrammes, comme dans l'exercice 7 du cours :

- **C'est lisible** : une colonne correspond à un seul mot.
- **Les bigrammes multiplieraient les colonnes**, et chacun serait plus rare qu'un mot seul, donc plus difficile à apprendre pour le modèle.
- **Dans des paroles, beaucoup répéteraient une information déjà présente** : « la la » n'apprend rien de plus que « la ».

C'est un choix raisonné : le code ne compare pas les deux versions.

---

## Script 3 : Doc2Vec

**L'idée** : le TF-IDF compte les mots, donc « start » et « begin » n'ont rien en commun pour lui. Doc2Vec est un petit réseau de neurones qui apprend un vecteur court pour chaque chanson, en essayant de deviner les mots qu'elle contient. Deux chansons qui utilisent des mots proches reçoivent des vecteurs proches.

| Fonction | Rôle |
|---|---|
| `learn_doc2vec` | Apprend le modèle, sur les 16 598 morceaux chantés du train |
| `compute_vectors` | Calcule le vecteur de chaque texte avec le modèle appris, qui ne change plus |
| `save_vectors` | Enregistre les vecteurs de tous les morceaux |
| `fixed_hash` | Rend le résultat reproductible (voir plus bas) |

**Pas de fuite vers le test** : le modèle est appris sur le train seulement, comme le TF-IDF. Dans une validation croisée, il faudra appeler `learn_doc2vec` sur la partie entraînement de chaque pli.

**Le train passe aussi par `infer_vector`** : le modèle garde déjà un vecteur pour chaque texte du train, mais pas pour ceux du test. On recalcule donc tous les vecteurs de la même façon, pour que train et test soient comparables.

**Les instrumentaux ont des cases vides (NaN)**, et non des zéros comme avec le TF-IDF. Pour le TF-IDF, 0 veut dire « le mot est absent », ce qui est vrai. Pour Doc2Vec, 0 est une position comme une autre : ce serait une valeur inventée. XGBoost accepte les cases vides.

**Reproductible** : même avec une graine fixe, gensim part d'un point tiré avec la fonction `hash()` de Python, qui change à chaque lancement. Le script la remplace par `fixed_hash` : le relancer redonne les mêmes vecteurs.

### PV-DBOW ou PV-DM ?

Doc2Vec prolonge Word2Vec, qui donne un vecteur par mot. Il en existe deux versions, et chacune a son équivalent :

| Word2Vec | Doc2Vec | Avec `want dance night` |
|---|---|---|
| CBOW : les voisins devinent le mot | **PV-DM** (`dm=1`) : les voisins **et la chanson** devinent le mot | `want` + `night` + la chanson → `dance` |
| Skip-gram : le mot devine ses voisins | **PV-DBOW** (`dm=0`) : **la chanson** devine ses mots | la chanson → `want`, `dance`, `night` |

Attention au nom : PV-D**BOW** ressemble à C**BOW**, mais il correspond à Skip-gram.

**On utilise PV-DBOW**, alors que gensim utilise PV-DM par défaut. L'exercice 8a ne précise pas la version : il utilise donc PV-DM. Mais PV-DM repose sur les mots voisins, et on a retiré les mots vides. Dans « I want to dance with you all night », `dance` et `night` ne se suivent pas : ils ne sont voisins que dans nos lemmes. PV-DBOW ne regarde pas l'ordre des mots, donc il n'a pas ce problème.

### Pourquoi ces réglages ?

- **50 dimensions** : le train compte 16 598 textes, ce qui est peu pour un réseau de neurones. Un vecteur court demande moins d'exemples pour être bien appris.
- **20 lectures des textes** : pour la même raison, le modèle doit relire les textes plusieurs fois.
- **Mots vus au moins 5 fois** : même seuil que le TF-IDF. Le modèle connaît ainsi 12 418 mots.

Ce sont des choix raisonnés : le code ne les compare pas à d'autres valeurs.

**Différence avec le TF-IDF** : une dimension de Doc2Vec n'a pas de sens lisible, alors qu'une colonne du TF-IDF correspond à un mot.

---

## Fichiers de ce dossier

Chaque tableau existe en CSV et en image. Le script 3 n'écrit rien ici, seulement ses vecteurs dans `data/`.

| Fichier | Contenu |
|---|---|
| `corpus_summary` | Taille, provenance, doublons et qualité du corpus |
| `words_per_document.png` | Nombre de mots par morceau |
| `stopwords_vocalises`, `lemmatization_comparison`, `min_df_choice`, `max_df_choice` | Justification des choix du prétraitement |
| `document_frequency.png` | Dans combien de morceaux apparaît chaque mot, avec les deux seuils |
| `vocabulary_reduction` | Nombre de mots différents après chaque étape |
| `max_features_choice` | Justification des 1 000 mots |

## Limites

- **L'ordre des mots est perdu** avec les deux représentations, et avec lui la négation : « not love » devient « love ».
- **TF-IDF : les synonymes sont des colonnes sans lien.** « start » et « begin » n'ont rien en commun.
- **Doc2Vec : les dimensions ne s'interprètent pas**, et le modèle a besoin de beaucoup de textes pour apprendre des vecteurs fiables.
- **Les instrumentaux se repèrent tout de suite** (zéros avec le TF-IDF, cases vides avec Doc2Vec) : une partie de ce qu'apporteront ces vecteurs viendra de là.
