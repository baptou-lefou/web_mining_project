# Partie 6 : text mining des paroles

> **En bref** : un modèle ne lit pas du texte, seulement des nombres. Cette partie transforme les paroles de chaque chanson en un vecteur, de trois façons différentes, puis essaie d'aller plus loin avec BERT. Le **TF-IDF** donne 1 000 poids, un par mot. **Doc2Vec** donne 100 nombres appris par un petit réseau de neurones. Ces deux méthodes partent de mots propres, préparés par le **prétraitement**. **BERT** lit directement les phrases et donne 256 nombres. Enfin, un **BERT fine-tuné** sur nos chansons donne un seul nombre : la danceability qu'il devine à partir des paroles. Pour que ce nombre soit honnête, il est calculé par [cross-fitting](#le-cross-fitting--pourquoi-6-bert-).

## Les cinq scripts et leur rôle

| Script | Rôle | Entrée | Sortie, par morceau | Cours | Durée |
|---|---|---|---|---|---|
| 1. `lyrics_preprocessing.py` | Préparer le texte | Les paroles nettoyées (`lyrics_clean.parquet`, partie 5) | `lyrics_lemmas.parquet` : une suite de mots propres | Exercice 6 | 1 min 30 |
| 2. `lyrics_tfidf.py` | Compter les mots importants | Les mots propres | `lyrics_tfidf.parquet` : 1 000 nombres, un par mot | Exercice 7 | 15 s |
| 3. `lyrics_doc2vec.py` | Apprendre un résumé chiffré du texte | Les mots propres | `lyrics_doc2vec.parquet` : 100 nombres | Exercice 8a | 2 min |
| 4. `bert_vectors.py` | Résumer le sens des phrases | Les paroles nettoyées (et les [biographies](../biographies/README.md)) | `lyrics_bert.parquet` : 256 nombres | Exercice 8b | 10 min avec une carte graphique, biographies comprises |
| 5. `lyrics_bert_finetuned.py` | Entraîner BERT à prédire la danceability | Les paroles nettoyées et la danceability | `lyrics_bert_finetuned.parquet` : 1 nombre | Notebook `3_fine_tuning`, plus le cross-fitting | 2 h avec une carte graphique (obligatoire) |

Chaque script se lance avec `uv run python src/p6_text_mining/<script>`, et les sorties vont dans `data/6_text_mining/`.

**Un exemple** avec « I'm dancing, oh! » :
- le prétraitement donne `dance oh` ;
- le TF-IDF donne un nombre positif pour `tfidf_dance` et `tfidf_oh`, et 0 pour les 998 autres mots ;
- Doc2Vec donne 100 nombres, calculés à partir de `dance oh` ;
- BERT donne 256 nombres, calculés à partir de la phrase entière ;
- le BERT fine-tuné lit la même phrase et donne un seul nombre : la danceability qu'il devine.

Le prétraitement est séparé parce qu'il sert au TF-IDF et à Doc2Vec : on peut les recalculer sans tout renettoyer. Les cinq scripts portent sur les 26 319 morceaux du jeu commun : 23 427 chantés et 2 892 instrumentaux, sans texte.

### Quels fichiers peut-on relire dans une validation croisée ?

| Fichier | Relisible ? | Pourquoi |
|---|---|---|
| `lyrics_lemmas.parquet` | oui | Les mots propres d'une chanson ne dépendent que d'elle |
| `lyrics_tfidf.parquet` | **non** | Les 1 000 mots et leurs IDF sont appris sur tout le train |
| `lyrics_doc2vec.parquet` | **non** | Le réseau de neurones est appris sur tout le train |
| `lyrics_bert.parquet` | oui | Le modèle est déjà entraîné : il n'apprend rien sur nos chansons |
| `lyrics_bert_finetuned.parquet` | oui | Chaque chanson a été prédite par un BERT qui ne l'a jamais vue ([explication](#le-cross-fitting--pourquoi-6-bert-)) |

**Pourquoi ne pas prendre seulement les lignes du pli ?** Parce que les nombres eux-mêmes ont été calculés avec tout le train, donc aussi avec les chansons qu'on veut évaluer. C'est comme des notes exprimées en écart à la moyenne de la classe : si on retire 5 élèves du tableau, leurs notes ont quand même compté dans la moyenne.

**Ce qu'on fait à la place** : l'expérience de la partie 8 (`baseline_vs_texts.py`) relit les mots propres, puis réapprend la méthode sur la partie entraînement de chaque pli, avec `learn_tfidf()` et `learn_doc2vec()`. Elle n'évalue donc jamais un modèle avec `lyrics_tfidf.parquet` ni `lyrics_doc2vec.parquet`. Ces deux fichiers servent à explorer les vecteurs, par exemple pour voir les mots importants d'une chanson. Pour BERT, elle relit directement `lyrics_bert.parquet` et `lyrics_bert_finetuned.parquet`. Quand on réduit un vecteur avec une PCA, la PCA apprend elle aussi sur les chansons : elle est refaite dans chaque pli.

---

## Script 1 : le prétraitement

| Étape | Fonction | Ce qu'elle fait | Mots différents (train) |
|---|---|---|---:|
| – | – | Texte brut, coupé aux espaces | 122 412 |
| 1 | `describe_corpus` | Décrit le corpus : taille, provenance, doublons, qualité. Ne change rien | – |
| 2a | `normalize_text` | Minuscules, contractions développées (« can't » → « can not »), ponctuation, chiffres et alphabets non latins retirés | 47 037 |
| 2b | `nltk.word_tokenize` | Coupe le texte en mots (fonction de la bibliothèque nltk) | 47 033 |
| 2c | `remove_stopwords` | Retire les mots vides (the, you, and…) et les lettres seules | 46 870 |
| – | `justify_extra_stopwords` | Compte les chansons qui contiennent les 3 mots vides ajoutés. Ne change rien | – |
| 2d | `lemmatize_documents` | Ramène chaque mot à sa forme de base (« dancing » → « dance ») avec WordNet | 36 463 |
| 2e | `justify_frequency` | Choisit les seuils de fréquence, réutilisés par le script 2 (et le minimum de 5 par le script 3) | 9 877 |
| 3 | `show_frequent_words` | Compare les mots les plus fréquents avant et après, et dessine le nuage. Ne change rien | – |
| – | `save_lemmas` | Enregistre les mots de l'étape 2d. Pas ceux de 2e : le filtre doit pouvoir être refait dans chaque pli d'une validation croisée | – |

**Les choix** : la fonction `justify_frequency` produit les tableaux qui montrent d'où viennent les deux seuils. Elle ne change pas les mots enregistrés.

| Choix | Pourquoi | Tableau |
|---|---|---|
| `would`, `could` et `us` ajoutés aux mots vides | Ce sont des mots grammaticaux absents de la liste de nltk. « I'd » devient « i would » quand on développe les contractions | `extra_stopwords` |
| WordNet plutôt que Porter | Les mots restent lisibles (« baby » et non « babi ») | – |
| `min_df = 5` | Retire 73 % des mots, trop rares, mais seulement 3,1 % du texte | `min_df_choice` |
| `max_df = 0,5` | Ne retire que « go » et « know ». À 0,3, on perdrait « love » et « oh » | `max_df_choice` |

### Quels mots reste-t-il après le prétraitement ?

Les 10 mots les plus fréquents dans les chansons du train (les 15 premiers sont dans `frequent_words`) :

| Rang | Avant | Occurrences | Après | Occurrences |
|---:|---|---:|---|---:|
| 1 | the | 185 469 | get | 43 673 |
| 2 | i | 168 230 | go | 41 464 |
| 3 | you | 156 466 | oh | 39 101 |
| 4 | to | 100 262 | love | 35 031 |
| 5 | and | 99 922 | know | 33 744 |
| 6 | a | 89 476 | like | 29 407 |
| 7 | me | 73 352 | want | 27 479 |
| 8 | my | 68 855 | yeah | 24 203 |
| 9 | in | 60 876 | come | 22 342 |
| 10 | it | 56 995 | say | 20 388 |

- **Avant** : seulement des mots grammaticaux (« the », « I », « you »), qu'on trouve dans n'importe quel texte.
- **Après** : le vocabulaire des chansons apparaît (« love », « oh », « want »).
- **« go » et « know »** sont encore là, car le tableau est fait avant le filtre par fréquence. Le TF-IDF les retire ensuite : ils sont dans plus de la moitié des chansons.

![Les 50 mots les plus fréquents après le prétraitement](word_cloud.png)

Plus un mot est grand, plus il est fréquent. La couleur ne veut rien dire.

---

## Script 2 : le TF-IDF

**L'idée** : un mot pèse lourd dans une chanson s'il y est fréquent (TF) et rare dans les autres (IDF). C'est la formule de l'exercice 7 du cours : voir plus bas.

| Fonction | Rôle |
|---|---|
| `load_lemmas` | Lit les mots propres du script 1 |
| `justify_max_features` | Produit le tableau et la figure qui justifient les 1 000 mots |
| `learn_tfidf` | Apprend les 1 000 mots et leurs IDF, sur le train seulement |
| `compute_tfidf` | Calcule le poids de chaque mot dans chaque chanson |
| `save_vectors` | Enregistre le vecteur de tous les morceaux |

**Pas de fuite vers le test** : les mots et leurs IDF sont appris sur le train seulement. Dans une validation croisée, l'expérience `baseline_vs_texts.py` rappelle `learn_tfidf` sur la partie entraînement de chaque pli.

**Lignes sans information** : les 2 892 instrumentaux n'ont aucun mot, leurs cases sont donc vides. 6 morceaux chantés ne contiennent aucun des 1 000 mots : ils ont des zéros partout.

### La formule

C'est celle de l'exercice 7 du cours. Le poids d'un mot dans une chanson est le produit de deux nombres :

| | Calcul | La question |
|---|---|---|
| **TF** | Occurrences du mot ÷ nombre de mots de la chanson | Le mot est-il fréquent dans cette chanson ? |
| **IDF** | ln(nombre de chansons ÷ nombre de chansons qui contiennent le mot) | Le mot est-il rare ailleurs ? |
| **Poids** | TF × IDF | Le mot est-il typique de cette chanson ? |

**Un exemple** : *Just Dance*, de Lady Gaga, compte 251 mots après le prétraitement, et *dance* y revient 35 fois.
- TF = 35 ÷ 251 = 0,139 ;
- *dance* apparaît dans 1 374 des 18 678 chansons du train (7,4 %), donc IDF = ln(18 678 ÷ 1 374) = 2,61 ;
- poids = 0,139 × 2,61 = 0,364. C'est le plus grand poids de cette chanson.

- **Pourquoi diviser par le nombre de mots ?** Le TF est une **fréquence relative**. Un mot répété 35 fois ne compte pas autant dans une chanson de 500 mots que dans une chanson de 251 mots. Sans cette division, les longues chansons auraient de plus grands poids, seulement parce qu'elles sont longues.
- **Un mot présent dans toutes les chansons aurait un poids de 0**, car ln(1) = 0. Ici, cela n'arrive pas : les mots présents dans plus de la moitié des chansons sont déjà retirés.
- **Dans le code** : `CountVectorizer` compte les mots, puis `learn_tfidf` calcule l'IDF et `compute_tfidf` fait la division et le produit.

### Sur quels textes le TF-IDF apprend-il ?

Sur les **18 678 morceaux chantés du train** : les 21 055 morceaux du train, moins les 2 377 instrumentaux, qui n'ont pas de paroles. Il calcule ensuite le vecteur des 26 319 morceaux, test et instrumentaux compris.

**Et les remix et les lives ?** On les garde. Leurs paroles sont les mêmes que l'original, mais pas leur musique, donc pas forcément leur danceability. Un même texte peut donc compter plusieurs fois dans l'apprentissage, mais c'est rare : 387 copies sur les 23 427 morceaux chantés (`corpus_summary`).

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
| 300 | 62,7 % | 1 441 |
| 500 | 72,1 % | 793 |
| **1 000** | **82,7 %** | **305** |
| 2 000 | 90,7 % | 110 |
| 9 877 (tous) | 100 % | 5 |

![Part du texte couverte selon le nombre de mots gardés](tfidf_coverage.png)

**Comment lire la ligne 1 000** : en gardant les 1 000 mots les plus fréquents, on garde 82,7 % du texte du train qui reste après le prétraitement (sans les mots vides ni les mots trop rares ou trop répandus, et en comptant les répétitions). Le moins fréquent de ces 1 000 mots y apparaît encore 305 fois.

Les 1 000 mots les plus fréquents couvrent l'essentiel du texte, et chacun est assez fréquent pour que le modèle apprenne dessus. En garder 2 000 doublerait la taille des vecteurs pour couvrir 8 points de plus. C'est un compromis, pas un optimum exact.

### Pourquoi des unigrammes ?

Un unigramme est un mot seul (« let »), un bigramme une suite de deux mots (« let go »). On garde des unigrammes, comme dans l'exercice 7 du cours :

- **C'est lisible** : une colonne correspond à un seul mot.
- **Les bigrammes multiplieraient les colonnes**, et chacun serait plus rare qu'un mot seul, donc plus difficile à apprendre pour le modèle.
- **Dans des paroles, beaucoup répéteraient une information déjà présente** : « la la » n'apprend rien de plus que « la ».

C'est un choix raisonné : le code ne compare pas les deux versions.

### Peut-on résumer ces 1 000 colonnes ?

Oui, avec une **SVD tronquée**, aussi appelée LSA. Elle résume les 1 000 mots en quelques colonnes, en regroupant ceux qui apparaissent dans les mêmes chansons. Cette méthode n'est pas dans le cours : la [documentation de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) la conseille pour réduire un TF-IDF.

- **Pourquoi pas une PCA ?** Les deux méthodes se ressemblent beaucoup, mais la PCA commence par centrer les données. Les zéros du TF-IDF (« ce mot est absent ») deviendraient alors d'autres nombres. La SVD, elle, garde les zéros.
- **Ce qu'on perd** : une colonne du TF-IDF est un mot, donc on sait ce qu'elle veut dire. XGBoost peut demander « la chanson contient-elle le mot *dance* ? ». Une colonne de la SVD mélange plusieurs mots, et cette question n'est plus possible. [Grinsztajn et al. (2022)](https://arxiv.org/abs/2207.08815) montrent, sur d'autres données, que les modèles à base d'arbres perdent leur avantage quand on mélange les colonnes.

Les deux versions sont donc comparées dans la [partie 8](../../8_experiments/README.md#quelle-version-de-chaque-texte-garder-) (`baseline_vs_texts.py`). Le script d'ici enregistre seulement les 1 000 mots.

---

## Script 3 : Doc2Vec

**L'idée** : le TF-IDF compte les mots, donc « start » et « begin » n'ont rien en commun pour lui. Doc2Vec est un petit réseau de neurones qui apprend un vecteur court pour chaque chanson, en essayant de deviner les mots qu'elle contient. Deux chansons qui utilisent des mots proches reçoivent des vecteurs proches.

| Fonction | Rôle |
|---|---|
| `learn_doc2vec` | Apprend le modèle, sur les 18 678 morceaux chantés du train. Donne 100 nombres, ou la taille qu'on lui demande |
| `compute_vectors` | Calcule le vecteur de chaque texte avec le modèle appris, qui ne change plus |
| `save_vectors` | Enregistre les vecteurs de tous les morceaux |
| `fixed_hash` | Rend le résultat reproductible (voir plus bas) |

**Pas de fuite vers le test** : le modèle est appris sur le train seulement, comme le TF-IDF. Dans une validation croisée, l'expérience `baseline_vs_texts.py` rappelle `learn_doc2vec` sur la partie entraînement de chaque pli.

**Le train passe aussi par `infer_vector`** : le modèle garde déjà un vecteur pour chaque texte du train, mais pas pour ceux du test. On recalcule donc tous les vecteurs de la même façon, pour que train et test soient comparables.

**Les instrumentaux ont des cases vides (NaN)**, comme avec le TF-IDF. Des zéros seraient trompeurs : pour Doc2Vec, 0 est une position comme une autre, ce serait donc une valeur inventée. XGBoost accepte les cases vides.

**Reproductible** : même avec une graine fixe, gensim part d'un point tiré avec la fonction `hash()` de Python, qui change à chaque lancement. Le script la remplace par `fixed_hash` : le relancer redonne les mêmes vecteurs.

### PV-DBOW ou PV-DM ?

Doc2Vec prolonge Word2Vec, qui donne un vecteur par mot. Il en existe deux versions, et chacune a son équivalent :

| Word2Vec | Doc2Vec | Avec `want dance night` |
|---|---|---|
| CBOW : les voisins devinent le mot | **PV-DM** (`dm=1`) : les voisins **et la chanson** devinent le mot | `want` + `night` + la chanson → `dance` |
| Skip-gram : le mot devine ses voisins | **PV-DBOW** (`dm=0`) : **la chanson** devine ses mots | la chanson → `want`, `dance`, `night` |

Attention au nom : PV-D**BOW** ressemble à C**BOW**, mais il correspond à Skip-gram.

**On utilise PV-DBOW**, alors que gensim utilise PV-DM par défaut. L'exercice 8a ne précise pas la version : il utilise donc PV-DM. Mais PV-DM repose sur les mots voisins, et on a retiré les mots vides. Dans « I want to dance with you all night », `dance` et `night` ne se suivent pas : ils ne sont voisins que dans nos lemmes. PV-DBOW ne regarde pas l'ordre des mots, donc il n'a pas ce problème. La [partie 8](../../8_experiments/README.md) a comparé les deux : à taille égale, PV-DBOW fait moins d'erreur sur les 5 plis.

### Pourquoi ces réglages ?

- **100 dimensions** : c'est la valeur par défaut de gensim, donc un point de départ. La [partie 8](../../8_experiments/README.md#quelle-version-de-chaque-texte-garder-) essaie ensuite des vecteurs de plus en plus courts, et garde 6 nombres.
- **20 lectures des textes** : le train compte 18 678 textes, ce qui est peu pour un réseau de neurones. Le modèle doit donc les relire plusieurs fois.
- **Mots vus au moins 5 fois** : même seuil que le TF-IDF. Le modèle connaît ainsi 13 197 mots.

Le nombre de dimensions est testé dans la partie 8. Les deux autres réglages sont des choix raisonnés : le code ne les compare pas à d'autres valeurs.

**Différence avec le TF-IDF** : une dimension de Doc2Vec n'a pas de sens lisible, alors qu'une colonne du TF-IDF correspond à un mot.

---

## Script 4 : BERT

**L'idée** : le TF-IDF et Doc2Vec travaillent sur une liste de mots. BERT lit les phrases : le sens d'un mot dépend de ceux qui l'entourent. On utilise un modèle de type **SBERT**, comme dans l'exercice 8b : une version de BERT entraînée pour que deux textes de sens proche aient des vecteurs proches.

| Fonction | Rôle |
|---|---|
| `load_lyrics` | Lit les paroles nettoyées de chaque morceau (partie 5) |
| `load_biographies` | Lit la biographie de chaque artiste ([README des biographies](../biographies/README.md)) |
| `justify_model` | Produit le tableau qui justifie le choix du modèle |
| `save_vectors` | Calcule le vecteur de chaque texte avec le modèle, puis les enregistre. Elle sert deux fois : pour les paroles, puis pour les biographies |

**Il lit les phrases, pas les lemmes** : il a besoin des mots vides, de l'ordre des mots et de la ponctuation. Avec les lemmes, « I do not love you » deviendrait « love ».

**Pas de fuite vers le test** : le modèle est déjà entraîné, et on ne le modifie pas. Il n'apprend rien sur nos morceaux. Contrairement au TF-IDF et à Doc2Vec, il n'y a donc rien à réapprendre dans chaque pli d'une validation croisée.

**Les instrumentaux ont des cases vides (NaN)**, comme avec Doc2Vec.

**Sur une carte graphique, le calcul se fait sur 16 bits au lieu de 32** (`model.half()`) : c'est plus rapide et le modèle prend deux fois moins de mémoire. Chaque nombre garde environ 3 chiffres significatifs, ce qui suffit pour comparer des textes. Sur un processeur, le calcul reste sur 32 bits.

**Calculé une seule fois** : si `lyrics_bert.parquet` existe déjà, le script ne refait que le tableau. Pour recalculer les vecteurs, il faut supprimer ce fichier.

### Pourquoi `modernbert-embed-base` ?

Un modèle BERT ne lit qu'un nombre limité de **tokens** et ignore la suite. Un token est un mot ou un morceau de mot.

| Modèle | Tokens lus au maximum | Chansons coupées | Texte ignoré |
|---|---:|---:|---:|
| `all-MiniLM-L6-v2` (exercice 8b) | 256 | 63,2 % | 34,8 % |
| **`modernbert-embed-base`** (retenu) | **8 192** | **1 seule** | **0,0 %** |

- **Avec le modèle du cours**, 63 % des chansons seraient coupées, et plus d'un tiers des paroles serait perdu.
- **ModernBERT lit la chanson en entier et en une seule fois** : le refrain et les couplets sont compris ensemble. Une seule chanson, très longue, dépasse sa limite.
- **En échange, il est plus gros** : 22 couches au lieu de 6. Une carte graphique est donc conseillée. Le script l'utilise tout seul s'il en trouve une.

Ses auteurs demandent d'ajouter `search_document: ` devant chaque texte, car il a été entraîné ainsi. Le script le fait (`PREFIX`).

### Pourquoi passer de 768 à 256 dimensions ?

Le modèle décrit chaque chanson avec 768 nombres. On ne garde que les **256 premiers** (option `truncate_dim`), pour limiter le surapprentissage et se rapprocher de la taille des vecteurs Doc2Vec.

1. **Le modèle est prévu pour.** Il a été entraîné avec la méthode *Matryoshka*, du nom des poupées russes : l'essentiel de l'information est placé dans les premiers nombres, et les suivants ajoutent des détails. 256 est la taille réduite choisie par ses auteurs, pas une valeur prise au hasard. Avec un modèle ordinaire, couper le vecteur ferait perdre de l'information sans contrôle.
2. **On perd peu.** Dans les [tests de ses auteurs](https://huggingface.co/nomic-ai/modernbert-embed-base), le score moyen passe de 62,6 avec 768 dimensions à 61,2 avec 256.
3. **Moins de colonnes, moins de surapprentissage.** Le train compte 21 055 morceaux. Avec 768 colonnes, cela fait 27 morceaux par colonne, contre 82 avec 256. Le modèle a donc moins d'occasions de retenir des détails propres au train, et il s'entraîne plus vite.
4. **C'est cohérent avec Doc2Vec.** Dans nos expériences (partie 8), Doc2Vec fait mieux avec 6 nombres que le TF-IDF avec 1 000 colonnes : un vecteur court peut suffire. Avec 256 dimensions, BERT est aussi plus proche de la taille de Doc2Vec, ce qui rend leur comparaison plus juste.
5. **Aucune fuite possible.** On garde simplement les premiers nombres : rien n'est appris sur nos données. Une PCA réduit aussi la taille, mais elle apprend sur les chansons : il faut la refaire dans chaque pli. C'est ce que fait l'expérience `baseline_vs_texts.py` de la [partie 8](../../8_experiments/README.md), pour voir si réduire encore ces 256 nombres aide.
6. **Un fichier trois fois plus petit**, donc plus facile à partager sur GitHub.

**Ce que dit la littérature** sur la taille des vecteurs :

| Article | Résultat |
|---|---|
| [Yin et Shen, 2018](https://arxiv.org/abs/1812.04224) | Pour des vecteurs de mots, il existe une taille optimale. C'est un compromis : trop peu de dimensions perd de l'information (biais), trop de dimensions ajoute du bruit (variance, la part de l'erreur liée au surapprentissage) |
| [Raunak, 2017](https://arxiv.org/abs/1708.03629) | Réduire de moitié des vecteurs de mots, avec une PCA suivie d'une correction, donne des résultats similaires et le plus souvent meilleurs |
| [Kusupati et al., 2022](https://arxiv.org/abs/2205.13147) | La méthode *Matryoshka* permet des vecteurs jusqu'à 14 fois plus courts sans perdre en précision, pour classer des images |

Ces articles ne portent pas sur des paroles de chansons : ils justifient l'idée de réduire, pas le nombre exact de 256.

Après la coupe, chaque vecteur est ramené à une longueur de 1 (`normalize_embeddings`), pour que toutes les chansons soient comparables.

**À ne pas confondre** : les 256 **tokens** du modèle du cours limitent le texte lu, alors que nos 256 **dimensions** sont la taille du résultat. ModernBERT lit toute la chanson, puis la résume en 256 nombres.

C'est un choix raisonné : le code ne compare pas 256 et 768 dimensions. Réduire ne rend pas le calcul de BERT plus rapide, car la coupe se fait à la fin.

---

## Script 5 : BERT fine-tuné

**L'idée** : dans le script 4, BERT ne sait pas ce qu'est la danceability. Ici, on continue son entraînement sur nos chansons : c'est le **fine-tuning**. BERT lit des paroles, devine la danceability, on mesure son erreur, on le corrige un peu, et on recommence. Chaque chanson est ensuite résumée par **un seul nombre** : la danceability que BERT devine en lisant ses paroles (`bert_finetuned`).

| Fonction | Rôle |
|---|---|
| `load_songs` | Lit les paroles et la danceability, et coupe chaque texte en tokens |
| `make_batches` | Regroupe les chansons par lots de 16, de longueur proche (moins quand elles sont longues) |
| `read_batch` | Fait lire un lot à BERT, qui renvoie un nombre par chanson |
| `predict` | Fait deviner à BERT la danceability de chansons, sans le corriger |
| `train_bert` | Fine-tune un BERT, et garde son meilleur passage |
| `load_previous` | Relit les résultats déjà enregistrés, pour reprendre un calcul interrompu |
| `finetune_all` | Entraîne les 6 BERT l'un après l'autre, et enregistre les prédictions |

### Le cross-fitting : pourquoi 6 BERT ?

**Le cross-fitting** consiste à entraîner plusieurs fois le même modèle, pour que chaque chanson reçoive son score d'un BERT **qui ne l'a jamais vue**.

#### Le problème, avec un seul BERT

XGBoost a besoin du score de toutes les chansons, y compris celles du train, puisque c'est sur elles qu'il apprend. Or un BERT entraîné sur tout le train connaît déjà la danceability de ces chansons : il les devine trop bien. Nos courbes le montrent. Au troisième passage, BERT se trompe en moyenne de 0,118 sur les chansons qu'il apprend, contre 0,132 sur celles mises de côté.

Cela crée deux problèmes :
- **XGBoost ferait trop confiance à BERT.** Il apprendrait avec un BERT qui se trompe peu, alors que BERT se trompe plus sur des chansons nouvelles ;
- **La validation croisée serait trop optimiste.** XGBoost n'a pas vu le pli évalué, mais BERT, si. Son score contient donc déjà un peu la réponse.

C'est comme un élève qui révise avec les corrigés : sa note sur ces exercices ne dit pas son vrai niveau. Il faut lui donner des exercices qu'il n'a jamais vus.

#### La solution, en un schéma

![Schéma du cross-fitting : chaque BERT devine le groupe de chansons qu'il n'a pas appris](cross_fitting.png)

1. Le train est coupé en 5 plis, groupés par artiste. Ce sont exactement ceux de la validation croisée de la partie 8.
2. **BERT 1 à 5** : chacun s'entraîne sur 4 plis, puis devine la danceability des chansons du pli qui manque (la case bleue).
3. **BERT 6** s'entraîne sur tout le train, puis devine le test.
4. On met ces prédictions bout à bout : c'est la dernière ligne du schéma. Chaque chanson a donc **un seul score**, donné par un seul BERT. On ne fait pas de moyenne, et on ne choisit pas « le meilleur » BERT.

**Un exemple** : « Rolling in the Deep », d'Adele, est dans le pli 3. Son score vient donc du BERT 3, qui n'a lu aucune chanson d'Adele. Il devine 0,57, et la vraie danceability est de 0,73.

#### Ce que ça change

| | Avec un seul BERT | Avec le cross-fitting |
|---|---|---|
| Score d'une chanson du train | Donné par un BERT qui connaît déjà la réponse | Donné par un BERT qui n'a jamais vu la chanson |
| Score d'une chanson du test | Donné par un BERT qui n'a jamais vu la chanson | Pareil |
| Ce que XGBoost apprend | À trop croire BERT | À quel point BERT se trompe vraiment |
| Validation croisée | Trop optimiste | Honnête : on peut comparer ce texte aux autres |
| Prix à payer | 1 entraînement | 6 entraînements, environ 2 heures |

**Est-ce que ça marche ?** Oui : BERT se trompe presque autant sur le train (0,1329 en moyenne sur les cinq plis) que sur le test (0,1349). XGBoost apprend donc avec des scores à peu près aussi fiables que ceux qu'il recevra sur le test.

**Et dans le cours ?** Le notebook `3_fine_tuning` entraîne BERT une seule fois sur le train, puis mesure le résultat sur le test. C'est honnête aussi, car le test reste nouveau. Mais on n'a alors pas de validation croisée fiable, et on en a besoin ici : elle sert à comparer les textes entre eux sans regarder le test.

**Le vocabulaire** : donner les prédictions d'un modèle à un autre modèle s'appelle le *stacking*. Le *cross-fitting* est la façon de calculer ces prédictions sans tricher. [Chernozhukov et al. (2016)](https://arxiv.org/abs/1608.00060) appellent ainsi le découpage en plis qu'ils utilisent pour éviter le surapprentissage.

**À la fin, il reste un seul modèle : le BERT 6**, enregistré dans `data/6_text_mining/bert_finetuned_model/`. Il est trop gros pour GitHub (environ 600 Mo), donc il reste sur le PC qui l'a entraîné. Les cinq autres ne servent qu'à préparer la colonne, et ne sont pas gardés.

### Pourquoi donner un score à XGBoost, et pas le nouveau vecteur ?

Le fine-tuning modifie aussi le vecteur que BERT produit pour chaque chanson. On aurait pu donner ce nouveau vecteur à XGBoost, comme dans le script 4. On ne l'a pas fait, pour trois raisons :

1. **Les vecteurs de BERT différents ne se mélangent pas.** Chaque BERT s'entraîne sur d'autres chansons, donc il range l'information à sa façon : la 12e case n'a pas le même sens d'un BERT à l'autre. Mis dans une même table, ces vecteurs n'auraient pas de sens commun. La danceability prédite, elle, a le même sens pour les six. Dans le cours, on donne bien le vecteur, mais il vient d'un seul BERT.
2. **Un seul BERT pour toutes les chansons ne serait pas honnête.** Ses vecteurs seraient comparables, mais il aurait déjà vu la danceability de tout le train. Ses vecteurs y contiendraient une partie de la réponse : XGBoost leur ferait trop confiance, et la validation croisée serait faussée.
3. **Un nombre résume déjà ce que BERT a appris.** Le fine-tuning ne lui apprend qu'une chose : prédire la danceability. Une colonne au lieu de 256, c'est aussi moins de risque de surapprentissage, et un résultat facile à lire.

**La littérature va dans ce sens.** [Shi et al. (2021)](https://arxiv.org/abs/2111.02705) comparent plusieurs façons de combiner un modèle de langue et des modèles de tableaux, sur 18 jeux de données (score moyen, plus haut = mieux) :

| Ce qu'on donne au modèle de tableaux | Score moyen |
|---|---:|
| Le vecteur d'un modèle non fine-tuné (notre script 4) | 0,593 |
| Le vecteur d'un modèle fine-tuné | 0,638 |
| Les prédictions d'un modèle fine-tuné (*stacking*, l'idée de notre script 5) | 0,684 |

Ces chiffres sont à lire avec prudence : leurs données sont différentes, et leur *stacking* combine aussi un modèle qui lit les colonnes du tableau. Notre code ne teste pas le vecteur fine-tuné.

### Pourquoi ces réglages ?

| Réglage | Valeur | Pourquoi |
|---|---|---|
| Vitesse d'apprentissage | 0,00002 | De petites corrections : une vitesse plus grande peut faire oublier à BERT ce qu'il sait de la langue ([Sun et al., 2019](https://arxiv.org/abs/1905.05583)) |
| Départ progressif | 10 % des corrections | La vitesse monte peu à peu, puis redescend : même réglage que Sun et al. |
| Passages sur les chansons | 3 au maximum | Les auteurs de BERT conseillent 2 à 4 passages ([Devlin et al., 2019](https://arxiv.org/abs/1810.04805)) |
| Chansons par lot | 16 | Aussi une valeur conseillée par les auteurs de BERT |
| Couches figées | 11 sur 22 | Tout entraîner dépasse la mémoire de la carte graphique (6 Go). Avec moins de couches à corriger, BERT risque aussi moins d'apprendre les chansons par cœur |
| Longueur lue | 8 192 tokens | La limite du modèle : toutes les chansons sont lues en entier, sauf une |
| Mémoire utilisée | 85 % de la carte au maximum | Au-delà, le surplus passe par la mémoire du PC, et l'entraînement devient beaucoup plus lent |

**Comment choisir le meilleur passage ?** À force de relire les mêmes chansons, BERT finit par les apprendre par cœur. On met donc de côté 10 % des artistes d'entraînement, et on garde le passage où BERT se trompe le moins sur eux. Ces artistes viennent toujours des chansons d'entraînement, **jamais du pli à prédire ni du test**.

### Résultats de BERT seul, sans XGBoost

Chaque BERT est évalué sur les chansons qu'il n'a jamais vues. Pour comparer, la colonne « sans modèle » donne l'erreur si on prédit la même valeur pour toutes les chansons : la danceability moyenne du train.

| BERT | Prédit | Chansons prédites | RMSE | RMSE sans modèle | R² | Passage gardé |
|---|---|---:|---:|---:|---:|---:|
| 1 | pli 1 | 4 294 | 0,1317 | 0,1665 | 0,373 | 1 |
| 2 | pli 2 | 3 736 | 0,1336 | 0,1661 | 0,349 | 1 |
| 3 | pli 3 | 3 640 | 0,1352 | 0,1667 | 0,336 | 1 |
| 4 | pli 4 | 3 627 | 0,1301 | 0,1630 | 0,359 | 2 |
| 5 | pli 5 | 3 381 | 0,1337 | 0,1682 | 0,366 | 2 |
| **6** | **test** | **4 749** | **0,1349** | **0,1642** | **0,326** | **1** |

- **Les paroles en disent long sur la danceability** : sans connaître le genre ni la durée, BERT explique environ un tiers des différences entre les chansons (R² de 0,33 à 0,37).
- **Le résultat tient sur le test** : la RMSE y est de 0,1349, contre 0,1329 en moyenne sur les cinq plis.
- **Trois passages suffisent.** L'erreur d'entraînement baisse à chaque passage (0,139, puis 0,127, puis 0,118 en moyenne), mais l'erreur de validation ne bouge presque plus (0,132, puis 0,131, puis 0,132). BERT commence donc à apprendre les chansons par cœur.

![Erreur de chaque BERT à chaque passage](bert_finetuned_curves.png)

Ce que ce score apporte à XGBoost est mesuré dans la [partie 8](../../8_experiments/README.md).

**Si le calcul s'arrête**, il suffit de relancer le script : les résultats sont enregistrés après chaque BERT, et ceux qui sont déjà faits ne sont pas recalculés. Pour tout refaire, il faut supprimer `lyrics_bert_finetuned.parquet`.

---

## Fichiers de ce dossier

Chaque tableau existe en CSV et en image. Le script 3 n'écrit rien ici, seulement ses vecteurs dans `data/`.

| Fichier | Contenu |
|---|---|
| `corpus_summary` | Taille, provenance, doublons et qualité du corpus |
| `words_per_document.png` | Nombre de mots par morceau |
| `min_df_choice`, `max_df_choice` | Justification des deux seuils de fréquence |
| `document_frequency.png` | Dans combien de morceaux apparaît chaque mot, avec les deux seuils |
| `vocabulary_reduction` | Nombre de mots différents après chaque étape |
| `extra_stopwords` | Nombre de chansons qui contiennent les 3 mots vides ajoutés |
| `frequent_words` | Les 15 mots les plus fréquents avant et après le prétraitement |
| `word_cloud.png` | Nuage des 50 mots les plus fréquents après le prétraitement |
| `max_features_choice` | Justification des 1 000 mots du TF-IDF |
| `tfidf_coverage.png` | La même chose en image : part du texte couverte selon le nombre de mots gardés |
| `bert_model_choice` | Justification du modèle BERT : texte ignoré selon la limite de tokens |
| `bert_finetuned_scores` | Erreur de chacun des 6 BERT fine-tunés sur les chansons qu'il n'a jamais vues |
| `bert_finetuned_curves` | Erreur de chaque BERT à chaque passage, et passage gardé (tableau et figure) |
| `cross_fitting.png` | Schéma du cross-fitting : ce que chaque BERT apprend, et ce qu'il devine |

## Limites

- **TF-IDF et Doc2Vec : l'ordre des mots est perdu**, et avec lui la négation : « not love » devient « love ».
- **TF-IDF : les synonymes sont des colonnes sans lien.** « start » et « begin » n'ont rien en commun.
- **Doc2Vec : les dimensions ne s'interprètent pas**, et le modèle a besoin de beaucoup de textes pour apprendre des vecteurs fiables.
- **BERT : les dimensions ne s'interprètent pas non plus**, et le modèle a été entraîné sur des textes courants, pas sur des paroles de chansons.
- **Les instrumentaux se repèrent tout de suite** (leurs cases sont vides) : une partie de ce qu'ils apportent vient de là.
- **BERT fine-tuné : une petite limite reste en validation croisée, même avec le cross-fitting.** Les BERT qui ont prédit les chansons d'entraînement ont appris, entre autres, sur celles du pli évalué. Le test n'est pas concerné. Pour l'éviter, il faudrait refaire des plis dans chaque pli, donc entraîner beaucoup plus de BERT.
