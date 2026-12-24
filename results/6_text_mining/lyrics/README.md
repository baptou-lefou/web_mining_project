# Partie 6 : text mining des paroles

> **En bref** : un modèle ne lit pas du texte, seulement des nombres. Cette partie transforme les paroles de chaque chanson en un vecteur, de trois façons différentes. Le **TF-IDF** donne 1 000 poids, un par mot. **Doc2Vec** donne 50 nombres appris par un petit réseau de neurones. Ces deux méthodes partent de mots propres, préparés par le **prétraitement**. **BERT** lit directement les phrases et donne 256 nombres.

## Les quatre scripts et leur rôle

| Script | Rôle | Entrée | Sortie, par morceau | Cours | Durée |
|---|---|---|---|---|---|
| 1. `lyrics_preprocessing.py` | Préparer le texte | Les paroles brutes (`lyrics_clean.parquet`, partie 4) | `lyrics_lemmas.parquet` : une suite de mots propres | Exercice 6 | 1 min 30 |
| 2. `lyrics_tfidf.py` | Compter les mots importants | Les mots propres | `lyrics_tfidf.parquet` : 1 000 nombres, un par mot | Exercice 7 | 15 s |
| 3. `lyrics_doc2vec.py` | Apprendre un résumé chiffré du texte | Les mots propres | `lyrics_doc2vec.parquet` : 50 nombres | Exercice 8a | 2 min |
| 4. `lyrics_bert.py` | Résumer le sens des phrases | Les paroles brutes | `lyrics_bert.parquet` : 256 nombres | Exercice 8b | 7 min avec une carte graphique |

Chaque script se lance avec `uv run python src/p6_text_mining/<script>`, et les sorties vont dans `data/6_text_mining/`.

**Un exemple** avec « I'm dancing, oh! » :
- le prétraitement donne `dance oh` ;
- le TF-IDF donne un nombre positif pour `tfidf_dance` et `tfidf_oh`, et 0 pour les 998 autres mots ;
- Doc2Vec donne 50 nombres, calculés à partir de `dance oh` ;
- BERT donne 256 nombres, calculés à partir de la phrase entière.

Le prétraitement est séparé parce qu'il sert au TF-IDF et à Doc2Vec : on peut les recalculer sans tout renettoyer. Les quatre scripts portent sur les 23 690 morceaux du jeu commun : 20 732 chantés et 2 958 instrumentaux, sans texte.

### Quels fichiers peut-on relire dans une validation croisée ?

| Fichier | Relisible ? | Pourquoi |
|---|---|---|
| `lyrics_lemmas.parquet` | oui | Les mots propres d'une chanson ne dépendent que d'elle |
| `lyrics_tfidf.parquet` | **non** | Les 1 000 mots et leurs IDF sont appris sur tout le train |
| `lyrics_doc2vec.parquet` | **non** | Le réseau de neurones est appris sur tout le train |
| `lyrics_bert.parquet` | oui | Le modèle est déjà entraîné : il n'apprend rien sur nos chansons |

**Pourquoi ne pas prendre seulement les lignes du pli ?** Parce que les nombres eux-mêmes ont été calculés avec tout le train, donc aussi avec les chansons qu'on veut évaluer. C'est comme des notes exprimées en écart à la moyenne de la classe : si on retire 5 élèves du tableau, leurs notes ont quand même compté dans la moyenne.

**Ce qu'on fait à la place** : les expériences de la partie 8 relisent les mots propres, puis réapprennent la méthode sur la partie entraînement de chaque pli : `learn_tfidf()` dans `baseline_vs_lyrics_tfidf.py`, `learn_doc2vec()` dans `baseline_vs_lyrics_doc2vec.py`. Elles ne lisent donc jamais `lyrics_tfidf.parquet` ni `lyrics_doc2vec.parquet`. Ces deux fichiers servent à explorer les vecteurs, par exemple pour voir les mots importants d'une chanson. Pour BERT, `baseline_vs_lyrics_bert.py` relit directement `lyrics_bert.parquet`.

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

**Pas de fuite vers le test** : les mots et leurs IDF sont appris sur le train seulement. Dans une validation croisée, l'expérience `baseline_vs_lyrics_tfidf.py` rappelle `learn_tfidf` sur la partie entraînement de chaque pli.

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

**Pas de fuite vers le test** : le modèle est appris sur le train seulement, comme le TF-IDF. Dans une validation croisée, l'expérience `baseline_vs_lyrics_doc2vec.py` rappelle `learn_doc2vec` sur la partie entraînement de chaque pli.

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

## Script 4 : BERT

**L'idée** : le TF-IDF et Doc2Vec travaillent sur une liste de mots. BERT lit les phrases : le sens d'un mot dépend de ceux qui l'entourent. On utilise un modèle de type **SBERT**, comme dans l'exercice 8b : une version de BERT entraînée pour que deux textes de sens proche aient des vecteurs proches.

| Fonction | Rôle |
|---|---|
| `load_lyrics` | Lit les paroles brutes de chaque morceau |
| `justify_model` | Produit le tableau qui justifie le choix du modèle |
| `compute_vectors` | Calcule le vecteur de chaque chanson avec le modèle |
| `save_vectors` | Enregistre les vecteurs de tous les morceaux |

**Il lit le texte brut, pas les lemmes** : il a besoin des mots vides, de l'ordre des mots et de la ponctuation. Avec les lemmes, « I do not love you » deviendrait « love ».

**Pas de fuite vers le test** : le modèle est déjà entraîné, et on ne le modifie pas. Il n'apprend rien sur nos morceaux. Contrairement au TF-IDF et à Doc2Vec, il n'y a donc rien à réapprendre dans chaque pli d'une validation croisée.

**Les instrumentaux ont des cases vides (NaN)**, comme avec Doc2Vec.

**Sur une carte graphique, le calcul se fait sur 16 bits au lieu de 32** (`model.half()`) : c'est plus rapide et le modèle prend deux fois moins de mémoire. Chaque nombre garde environ 3 chiffres significatifs, ce qui suffit pour comparer des textes. Sur un processeur, le calcul reste sur 32 bits.

**Calculé une seule fois** : si `lyrics_bert.parquet` existe déjà, le script ne refait que le tableau. Pour recalculer les vecteurs, il faut supprimer ce fichier.

### Pourquoi `modernbert-embed-base` ?

Un modèle BERT ne lit qu'un nombre limité de **tokens** et ignore la suite. Un token est un mot ou un morceau de mot.

| Modèle | Tokens lus au maximum | Chansons coupées | Texte ignoré |
|---|---:|---:|---:|
| `all-MiniLM-L6-v2` (exercice 8b) | 256 | 64,1 % | 35,3 % |
| **`modernbert-embed-base`** (retenu) | **8 192** | **1 seule** | **0,0 %** |

- **Avec le modèle du cours**, 64 % des chansons seraient coupées, et plus d'un tiers des paroles serait perdu.
- **ModernBERT lit la chanson en entier et en une seule fois** : le refrain et les couplets sont compris ensemble. Une seule chanson, très longue, dépasse sa limite.
- **En échange, il est plus gros** : 22 couches au lieu de 6. Une carte graphique est donc conseillée. Le script l'utilise tout seul s'il en trouve une.

Ses auteurs demandent d'ajouter `search_document: ` devant chaque texte, car il a été entraîné ainsi. Le script le fait (`PREFIX`).

### Pourquoi passer de 768 à 256 dimensions ?

Le modèle décrit chaque chanson avec 768 nombres. On ne garde que les **256 premiers** (option `truncate_dim`), pour limiter le surapprentissage et se rapprocher de la taille des vecteurs Doc2Vec.

1. **Le modèle est prévu pour.** Il a été entraîné avec la méthode *Matryoshka*, du nom des poupées russes : l'essentiel de l'information est placé dans les premiers nombres, et les suivants ajoutent des détails. 256 est la taille réduite choisie par ses auteurs, pas une valeur prise au hasard. Avec un modèle ordinaire, couper le vecteur ferait perdre de l'information sans contrôle.
2. **On perd peu.** Dans les [tests de ses auteurs](https://huggingface.co/nomic-ai/modernbert-embed-base), le score moyen passe de 62,6 avec 768 dimensions à 61,2 avec 256.
3. **Moins de colonnes, moins de surapprentissage.** Le train compte 18 952 morceaux. Avec 768 colonnes, cela fait 25 morceaux par colonne, contre 74 avec 256. Le modèle a donc moins d'occasions de retenir des détails propres au train, et il s'entraîne plus vite.
4. **C'est cohérent avec Doc2Vec.** Dans nos expériences (partie 8), Doc2Vec fait mieux que le TF-IDF avec 50 nombres au lieu de 1 000 colonnes : un vecteur court peut suffire. Avec 256 dimensions, BERT est aussi plus proche de la taille de Doc2Vec, ce qui rend leur comparaison plus juste.
5. **Aucune fuite possible.** On garde simplement les premiers nombres : rien n'est appris sur nos données. Une ACP réduirait aussi la taille, mais il faudrait la réapprendre dans chaque pli.
6. **Un fichier trois fois plus petit**, donc plus facile à partager sur GitHub.

**Ce que dit la littérature** sur la taille des vecteurs :

| Article | Résultat |
|---|---|
| [Yin et Shen, 2018](https://arxiv.org/abs/1812.04224) | Pour des vecteurs de mots, il existe une taille optimale. C'est un compromis : trop peu de dimensions perd de l'information (biais), trop de dimensions ajoute du bruit (variance, la part de l'erreur liée au surapprentissage) |
| [Raunak, 2017](https://arxiv.org/abs/1708.03629) | Réduire de moitié des vecteurs de mots, avec une ACP suivie d'une correction, donne des résultats similaires et le plus souvent meilleurs |
| [Kusupati et al., 2022](https://arxiv.org/abs/2205.13147) | La méthode *Matryoshka* permet des vecteurs jusqu'à 14 fois plus courts sans perdre en précision, pour classer des images |

Ces articles ne portent pas sur des paroles de chansons : ils justifient l'idée de réduire, pas le nombre exact de 256.

Après la coupe, chaque vecteur est ramené à une longueur de 1 (`normalize_embeddings`), pour que toutes les chansons soient comparables.

**À ne pas confondre** : les 256 **tokens** du modèle du cours limitent le texte lu, alors que nos 256 **dimensions** sont la taille du résultat. ModernBERT lit toute la chanson, puis la résume en 256 nombres.

C'est un choix raisonné : le code ne compare pas 256 et 768 dimensions. Réduire ne rend pas le calcul de BERT plus rapide, car la coupe se fait à la fin.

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
| `max_features_choice` | Justification des 1 000 mots du TF-IDF |
| `bert_model_choice` | Justification du modèle BERT : texte ignoré selon la limite de tokens |

## Limites

- **TF-IDF et Doc2Vec : l'ordre des mots est perdu**, et avec lui la négation : « not love » devient « love ».
- **TF-IDF : les synonymes sont des colonnes sans lien.** « start » et « begin » n'ont rien en commun.
- **Doc2Vec : les dimensions ne s'interprètent pas**, et le modèle a besoin de beaucoup de textes pour apprendre des vecteurs fiables.
- **BERT : les dimensions ne s'interprètent pas non plus**, et le modèle a été entraîné sur des textes courants, pas sur des paroles de chansons.
- **Les instrumentaux se repèrent tout de suite** (zéros avec le TF-IDF, cases vides avec Doc2Vec et BERT) : une partie de ce qu'apporteront ces vecteurs viendra de là.
