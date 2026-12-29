# Ce que les textes apportent au modèle : interprétation

Écrit à partir des tableaux de ce dossier (lancement du 27/12/2026, TF-IDF relancé le 29/12/2026) et de ceux de `baseline_vs_lyrics_features/`. À relire si l'un des deux scripts est relancé.

| La question | La réponse |
|---|---|
| 1. Quelle version de chaque texte garder ? | **Une version courte** : 12 colonnes pour le TF-IDF, 6 pour Doc2Vec, et une PCA à 80 % pour BERT (paroles et biographies) |
| 2. Quelle méthode résume le mieux les paroles ? | **Le BERT fine-tuné avec la baseline seule. Avec les 10 variables, Doc2Vec et lui sont à égalité.** Mais ces 10 variables contiennent déjà l'essentiel : en plus d'elles, ils ne font baisser l'erreur que de 1,4 % et de 1,3 % |
| 3. La biographie de l'artiste aide-t-elle ? | **Non** : l'erreur augmente |
| 4. Quel modèle garder ? | **La baseline + les 10 variables + Doc2Vec en 6 colonnes** : RMSE de 0,1233 en validation croisée et de 0,1234 sur le test |

## Comment lire les chiffres

Chaque texte est ajouté à deux modèles : la baseline, puis la baseline + les 10 variables des paroles. On le compare toujours **au même modèle sans ce texte**. Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un écart vient donc du texte, et de rien d'autre.

- **RMSE** : l'erreur typique du modèle, donc plus bas = mieux. **CV** veut dire validation croisée : c'est la moyenne des 5 plis.
- **Écart** : de combien l'erreur change. Négatif = moins d'erreur, donc mieux.
- **Plis** : sur combien des 5 plis l'erreur baisse. À « 5 sur 5 », le gain est régulier. À « 3 sur 5 », il peut être dû au hasard.
- **On décide sur la validation croisée**, et le test sert seulement à confirmer.

---

## 1. Quelle version de chaque texte garder ?

Un texte peut donner plus ou moins de colonnes. On garde la version qui a la plus petite erreur en CV **avec les 10 variables**, car c'est le modèle final. Ici, la version gardée est comparée à la version de départ : l'écart vient donc de la réduction seule.

| Texte | Au départ | Version gardée | À la baseline : écart CV | Aux 10 variables : écart CV |
|---|---|---|---:|---:|
| TF-IDF | 1 000 mots | SVD, 12 colonnes | +0,5 % (1 sur 5) | −0,7 % (5 sur 5) |
| Doc2Vec | 100 colonnes | 6 colonnes | −1,3 % (5 sur 5) | −1,2 % (5 sur 5) |
| BERT paroles | 256 nombres | PCA 80 %, 106 colonnes | −0,6 % (5 sur 5) | −0,6 % (5 sur 5) |
| BERT biographie | 256 nombres | PCA 80 %, 108 colonnes | −1,4 % (5 sur 5) | −1,5 % (5 sur 5) |

- **Doc2Vec est celui pour qui c'est le plus clair** : 6 colonnes font mieux que 100, sur les 5 plis, sans comme avec les 10 variables.
- **TF-IDF** : la réduction aide seulement quand les 10 variables sont là. Avec la baseline seule, les 1 000 mots restent un peu meilleurs (0,1273 contre 0,1279).
- **BERT paroles** : avec ses 256 nombres, il augmente un peu l'erreur du modèle qui a déjà les 10 variables (0,1257 contre 0,1250). Réduit à 106 colonnes, il ne gêne plus (0,1249).
- **BERT biographie** : la réduction aide, mais elle ne suffit pas à rendre la biographie utile (question 3).
- **La taille exacte compte peu.** De 25 à 2 colonnes, Doc2Vec reste entre 0,1233 et 0,1238 avec les 10 variables, et l'erreur monte et descend d'une taille à l'autre. La conclusion est « peu de colonnes suffisent », et non « il en faut exactement 6 ».

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- **moins de colonnes, c'est moins d'occasions d'apprendre par cœur** des détails propres au train ;
- **les 10 variables contiennent déjà une partie de l'information.** Le texte n'a donc plus grand-chose à ajouter, et quelques colonnes suffisent pour le dire.

**Est-ce que cela se fait en pratique ?** Oui :
- réduire un TF-IDF avec une SVD tronquée est une méthode connue, appelée LSA. La [documentation de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) la présente et conseille 100 composantes ;
- pour une PCA, garder une part de variance fixée à l'avance est courant, même si le choix du seuil reste subjectif ([Jolliffe et Cadima, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/), qui citent 70 %). C'est pour cela qu'on en essaie deux ;
- [Zhang et al. (2024)](https://arxiv.org/abs/2403.14001) réduisent de presque 50 % des vecteurs de phrases avec une PCA, sans perte importante. Nos résultats vont dans le même sens.

---

## 2. Quelle méthode résume le mieux les paroles ?

| Texte ajouté | Colonnes | À la baseline : RMSE CV | Écart | Plis | RMSE test | Aux 10 variables : RMSE CV | Écart | Plis | RMSE test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sans texte | – | 0,1326 | – | – | 0,1369 | 0,1250 | – | – | 0,1256 |
| TF-IDF (SVD, 12 colonnes) | 12 | 0,1279 | −3,6 % | 5 sur 5 | 0,1300 | 0,1243 | −0,6 % | 5 sur 5 | 0,1254 |
| Doc2Vec (6 colonnes) | 6 | 0,1263 | −4,8 % | 5 sur 5 | 0,1263 | **0,1233** | **−1,4 %** | 5 sur 5 | 0,1234 |
| BERT paroles (PCA 80%) | 106 | 0,1265 | −4,6 % | 5 sur 5 | 0,1264 | 0,1249 | −0,1 % | 4 sur 5 | 0,1251 |
| BERT paroles fine-tuné | 1 | **0,1250** | **−5,7 %** | 5 sur 5 | **0,1244** | 0,1235 | −1,3 % | 5 sur 5 | **0,1228** |

**Avec la baseline seule, les quatre méthodes aident**, sur les 5 plis, et le test le confirme. Le BERT fine-tuné est nettement devant : il bat Doc2Vec sur les 5 plis. Doc2Vec et BERT sans fine-tuning sont presque à égalité.

**Avec les 10 variables, il reste peu à gagner :**
- **TF-IDF** : un petit gain de 0,6 %, sur les 5 plis, mais presque nul sur le test (−0,2 %).
- **BERT** : presque rien, 0,1 %, même dans sa meilleure version.
- **BERT fine-tuné** : un gain de 1,3 %, sur les 5 plis, confirmé par le test (−2,3 %).
- **Doc2Vec** : le meilleur en validation croisée, 1,4 % sur les 5 plis. Le test le confirme (−1,7 %).

**Entre Doc2Vec et le BERT fine-tuné, on ne peut pas vraiment trancher** une fois les 10 variables présentes. Doc2Vec est devant de 0,0002 en CV, sur 4 plis, et le BERT fine-tuné est devant de 0,0006 sur le test. Ces écarts sont plus petits que la variation d'un pli à l'autre.

### Une partie du gain vient des morceaux instrumentaux

Un morceau instrumental n'a pas de paroles : ses cases sont vides. **Chaque texte révèle donc aussi quels morceaux sont instrumentaux.** Or cette information seule (la variable `is_instrumental`) fait déjà passer la RMSE de la baseline de 0,1326 à 0,1309.

| Texte ajouté à la baseline | RMSE CV | Part du gain déjà obtenue avec `is_instrumental` seule |
|---|---:|---:|
| TF-IDF (SVD, 12 colonnes) | 0,1279 | 36 % |
| Doc2Vec (6 colonnes) | 0,1263 | 27 % |
| BERT paroles (PCA 80%) | 0,1265 | 28 % |
| BERT paroles fine-tuné | 0,1250 | 22 % |

**Le reste vient bien des paroles** : chaque texte fait mieux que `is_instrumental` seule, sur les 5 plis.

### Les textes remplacent-ils les 10 variables ?

**Non.** Ajoutées à la baseline, les 10 variables donnent une RMSE de 0,1250. Le TF-IDF, Doc2Vec et BERT font moins bien, sur les 5 plis. Seul le BERT fine-tuné fait aussi bien (0,1250). C'est tout de même un résultat intéressant : à partir du texte seul, il retrouve autant d'information utile que 10 variables choisies à la main.

**Les deux se complètent** : ajouter les 10 variables à un texte fait baisser l'erreur sur les 5 plis, pour chacune des quatre méthodes.

### Comment l'expliquer ?

Ce sont des hypothèses, le script ne les teste pas :
- **savoir ce qu'on cherche aide.** Le TF-IDF, Doc2Vec et BERT résument les paroles sans savoir à quoi le résumé va servir. Le BERT fine-tuné, lui, a appris à y chercher la danceability. C'est surtout visible sans les 10 variables ;
- **le texte ne dit pas à quelle vitesse il est chanté.** Les 10 variables, elles, mesurent le débit des paroles et le moment où le chant commence. Ajouté seul à la baseline, le débit (`words_per_minute`, RMSE de 0,1257) fait déjà mieux que le TF-IDF, Doc2Vec ou BERT ;
- **Doc2Vec apporte peut-être autre chose que les 10 variables.** Il décrit les mots employés, donc les thèmes et le style, alors que les 10 variables mesurent surtout une quantité de paroles. Le BERT fine-tuné, lui, a pu retrouver dans le texte une partie de ce que ces variables mesurent déjà : son avance disparaît quand on les ajoute.

---

## 3. La biographie de l'artiste aide-t-elle ?

BERT transforme la biographie Wikipédia de chaque artiste en 256 nombres. On la prend ici dans sa meilleure version : réduite par une PCA à 80 % (108 colonnes).

| On ajoute la biographie à… | RMSE CV, avant | RMSE CV, après | Écart CV | Plis | Écart test |
|---|---:|---:|---:|---:|---:|
| la baseline | 0,1326 | 0,1331 | +0,4 % | 1 sur 5 | −2,7 % |
| la baseline + Doc2Vec (6 colonnes) | 0,1263 | 0,1283 | +1,6 % | 0 sur 5 | +3,3 % |
| la baseline + BERT paroles fine-tuné | 0,1250 | 0,1271 | +1,7 % | 0 sur 5 | +2,8 % |
| la baseline + 10 variables | 0,1250 | 0,1277 | +2,1 % | 0 sur 5 | +2,4 % |
| la baseline + 10 variables + Doc2Vec (6 colonnes) | 0,1233 | 0,1258 | +2,0 % | 0 sur 5 | +2,4 % |
| la baseline + 10 variables + BERT paroles fine-tuné | 0,1235 | 0,1255 | +1,6 % | 0 sur 5 | +3,1 % |

- **Non : en validation croisée, l'erreur augmente dans les six cas.** Avec les 256 nombres sans PCA, c'est encore pire : +3,6 % en plus des 10 variables, et aucun pli ne s'améliore.
- **Le test est d'accord dans cinq cas sur six.** Il dit le contraire pour la baseline seule (−2,7 %). On décide sur la moyenne des 5 plis, et pas sur une seule mesure, donc on ne retient pas la biographie.
- **L'inverse n'est pas vrai : les paroles restent utiles à côté de la biographie.** Avec les 10 variables et la biographie, la RMSE en CV passe de 0,1277 à 0,1258 grâce à Doc2Vec, et à 0,1255 grâce au BERT fine-tuné.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- **toutes les chansons d'un artiste ont la même biographie.** XGBoost peut s'en servir pour reconnaître les artistes du train et retenir leur danceability. Cela ne sert à rien pour un artiste nouveau, et tous ceux qu'on évalue le sont ;
- **il y a peu de biographies** : 3 885 dans le train, pour 108 colonnes ;
- **elle décrit l'artiste, pas la chanson** : elle ne dit pas lequel de ses morceaux est le plus dansant.

---

## 4. Quel modèle garder ?

**La baseline + les 10 variables des paroles + Doc2Vec en 6 colonnes.** C'est le meilleur de tous en validation croisée, et le test le confirme. Il reste simple : 19 variables, qui viennent toutes de la chanson (ses métadonnées et ses paroles).

| Ce qu'on ajoute, dans l'ordre | RMSE CV | Effet de cet ajout | RMSE test | Effet de cet ajout | R² test |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,1326 | – | 0,1369 | – | 0,365 |
| + les 10 variables des paroles | 0,1250 | −5,7 % | 0,1256 | −8,3 % | 0,465 |
| + Doc2Vec (6 colonnes) | **0,1233** | −1,4 % | **0,1234** | −1,7 % | **0,484** |
| **En tout** | | **−7,0 %** | | **−9,9 %** | **+0,119** |

- **Les 10 variables apportent le plus** : 0,0076 sur les 0,0093 de RMSE gagnés en validation croisée, soit environ les quatre cinquièmes.
- **L'ordre compte.** Doc2Vec vient ici après les 10 variables, qui contiennent déjà une partie de la même information. Ajouté directement à la baseline, il fait baisser l'erreur de 4,8 %.
- **Pourquoi pas le BERT fine-tuné ?** Il fait pratiquement aussi bien : 0,1235 en CV et 0,1228 sur le test. Mais la règle est de choisir sur la validation croisée. Garder BERT parce qu'il est devant sur le test, ce serait se servir du test pour choisir, et son score ne serait plus honnête.
- **À résultat égal, Doc2Vec coûte aussi beaucoup moins cher** : quelques minutes de calcul sur un ordinateur ordinaire, contre environ 2 heures sur une carte graphique pour les 6 BERT.

---

## 5. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait changer les écarts, surtout pour les textes qui ajoutent beaucoup de colonnes.
- **Une taille approximative.** On divise les colonnes par 2 à chaque essai : on trouve donc un ordre de grandeur, pas la meilleure taille exacte.
- **La SVD et la PCA ne regardent pas la danceability.** Elles gardent ce qui change le plus d'un texte à l'autre, que ce soit utile pour la prédire ou non.
- **48 modèles comparés sur les mêmes 5 plis**, qui servent aussi à choisir la version de chaque texte. Le meilleur a pu être un peu avantagé par le hasard. C'est pour cela qu'on vérifie sur le test. « Régulier » est une règle de lecture, pas un test statistique.
- **Une part de hasard** : Doc2Vec et le fine-tuning partent de nombres tirés au hasard. Un autre tirage donnerait des scores un peu différents, donc un écart de 0,2 % est à lire avec prudence. C'est justement l'écart entre Doc2Vec et le BERT fine-tuné.
- **BERT fine-tuné : une petite limite reste en validation croisée, même avec le cross-fitting.** Les BERT qui ont prédit les chansons d'entraînement ont appris, entre autres, sur celles du pli évalué. Le test n'est pas concerné, et le gain y est même un peu plus grand.
- **Les textes sont difficiles à expliquer** : on ne sait pas quels mots font monter ou baisser la danceability prédite par BERT ou par Doc2Vec.
- **Les biographies sont courtes** : 114 mots en médiane.
- **Prédiction, pas causalité.** Des paroles typiques des morceaux dansants ne rendent pas un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

---

## 6. Conclusion pour le travail

**Les paroles.** Nous avons représenté les paroles de quatre façons : un TF-IDF, Doc2Vec, BERT et un BERT fine-tuné, qui devine la danceability. Chacune est ajoutée à un modèle XGBoost dont les hyperparamètres et le découpage ne changent pas. Tout ce qui apprend sur les chansons est réappris dans chaque pli, sans jamais voir les morceaux évalués. Pour le BERT fine-tuné, nous avons utilisé le *cross-fitting* : chaque chanson est prédite par un BERT qui ne l'a jamais vue.

**La taille des vecteurs.** Pour chaque texte, nous avons comparé plusieurs nombres de colonnes et gardé celui qui a la plus petite erreur en validation croisée. Peu de colonnes suffisent : 12 pour le TF-IDF (au lieu de 1 000 mots), 6 pour Doc2Vec (au lieu de 100) et 106 pour BERT (au lieu de 256).

**Les résultats.** Ajoutées à la baseline, les quatre représentations réduisent la RMSE en validation croisée sur les cinq plis : de 0,1326 à 0,1279 pour le TF-IDF, 0,1265 pour BERT, 0,1263 pour Doc2Vec et 0,1250 pour le BERT fine-tuné. Selon la méthode, 22 à 36 % de ce gain correspondent au repérage des morceaux instrumentaux. Une fois nos dix variables des paroles présentes (0,1250), il reste peu à gagner : BERT n'apporte presque plus rien, le TF-IDF 0,6 %, le BERT fine-tuné 1,3 % et Doc2Vec 1,4 %. Adapter le modèle de langue à la tâche donne donc le meilleur résultat quand le texte est la seule information sur les paroles, mais un Doc2Vec très court fait aussi bien une fois les dix variables présentes, pour un coût bien plus faible.

**Les biographies.** La biographie Wikipédia de l'artiste, résumée par BERT, n'améliore pas le modèle : en validation croisée, l'erreur augmente dans tous les cas, de 2,1 % en plus des dix variables. Elle décrit l'artiste et non la chanson, et ses nombreuses colonnes aident sans doute le modèle à reconnaître les artistes d'entraînement plutôt qu'à prédire de nouveaux artistes.

**Le modèle retenu** réunit les métadonnées, les dix variables des paroles et un Doc2Vec de six colonnes. Par rapport à la baseline, son erreur baisse de 7,0 % en validation croisée et de 9,9 % sur le test, où il explique 48 % de la variance de la danceability, contre 36 % au départ. L'essentiel de ce gain vient des dix variables. Ces résultats traduisent une amélioration prédictive et non un effet causal.
