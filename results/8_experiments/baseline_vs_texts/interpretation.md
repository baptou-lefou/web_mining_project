# Ce que les textes apportent au modèle : interprétation

Écrit à partir des tableaux de ce dossier (lancement du 26/12/2026) et de ceux de `baseline_vs_lyrics_features/`. À relire si l'un des deux scripts est relancé.

| La question | La réponse |
|---|---|
| 1. Quelle version de chaque texte garder ? | **Une version courte** : 6 colonnes pour le TF-IDF, 12 pour Doc2Vec, une PCA pour BERT (à 80 % pour les paroles, à 90 % pour les biographies) |
| 2. Quelle méthode résume le mieux les paroles ? | **Le BERT fine-tuné**, suivi de près par Doc2Vec. Mais nos 12 variables contiennent déjà l'essentiel : en plus d'elles, ils font baisser l'erreur de 1,3 % et de 1,2 % |
| 3. La biographie de l'artiste aide-t-elle ? | **Non** : l'erreur augmente |
| 4. Quel modèle garder ? | **La baseline + les 12 variables + le BERT fine-tuné** : RMSE de 0,1232 en validation croisée et de 0,1249 sur le test |

## Comment lire les chiffres

Chaque texte est ajouté à deux modèles : la baseline, puis la baseline + les 12 variables des paroles. On le compare toujours **au même modèle sans ce texte**. Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un écart vient donc du texte, et de rien d'autre.

- **RMSE** : l'erreur typique du modèle, donc plus bas = mieux. **CV** veut dire validation croisée : c'est la moyenne des 5 plis.
- **Écart** : de combien l'erreur change. Négatif = moins d'erreur, donc mieux.
- **Plis** : sur combien des 5 plis l'erreur baisse. À « 5 sur 5 », le gain est régulier. À « 3 sur 5 », il peut être dû au hasard.
- **On décide sur la validation croisée**, et le test sert seulement à confirmer.

---

## 1. Quelle version de chaque texte garder ?

Un texte peut donner plus ou moins de colonnes. On garde la version qui a la plus petite erreur en CV **avec les 12 variables**, car c'est le modèle final. Ici, la version gardée est comparée à la version de départ : l'écart vient donc de la réduction seule.

| Texte | Au départ | Version gardée | À la baseline : écart CV | Aux 12 variables : écart CV |
|---|---|---|---:|---:|
| TF-IDF | 1 000 mots | SVD, 6 colonnes | +0,3 % (1 sur 5) | −0,5 % (4 sur 5) |
| Doc2Vec | 100 colonnes | 12 colonnes | −0,9 % (5 sur 5) | −0,5 % (5 sur 5) |
| BERT paroles | 256 nombres | PCA 80 %, 106 colonnes | −0,2 % (3 sur 5) | −0,2 % (4 sur 5) |
| BERT biographie | 256 nombres | PCA 90 %, 150 colonnes | −1,2 % (4 sur 5) | −0,5 % (4 sur 5) |

- **Doc2Vec est celui pour qui c'est le plus clair** : 12 colonnes font mieux que 100, sur les 5 plis, sans comme avec les 12 variables.
- **TF-IDF** : la réduction aide seulement quand les 12 variables sont là. Avec la baseline seule, les 1 000 mots restent un peu meilleurs (0,1281 contre 0,1284).
- **BERT paroles** : presque rien ne change. L'intérêt est de passer de 256 à 106 colonnes sans rien perdre. Garder 90 % ou 80 % de la variance revient au même : en moyenne, leur RMSE ne s'écarte pas de plus de 0,0001.
- **BERT biographie** : la réduction aide plus nettement, mais elle ne suffit pas à rendre la biographie utile (question 3).
- **La taille exacte compte peu.** De 25 à 3 colonnes, Doc2Vec reste entre 0,1233 et 0,1237 avec les 12 variables. La conclusion est « peu de colonnes suffisent », et non « il en faut exactement 12 ».

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- **moins de colonnes, c'est moins d'occasions d'apprendre par cœur** des détails propres au train ;
- **les 12 variables contiennent déjà une partie de l'information.** Le texte n'a donc plus grand-chose à ajouter, et quelques colonnes suffisent pour le dire.

**Est-ce que cela se fait en pratique ?** Oui :
- réduire un TF-IDF avec une SVD tronquée est une méthode connue, appelée LSA. La [documentation de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) la présente et conseille 100 composantes ;
- pour une PCA, garder une part de variance fixée à l'avance est courant, même si le choix du seuil reste subjectif ([Jolliffe et Cadima, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/), qui citent 70 %). C'est pour cela qu'on en essaie deux ;
- [Zhang et al. (2024)](https://arxiv.org/abs/2403.14001) réduisent de presque 50 % des vecteurs de phrases avec une PCA, sans perte importante. Nos résultats vont dans le même sens.

---

## 2. Quelle méthode résume le mieux les paroles ?

| Texte ajouté | Colonnes | À la baseline : RMSE CV | Écart | Plis | RMSE test | Aux 12 variables : RMSE CV | Écart | Plis | RMSE test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sans texte | – | 0,1326 | – | – | 0,1359 | 0,1248 | – | – | 0,1274 |
| TF-IDF (SVD, 6 colonnes) | 6 | 0,1284 | −3,1 % | 5 sur 5 | 0,1312 | 0,1244 | −0,3 % | 4 sur 5 | 0,1270 |
| Doc2Vec (12 colonnes) | 12 | 0,1264 | −4,6 % | 5 sur 5 | 0,1288 | 0,1233 | −1,2 % | 5 sur 5 | 0,1260 |
| BERT paroles (PCA 80%) | 106 | 0,1260 | −4,9 % | 5 sur 5 | 0,1294 | 0,1244 | −0,3 % | 3 sur 5 | 0,1269 |
| **BERT paroles fine-tuné** | 1 | **0,1245** | **−6,1 %** | 5 sur 5 | **0,1264** | **0,1232** | **−1,3 %** | 5 sur 5 | **0,1249** |

**Avec la baseline seule, les quatre méthodes aident**, sur les 5 plis, et le test le confirme. En validation croisée, l'erreur baisse de la méthode la plus simple à la plus élaborée. Doc2Vec et BERT sont toutefois presque à égalité, et Doc2Vec est devant sur le test.

**Avec les 12 variables, il reste peu à gagner :**
- **TF-IDF** : presque rien, 0,3 %, même dans sa meilleure version.
- **BERT** : pas concluant. Le gain est aussi de 0,3 %, mais sur 3 plis seulement.
- **Doc2Vec** : un gain de 1,2 %, sur les 5 plis, confirmé par le test (−1,1 %).
- **BERT fine-tuné** : le meilleur, 1,3 % sur les 5 plis. Le test le confirme (−2,0 %).

**Entre Doc2Vec et le BERT fine-tuné, l'écart est très petit** une fois les 12 variables présentes : 0,0002 en CV, et le BERT n'est devant que sur 3 plis. Le test est plus net (0,1249 contre 0,1260).

### Une partie du gain vient des morceaux instrumentaux

Un morceau instrumental n'a pas de paroles : ses cases sont vides, ou à zéro pour le TF-IDF. **Chaque texte révèle donc aussi quels morceaux sont instrumentaux.** Or cette information seule (la variable `is_instrumental`) fait déjà passer la RMSE de la baseline de 0,1326 à 0,1302.

| Texte ajouté à la baseline | RMSE CV | Part du gain déjà obtenue avec `is_instrumental` seule |
|---|---:|---:|
| TF-IDF (SVD, 6 colonnes) | 0,1284 | 57 % |
| Doc2Vec (12 colonnes) | 0,1264 | 38 % |
| BERT paroles (PCA 80%) | 0,1260 | 36 % |
| BERT paroles fine-tuné | 0,1245 | 29 % |

**Le reste vient bien des paroles** : chaque texte fait mieux que `is_instrumental` seule, sur les 5 plis.

### Les textes remplacent-ils les 12 variables ?

**Non.** Ajoutées à la baseline, les 12 variables donnent une RMSE de 0,1248. Le TF-IDF, Doc2Vec et BERT font moins bien, sur au moins 4 plis. Seul le BERT fine-tuné fait aussi bien (0,1245), sans être nettement meilleur : il ne gagne que sur 3 plis. C'est tout de même un résultat intéressant : à partir du texte seul, il retrouve autant d'information utile que 12 variables choisies à la main.

**Les deux se complètent** : ajouter les 12 variables à un texte fait baisser l'erreur sur les 5 plis, pour chacune des quatre méthodes.

### Comment l'expliquer ?

Ce sont des hypothèses, le script ne les teste pas :
- **savoir ce qu'on cherche aide.** Le TF-IDF, Doc2Vec et BERT résument les paroles sans savoir à quoi le résumé va servir. Le BERT fine-tuné, lui, a appris à y chercher la danceability ;
- **le texte ne dit pas à quelle vitesse il est chanté.** Les 12 variables, elles, mesurent le débit des paroles et le moment où le chant commence. Ajouté seul à la baseline, le débit (`words_per_minute`, RMSE de 0,1257) fait déjà mieux que le TF-IDF, Doc2Vec ou BERT.

---

## 3. La biographie de l'artiste aide-t-elle ?

BERT transforme la biographie Wikipédia de chaque artiste en 256 nombres. On la prend ici dans sa meilleure version : réduite par une PCA à 90 % (150 colonnes).

| On ajoute la biographie à… | RMSE CV, avant | RMSE CV, après | Écart CV | Plis | Écart test |
|---|---:|---:|---:|---:|---:|
| la baseline | 0,1326 | 0,1329 | +0,2 % | 2 sur 5 | −2,6 % |
| la baseline + Doc2Vec (12 colonnes) | 0,1264 | 0,1288 | +1,9 % | 1 sur 5 | −0,1 % |
| la baseline + BERT paroles fine-tuné | 0,1245 | 0,1278 | +2,6 % | 0 sur 5 | +0,9 % |
| la baseline + 12 variables | 0,1248 | 0,1277 | +2,4 % | 0 sur 5 | +0,8 % |
| la baseline + 12 variables + Doc2Vec (12 colonnes) | 0,1233 | 0,1264 | +2,5 % | 1 sur 5 | +0,5 % |
| la baseline + 12 variables + BERT paroles fine-tuné | 0,1232 | 0,1265 | +2,7 % | 0 sur 5 | +1,3 % |

- **Non : en validation croisée, l'erreur augmente dans les six cas.** Avec les 256 nombres sans PCA, c'est encore pire : +2,9 % en plus des 12 variables, et aucun pli ne s'améliore.
- **Le test est d'accord dans les trois cas avec les 12 variables**, ceux qui servent à choisir. Sans elles, il dit le contraire pour la baseline seule (−2,6 %) et ne montre presque rien avec Doc2Vec (−0,1 %). On décide sur la moyenne des 5 plis, et pas sur une seule mesure, donc on ne retient pas la biographie.
- **L'inverse n'est pas vrai : les paroles restent utiles à côté de la biographie.** Avec les 12 variables et la biographie, la RMSE en CV passe de 0,1277 à 0,1264 grâce à Doc2Vec, et à 0,1265 grâce au BERT fine-tuné.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- **toutes les chansons d'un artiste ont la même biographie.** XGBoost peut s'en servir pour reconnaître les artistes du train et retenir leur danceability. Cela ne sert à rien pour un artiste nouveau, et tous ceux qu'on évalue le sont ;
- **il y a peu de biographies** : 3 759 dans le train, pour 150 colonnes ;
- **elle décrit l'artiste, pas la chanson** : elle ne dit pas lequel de ses morceaux est le plus dansant.

---

## 4. Quel modèle garder ?

**La baseline + les 12 variables des paroles + le BERT fine-tuné.** C'est le meilleur de tous en validation croisée, et le test le confirme. Il reste simple : 16 variables, qui viennent toutes de la chanson (ses métadonnées et ses paroles).

| Ce qu'on ajoute, dans l'ordre | RMSE CV | Effet de cet ajout | RMSE test | Effet de cet ajout | R² test |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,1326 | – | 0,1359 | – | 0,377 |
| + les 12 variables des paroles | 0,1248 | −5,9 % | 0,1274 | −6,3 % | 0,453 |
| + BERT paroles fine-tuné | **0,1232** | −1,3 % | **0,1249** | −2,0 % | **0,474** |
| **En tout** | | **−7,1 %** | | **−8,1 %** | **+0,097** |

- **Les 12 variables apportent le plus** : 0,0078 sur les 0,0094 de RMSE gagnés en validation croisée, soit plus des quatre cinquièmes.
- **L'ordre compte.** BERT vient ici après les 12 variables, qui contiennent déjà une partie de la même information. Ajouté directement à la baseline, il fait baisser l'erreur de 6,1 %.
- **Son prix est le temps de calcul** : environ 2 heures sur une carte graphique. Sans fine-tuning, le meilleur choix est la baseline + les 12 variables + Doc2Vec (12 colonnes) : 0,1233 en CV et 0,1260 sur le test, pour quelques minutes de calcul. C'est presque aussi bien.

---

## 5. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait changer les écarts, surtout pour les textes qui ajoutent beaucoup de colonnes.
- **Une taille approximative.** On divise les colonnes par 2 à chaque essai : on trouve donc un ordre de grandeur, pas la meilleure taille exacte.
- **La SVD et la PCA ne regardent pas la danceability.** Elles gardent ce qui change le plus d'un texte à l'autre, que ce soit utile pour la prédire ou non.
- **48 modèles comparés sur les mêmes 5 plis**, qui servent aussi à choisir la version de chaque texte. Le meilleur a pu être un peu avantagé par le hasard. C'est pour cela qu'on vérifie sur le test. « Régulier » est une règle de lecture, pas un test statistique.
- **Une part de hasard** : Doc2Vec et le fine-tuning partent de nombres tirés au hasard. Un autre tirage donnerait des scores un peu différents, donc un gain de 0,3 % est à lire avec prudence.
- **BERT fine-tuné : une petite limite reste en validation croisée, même avec le cross-fitting.** Les BERT qui ont prédit les chansons d'entraînement ont appris, entre autres, sur celles du pli évalué. Le test n'est pas concerné, et le gain y est même un peu plus grand.
- **Les textes sont difficiles à expliquer** : on ne sait pas quels mots font monter ou baisser la danceability prédite par BERT ou par Doc2Vec.
- **Les biographies sont courtes** : 109 mots en médiane.
- **Prédiction, pas causalité.** Des paroles typiques des morceaux dansants ne rendent pas un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

---

## 6. Conclusion pour le travail

**Les paroles.** Nous avons représenté les paroles de quatre façons : un TF-IDF, Doc2Vec, BERT et un BERT fine-tuné, qui devine la danceability. Chacune est ajoutée à un modèle XGBoost dont les hyperparamètres et le découpage ne changent pas. Tout ce qui apprend sur les chansons est réappris dans chaque pli, sans jamais voir les morceaux évalués. Pour le BERT fine-tuné, nous avons utilisé le *cross-fitting* : chaque chanson est prédite par un BERT qui ne l'a jamais vue.

**La taille des vecteurs.** Pour chaque texte, nous avons comparé plusieurs nombres de colonnes et gardé celui qui a la plus petite erreur en validation croisée. Peu de colonnes suffisent : 6 pour le TF-IDF (au lieu de 1 000 mots), 12 pour Doc2Vec (au lieu de 100) et 106 pour BERT (au lieu de 256).

**Les résultats.** Ajoutées à la baseline, les quatre représentations réduisent la RMSE en validation croisée sur les cinq plis : de 0,1326 à 0,1284 pour le TF-IDF, 0,1264 pour Doc2Vec, 0,1260 pour BERT et 0,1245 pour le BERT fine-tuné. Selon la méthode, 29 à 57 % de ce gain correspondent au repérage des morceaux instrumentaux. Une fois nos douze variables des paroles présentes (0,1248), il reste peu à gagner : le TF-IDF et BERT n'apportent presque plus rien, Doc2Vec 1,2 % et le BERT fine-tuné 1,3 %. Adapter le modèle de langue à la tâche donne donc le meilleur résultat, mais un Doc2Vec court s'en approche pour un coût bien plus faible.

**Les biographies.** La biographie Wikipédia de l'artiste, résumée par BERT, n'améliore pas le modèle : en validation croisée, l'erreur augmente dans tous les cas, de 2,4 % en plus des douze variables. Elle décrit l'artiste et non la chanson, et ses nombreuses colonnes aident sans doute le modèle à reconnaître les artistes d'entraînement plutôt qu'à prédire de nouveaux artistes.

**Le modèle retenu** réunit les métadonnées, les douze variables des paroles et le score du BERT fine-tuné. Par rapport à la baseline, son erreur baisse de 7,1 % en validation croisée et de 8,1 % sur le test, où il explique 47 % de la variance de la danceability, contre 38 % au départ. L'essentiel de ce gain vient des douze variables. Ces résultats traduisent une amélioration prédictive et non un effet causal.
