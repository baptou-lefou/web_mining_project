# PCA sur les vecteurs des paroles : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/`, `baseline_vs_lyrics_doc2vec/`, `baseline_vs_lyrics_bert/` et `baseline_vs_lyrics_bert_finetuned/` (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste.

Une **PCA** (analyse en composantes principales) remplace les colonnes d'un vecteur par de nouvelles colonnes, les composantes, rangées de la plus à la moins importante. On garde les premières, jusqu'à conserver 90 % ou 80 % de la variance, c'est-à-dire de ce qui change d'une chanson à l'autre.

| Vecteur ajouté | Colonnes | Avec la baseline (C) : RMSE en CV | RMSE test | Avec la baseline + 12 variables (D) : RMSE en CV | RMSE test |
|---|---:|---:|---:|---:|---:|
| Aucun | – | 0,1326 | 0,1359 | 0,1248 | 0,1274 |
| Doc2Vec entier | 50 | 0,1273 | 0,1298 | 0,1241 | 0,1263 |
| Doc2Vec, PCA 90 % | 43 | 0,1270 | 0,1294 | 0,1239 | 0,1261 |
| Doc2Vec, PCA 80 % | 37 | 0,1269 | 0,1295 | 0,1239 | 0,1261 |
| BERT paroles entier | 256 | 0,1263 | 0,1299 | 0,1247 | 0,1272 |
| BERT paroles, PCA 90 % | 149 | 0,1260 | 0,1295 | 0,1244 | 0,1270 |
| BERT paroles, PCA 80 % | 106 | 0,1260 | 0,1296 | 0,1245 | 0,1269 |

Le nombre de colonnes est celui du modèle final, appris sur tout le train. Il peut changer un peu d'un pli à l'autre, puisque la PCA est réapprise à chaque fois.

## 1. La PCA aide-t-elle ?

**À peine : l'erreur baisse un peu, mais le gain est minuscule.**

Ici, chaque modèle est comparé **au même modèle sans PCA** : l'écart vient donc de la PCA seule. Un pourcentage négatif veut dire « moins d'erreur ».

| Effet de la PCA sur la RMSE | Avec la baseline (C), en CV | Sur le test | Avec les 12 variables (D), en CV | Sur le test |
|---|---:|---:|---:|---:|
| Doc2Vec, PCA 90 % | −0,3 % (3 sur 5) | −0,3 % | −0,2 % (4 sur 5) | −0,1 % |
| Doc2Vec, PCA 80 % | −0,4 % (4 sur 5) | −0,2 % | −0,2 % (3 sur 5) | −0,1 % |
| BERT paroles, PCA 90 % | −0,2 % (5 sur 5) | −0,3 % | −0,2 % (3 sur 5) | −0,1 % |
| BERT paroles, PCA 80 % | −0,2 % (4 sur 5) | −0,2 % | −0,1 % (4 sur 5) | −0,2 % |

Entre parenthèses : le nombre de plis améliorés.

- **Tous les écarts vont dans le bon sens**, en validation croisée comme sur le test. Mais ils ne dépassent pas 0,4 %, et un seul des huit modèles s'améliore sur les 5 plis.
- **Le vrai intérêt est ailleurs : on retire beaucoup de colonnes sans rien perdre.** BERT passe de 256 colonnes à 149 ou 106, et Doc2Vec de 50 à 43 ou 37.

## 2. Faut-il garder 90 % ou 80 % de la variance ?

**Les deux se valent** : entre les deux seuils, la RMSE en CV ne change jamais de plus de 0,0001. S'il fallait choisir, on prendrait 80 % : le même résultat, avec moins de colonnes.

![Nombre de composantes gardées par la PCA, pour Doc2Vec et pour BERT paroles](figures/pca_components.png)

La courbe montre la part de la variance gardée avec 1, 2, 3… composantes. Les pointillés partent de chaque seuil et descendent jusqu'au nombre de composantes gardées :
- **Doc2Vec** : la courbe est presque droite. Chaque composante apporte à peu près autant que les autres, donc il faut en garder presque toutes : 43 ou 37 sur 50 ;
- **BERT paroles** : la courbe monte plus vite au début. Les premières composantes en disent plus que les dernières, donc on peut en retirer beaucoup plus : il en reste 149 ou 106 sur 256.

## 3. Les vecteurs réduits aident-ils en plus des 12 variables ? (D contre B)

| Ajouté à la baseline + 12 variables | RMSE en CV | Contre B | Plis améliorés | Contre B, sur le test |
|---|---:|---:|---:|---:|
| Rien (B) | 0,1248 | – | – | – |
| Doc2Vec entier | 0,1241 | −0,5 % | 5 sur 5 | −0,9 % |
| Doc2Vec, PCA 90 % | 0,1239 | −0,7 % | 5 sur 5 | −1,0 % |
| Doc2Vec, PCA 80 % | 0,1239 | −0,7 % | 5 sur 5 | −1,0 % |
| BERT paroles entier | 0,1247 | −0,1 % | 3 sur 5 | −0,2 % |
| BERT paroles, PCA 90 % | 0,1244 | −0,3 % | 3 sur 5 | −0,3 % |
| BERT paroles, PCA 80 % | 0,1245 | −0,3 % | 3 sur 5 | −0,4 % |

- **Doc2Vec : oui, comme avant.** Le gain reste petit, mais il est présent sur les 5 plis.
- **BERT : toujours pas nettement.** La PCA l'améliore un peu, mais le gain n'apparaît que sur 3 plis sur 5. On ne peut pas conclure.

## 4. Cela change-t-il le choix du modèle ?

**Non.** Le meilleur modèle avec PCA est la baseline + les 12 variables + Doc2Vec réduit : 0,1239 en CV et 0,1261 sur le test. Il reste derrière celui qui utilise le [BERT fine-tuné](../baseline_vs_lyrics_bert_finetuned/interpretation.md) : 0,1232 et 0,1249, et il est meilleur sur 4 plis sur 5.

## 5. Comment l'expliquer ?

Ce sont des hypothèses, le script ne les teste pas :
- **les colonnes d'un vecteur se répètent en partie** : 106 composantes suffisent pour garder 80 % de la variance des 256 colonnes de BERT. La PCA retire ces répétitions, donc on ne perd presque rien ;
- **la PCA ne sait pas ce qu'on veut prédire.** Elle garde ce qui change le plus d'une chanson à l'autre, que ce soit lié à la danceability ou non. Elle simplifie le vecteur, mais n'y ajoute aucune information ;
- **XGBoost fait déjà un tri** : à chaque coupe, il choisit la colonne la plus utile. Réduire les colonnes à l'avance change donc peu de choses pour lui.

## 6. Est-ce que cela se fait en pratique ?

**Oui, pour des vecteurs comme ceux de BERT ou de Doc2Vec.**

- **Le seuil** : garder une part de variance fixée à l'avance est une pratique courante, même si le choix du seuil reste subjectif ([Jolliffe et Cadima, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/), qui citent 70 %). C'est pour cela qu'on en essaie deux.
- **Le résultat** : [Zhang et al. (2024)](https://arxiv.org/abs/2403.14001) réduisent de presque 50 % des vecteurs de phrases avec une PCA, sans perte importante. Nos résultats vont dans le même sens.
- **Pour un TF-IDF, non** : on utilise plutôt une autre méthode, la SVD tronquée. Les raisons sont dans le [README des paroles](../../6_text_mining/lyrics/README.md).

## 7. Limites

- **Deux seuils seulement**, 90 % et 80 %.
- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait changer les écarts.
- **5 plis seulement**, et des écarts très petits : l'ordre exact des modèles avec et sans PCA n'est pas sûr.
- **Prédiction, pas causalité.**
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 8. Conclusion pour le travail

Nous avons cherché à savoir si les vecteurs Doc2Vec et BERT des paroles deviennent plus utiles une fois réduits par une analyse en composantes principales. La PCA est réapprise dans chaque pli, sur les morceaux d'entraînement seulement, et garde 90 % ou 80 % de la variance. BERT passe ainsi de 256 à 149 ou 106 colonnes, et Doc2Vec de 50 à 43 ou 37. L'erreur baisse à peine, de 0,1 à 0,4 % en validation croisée, et rarement sur les cinq plis. Les deux seuils donnent presque les mêmes résultats. La PCA permet donc de retirer plus de la moitié des colonnes de BERT sans perdre en précision, mais elle ne rend pas ces vecteurs beaucoup plus utiles. Le meilleur modèle avec PCA atteint une RMSE de 0,1239, contre 0,1232 avec le BERT fine-tuné : adapter le modèle de langue à la tâche aide davantage que réduire un résumé général du texte. Nous n'avons pas appliqué la PCA au TF-IDF, car chacune de ses colonnes correspond à un mot, que XGBoost peut utiliser directement. Ces résultats traduisent une amélioration prédictive et non un effet causal.
