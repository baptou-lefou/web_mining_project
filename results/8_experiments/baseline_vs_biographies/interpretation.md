# Apport des biographies des artistes : interprétation

Écrit à partir des CSV de ce dossier, et de ceux de `baseline_vs_lyrics_features/` et des autres expériences sur les paroles (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste.

BERT transforme la biographie Wikipédia de chaque artiste en 256 nombres, d'où le nom **BERT biographie** dans les tableaux. On les donne à XGBoost de trois façons, comme pour les paroles :
- **BERT biographie** : les 256 nombres, tels quels ;
- **BERT biographie (PCA 90 %)** et **(PCA 80 %)** : réduits par une PCA (analyse en composantes principales), qui garde 90 % ou 80 % de ce qui change d'une biographie à l'autre.

| Modèle | Colonnes ajoutées par la biographie | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | – | **0,1248** | **0,0994** | **0,467** | **0,1274** | **0,453** |
| C. Baseline + BERT biographie | 256 | 0,1345 | 0,1075 | 0,382 | 0,1343 | 0,391 |
| C. Baseline + BERT biographie (PCA 90 %) | 150 | 0,1328 | 0,1061 | 0,396 | 0,1331 | 0,402 |
| C. Baseline + BERT biographie (PCA 80 %) | 108 | 0,1329 | 0,1061 | 0,396 | 0,1319 | 0,413 |
| D. Baseline + 12 variables + BERT biographie | 256 | 0,1284 | 0,1026 | 0,436 | 0,1296 | 0,433 |
| D. Baseline + 12 variables + BERT biographie (PCA 90 %) | 150 | 0,1273 | 0,1014 | 0,446 | 0,1278 | 0,449 |
| D. Baseline + 12 variables + BERT biographie (PCA 80 %) | 108 | 0,1276 | 0,1016 | 0,443 | 0,1283 | 0,445 |

## 1. La biographie aide-t-elle en plus des 12 variables ? (D contre B)

**Non : l'erreur augmente, quelle que soit la forme.**

| Effet sur l'erreur (RMSE) | En CV | Plis améliorés | Sur le test |
|---|---:|---:|---:|
| 256 nombres | +2,9 % | 0 sur 5 | +1,7 % |
| PCA 90 % | +2,0 % | 1 sur 5 | +0,3 % |
| PCA 80 % | +2,2 % | 1 sur 5 | +0,7 % |

Un pourcentage positif veut dire « plus d'erreur ». Le test va dans le même sens, avec une perte plus petite.

## 2. Aide-t-elle sans les 12 variables ? (C contre A)

**On ne peut pas l'affirmer : la validation croisée et le test ne sont pas d'accord.**

| Effet sur l'erreur (RMSE) | En CV | Plis améliorés | Sur le test |
|---|---:|---:|---:|
| 256 nombres | +1,4 % | 1 sur 5 | −1,2 % |
| PCA 90 % | +0,2 % | 3 sur 5 | −2,0 % |
| PCA 80 % | +0,2 % | 3 sur 5 | −2,9 % |

- **L'effet dépend beaucoup des artistes évalués.** Avec la PCA à 80 %, il va de −0,0031 à +0,0058 selon le pli.
- **On décide sur la moyenne des 5 plis**, et pas sur une seule mesure : on ne retient donc pas la biographie, même si le test lui est favorable ici.

## 3. La PCA aide-t-elle ?

**Un peu, mais pas assez.** Par rapport aux 256 nombres, elle fait baisser l'erreur en CV de 1,2 % avec la baseline, et de 0,6 à 0,8 % avec les 12 variables. L'erreur reste pourtant plus élevée que sans biographie.

Garder 90 % ou 80 % de la variance donne presque le même résultat, à 0,0002 près. La PCA à 90 % est juste devant dans les deux cas : c'est elle qu'on reprend dans les deux expériences qui réunissent les paroles et la biographie.

![Nombre de composantes gardées par la PCA, pour BERT biographie](figures/pca_components.png)

La courbe montre la part de la variance gardée avec 1, 2, 3… composantes. Il en reste 150 sur 256 pour garder 90 % de la variance, et 108 pour 80 %, presque comme pour BERT paroles (149 et 106).

**Pourquoi la biographie n'aide-t-elle pas plus ?** Ce sont des hypothèses, le script ne les teste pas :
- **toutes les chansons d'un artiste ont la même biographie.** Avec beaucoup de colonnes, XGBoost peut s'en servir pour reconnaître les artistes du train et retenir leur danceability. Cela ne sert à rien pour un artiste nouveau, et tous ceux qu'on évalue le sont ;
- **il y a peu de biographies** : 3 759 dans le train, pour 256 colonnes, et encore 108 avec la PCA la plus forte ;
- **elle décrit l'artiste, pas la chanson** : elle ne dit pas lequel de ses morceaux est le plus dansant.

## 4. Biographie ou paroles ?

| RMSE en CV | TF-IDF | Doc2Vec | BERT paroles | BERT paroles fine-tuné | BERT biographie (PCA 90 %) |
|---|---:|---:|---:|---:|---:|
| Ajouté à la baseline (C) | 0,1281 | 0,1273 | 0,1263 | **0,1245** | 0,1328 |
| Ajouté à la baseline + 12 variables (D) | 0,1250 | 0,1241 | 0,1247 | **0,1232** | 0,1273 |

**Les paroles sont plus utiles que la biographie**, quelle que soit la façon de les transformer en nombres.

## 5. Quel modèle garder ?

**La baseline + les 12 variables, sans la biographie.** Deux autres expériences vérifient si la biographie aide quand les paroles sont déjà représentées par un vecteur ou un score : avec [Doc2Vec](../baseline_vs_doc2vec_biographies/interpretation.md), puis avec le [BERT fine-tuné](../baseline_vs_best_texts/interpretation.md).

## 6. Limites

- **Les biographies sont courtes** : 109 mots en médiane.
- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait réduire la perte causée par autant de colonnes.
- **5 plis seulement**, et des effets qui changent beaucoup d'un pli à l'autre.
- **Prédiction, pas causalité.** Une biographie ne rend pas un morceau dansant : elle renseigne sur le style de l'artiste.

## 7. Conclusion pour le travail

Nous avons cherché à savoir si la biographie Wikipédia d'un artiste aide à prédire la danceability de ses chansons. BERT transforme chaque biographie en 256 nombres, donnés à XGBoost tels quels ou réduits par une analyse en composantes principales. Ajoutés à la baseline et aux douze variables des paroles, ces nombres rendent le modèle moins bon : l'erreur augmente de 2,9 % en validation croisée sans réduction, de 2,0 % en gardant 90 % de la variance et de 2,2 % en gardant 80 %. Le test va dans le même sens. Sans les paroles, l'effet est presque nul en validation croisée une fois la réduction faite, et il change de signe selon les artistes évalués. La biographie décrit l'artiste et non la chanson, et le train n'en compte que 3 759 : c'est sans doute trop peu pour apprendre à partir d'autant de colonnes. Nous ne la retenons donc pas. Ces résultats portent sur la qualité de la prédiction, pas sur un effet causal.
