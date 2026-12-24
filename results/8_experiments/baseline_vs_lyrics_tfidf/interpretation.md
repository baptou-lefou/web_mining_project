# Apport du TF-IDF des paroles : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/` (lancements du 23/12/2026). À relire si l'un des deux scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que le modèle de référence ».

| Modèle | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| A. Baseline | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | **0,1248** | **0,0994** | **0,467** | **0,1274** | **0,453** |
| C. Baseline + TF-IDF | 0,1281 | 0,1021 | 0,439 | 0,1314 | 0,418 |
| D. Baseline + 12 variables + TF-IDF | 0,1250 | 0,0997 | 0,466 | 0,1278 | 0,449 |

## 1. Les mots des paroles aident-ils à prédire la danceability ? (C contre A)

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + TF-IDF (C) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1281** | 0,0045 (−3,4 %) | 5 / 5 |
| MAE en CV | 0,1053 | **0,1021** | 0,0032 (−3,0 %) | 5 / 5 |
| R² en CV | 0,399 | **0,439** | +0,040 | 5 / 5 |
| RMSE sur le test | 0,1359 | **0,1314** | 0,0046 (−3,3 %) | – |
| R² sur le test | 0,377 | **0,418** | +0,041 | – |

- **Stabilité** : le gain de RMSE va de 0,0035 à 0,0063 selon le pli. Il est donc toujours nettement positif.
- **Le test confirme la CV** : le gain y est presque identique, sur des artistes jamais vus.

## 2. Une partie de ce gain vient des instrumentaux

Un morceau instrumental n'a pas de paroles : sa ligne de TF-IDF ne contient que des zéros. **Le TF-IDF révèle donc aussi quels morceaux sont instrumentaux.** Or cette information seule améliore déjà la baseline.

| Ajout à la baseline | RMSE en CV | Gain | Plis améliorés |
|---|---:|---:|---:|
| `is_instrumental` seule | 0,1302 | 0,0024 | 5 / 5 |
| TF-IDF (1 000 mots) | 0,1281 | 0,0045 | 5 / 5 |

- **Environ la moitié du gain** du TF-IDF (53 %) correspond à ce que donne déjà `is_instrumental`.
- **Le reste vient bien des mots** : le TF-IDF fait mieux que `is_instrumental` de 0,0021, sur les 5 plis.

## 3. Le TF-IDF fait-il mieux que les 12 variables ? (C contre B)

**Non : les 12 variables font mieux sur les 5 plis** (0,1248 contre 0,1281). Le gain du TF-IDF représente 57 % du leur, avec 1 000 colonnes au lieu de 12.

`words_per_minute` ajoutée seule à la baseline (0,1257) fait déjà mieux que les 1 000 mots, sur les 5 plis. Pour la danceability, le débit des paroles compte donc plus que le choix des mots.

## 4. Apporte-t-il quelque chose en plus des 12 variables ? (D contre B)

**Non.**

| Mesure | + 12 variables (B) | + 12 variables + TF-IDF (D) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | **0,1248** | 0,1250 | −0,0002 | 1 / 5 |
| MAE en CV | **0,0994** | 0,0997 | −0,0003 | 1 / 5 |
| R² en CV | **0,467** | 0,466 | −0,001 | 1 / 5 |
| RMSE sur le test | **0,1274** | 0,1278 | −0,0004 | – |
| R² sur le test | **0,453** | 0,449 | −0,003 | – |

- **L'écart est minuscule** : le TF-IDF ne dégrade pas vraiment le modèle, il n'ajoute rien.
- **L'inverse n'est pas vrai** : ajouter les 12 variables au TF-IDF (D contre C) fait baisser l'erreur de 0,0031, sur les 5 plis. Les 12 variables contiennent donc une information que le TF-IDF n'a pas, alors que le contraire ne se voit pas.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- le TF-IDF ne garde pas la longueur du texte, car chaque vecteur est ramené à la même longueur. Le modèle C connaît la durée du morceau, mais pas son nombre de mots : il lui est donc difficile de retrouver le débit de paroles, la variable la plus utile ;
- ce que disent les mots est sans doute déjà en partie dans le genre musical et dans les 12 variables, comme la répétition ou les vocalises ;
- 1 000 colonnes presque toujours à zéro donnent au modèle beaucoup d'occasions d'apprendre des détails propres au train.

## 5. Quel modèle garder ?

**Le modèle B (baseline + 12 variables)** : il a la plus petite erreur en CV, et il est bien plus simple que D (15 variables au lieu de 1 015). Le choix se fait sur la CV, et le test va dans le même sens.

## 6. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Avec 1 000 colonnes de plus, un nouveau réglage pourrait donner un autre résultat.
- **Le TF-IDF compte les mots** : il ignore leur ordre, leur sens et les synonymes. Ce résultat ne dit rien de Doc2Vec ni de BERT.
- **1 000 mots** : le script ne teste pas d'autre taille de vocabulaire.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique.
- **Prédiction, pas causalité.** Un mot utile au modèle ne rend pas un morceau dansant : il peut simplement être fréquent dans un style dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 7. Conclusion pour le travail

Nous avons mesuré l'apport des mots des paroles, représentés par un TF-IDF de 1 000 mots, à un modèle XGBoost dont les hyperparamètres et le découpage restent identiques. Le vocabulaire et les IDF sont réappris dans chaque pli, sans jamais voir les morceaux évalués. Ajouté à la baseline, le TF-IDF réduit la RMSE en validation croisée de 0,1326 à 0,1281, soit 3,4 %, sur les cinq plis, et le test confirme ce gain. Environ la moitié s'explique toutefois par le repérage des morceaux instrumentaux. Les douze variables construites à partir des paroles font mieux, avec une RMSE de 0,1248. Une fois ces variables présentes, le TF-IDF n'apporte plus rien : la RMSE est de 0,1250 et un seul pli s'améliore. Les mots contiennent donc une information utile, mais nos variables la résument déjà, avec bien moins de colonnes. Nous retenons le modèle fondé sur les douze variables. Ces résultats traduisent une amélioration prédictive et non un effet causal.
