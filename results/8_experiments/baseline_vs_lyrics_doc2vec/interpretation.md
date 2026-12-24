# Apport du Doc2Vec des paroles : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/` et `baseline_vs_lyrics_tfidf/` (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que le modèle de référence ».

| Modèle | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| A. Baseline | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| B. Baseline + 12 variables | 0,1248 | 0,0994 | 0,467 | 0,1274 | 0,453 |
| C. Baseline + Doc2Vec | 0,1273 | 0,1019 | 0,445 | 0,1298 | 0,432 |
| **D. Baseline + 12 variables + Doc2Vec** | **0,1241** | **0,0990** | **0,473** | **0,1263** | **0,462** |

## 1. Doc2Vec aide-t-il à prédire la danceability ? (C contre A)

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + Doc2Vec (C) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1273** | 0,0052 (−3,9 %) | 5 / 5 |
| MAE en CV | 0,1053 | **0,1019** | 0,0034 (−3,2 %) | 5 / 5 |
| R² en CV | 0,399 | **0,445** | +0,046 | 5 / 5 |
| RMSE sur le test | 0,1359 | **0,1298** | 0,0061 (−4,5 %) | – |
| R² sur le test | 0,377 | **0,432** | +0,055 | – |

- **Stabilité** : le gain de RMSE va de 0,0039 à 0,0072 selon le pli. Il est donc toujours nettement positif.
- **Le test confirme la CV** : le gain y est même un peu plus grand, sur des artistes jamais vus.

## 2. Une partie de ce gain vient des instrumentaux

Un morceau instrumental n'a pas de paroles : ses 50 cases sont vides. XGBoost traite les cases vides à part, donc **Doc2Vec révèle aussi quels morceaux sont instrumentaux.** Or cette information seule améliore déjà la baseline.

| Ajout à la baseline | RMSE en CV | Gain | Plis améliorés |
|---|---:|---:|---:|
| `is_instrumental` seule | 0,1302 | 0,0024 | 5 / 5 |
| Doc2Vec (50 nombres) | 0,1273 | 0,0052 | 5 / 5 |

- **Un peu moins de la moitié du gain** de Doc2Vec (45 %) correspond à ce que donne déjà `is_instrumental`.
- **Le reste vient bien des paroles** : Doc2Vec fait mieux que `is_instrumental` de 0,0029, sur les 5 plis.

## 3. Doc2Vec fait-il mieux que le TF-IDF ?

**Oui, un peu, sur les 5 plis et avec 20 fois moins de colonnes.**

| Vecteurs ajoutés à | TF-IDF (1 000 colonnes) | Doc2Vec (50 colonnes) | Gain | Plis où Doc2Vec est meilleur |
|---|---:|---:|---:|---:|
| la baseline (C) | 0,1281 | **0,1273** | 0,0007 | 5 / 5 |
| la baseline + les 12 variables (D) | 0,1250 | **0,1241** | 0,0009 | 5 / 5 |

## 4. Fait-il mieux que les 12 variables ? (C contre B)

**Non : les 12 variables font mieux sur les 5 plis** (0,1248 contre 0,1273). Le gain de Doc2Vec représente 67 % du leur.

`words_per_minute` ajoutée seule à la baseline (0,1257) fait mieux que Doc2Vec sur 4 plis sur 5. Le débit des paroles reste donc l'information la plus utile.

## 5. Apporte-t-il quelque chose en plus des 12 variables ? (D contre B)

**Oui, un petit gain, mais présent sur les 5 plis.**

| Mesure | + 12 variables (B) | + 12 variables + Doc2Vec (D) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1248 | **0,1241** | 0,0007 (−0,5 %) | 5 / 5 |
| MAE en CV | 0,0994 | **0,0990** | 0,0005 (−0,5 %) | 5 / 5 |
| R² en CV | 0,467 | **0,473** | +0,006 | 5 / 5 |
| RMSE sur le test | 0,1274 | **0,1263** | 0,0011 (−0,9 %) | – |
| R² sur le test | 0,453 | **0,462** | +0,010 | – |

- **Le gain est petit** : de 0,0002 à 0,0010 selon le pli. Le test va dans le même sens.
- **C'est une différence avec le TF-IDF**, qui n'ajoutait rien aux 12 variables (1 pli amélioré sur 5).
- **Les 12 variables restent indispensables** : les ajouter à Doc2Vec (D contre C) fait baisser l'erreur de 0,0032, sur les 5 plis.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- les 12 variables décrivent surtout la forme des paroles (débit, répétition, vocalises) et leur ton. Doc2Vec rapproche les chansons qui utilisent des mots proches : il peut donc ajouter une information sur leur sujet ;
- 50 nombres donnent au modèle moins d'occasions d'apprendre des détails propres au train que 1 000 colonnes presque toujours à zéro ;
- comme le TF-IDF, Doc2Vec ne donne pas le nombre de mots : il est difficile d'en déduire le débit, la variable la plus utile. C'est sans doute pourquoi il ne remplace pas les 12 variables.

## 6. Quel modèle garder ?

**Le modèle D (baseline + 12 variables + Doc2Vec)** : parmi les quatre modèles comparés ici, il a la plus petite erreur en CV. Le choix se fait sur la CV, et le test va dans le même sens.

En contrepartie, il ajoute 50 colonnes qui ne s'interprètent pas. Si le but est d'expliquer les prédictions plutôt que de gagner un peu en précision, le modèle B reste un bon choix.

## 7. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait donner un autre résultat.
- **Un seul réglage de Doc2Vec** : 50 dimensions, version PV-DBOW, 20 lectures. Le script n'en compare pas d'autres.
- **Une seule graine** : Doc2Vec part de nombres tirés au hasard. Une autre graine donnerait des vecteurs un peu différents, donc le petit gain de D est à lire avec prudence. C'est surtout vrai pour le pli 5, où ce gain n'est que de 0,0002.
- **L'ordre des mots est ignoré** par la version PV-DBOW, et les mots vides ont été retirés.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique.
- **Prédiction, pas causalité.** Un sujet fréquent dans les morceaux dansants ne rend pas un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 8. Conclusion pour le travail

Nous avons mesuré l'apport de Doc2Vec, qui résume les paroles de chaque morceau en 50 nombres, à un modèle XGBoost dont les hyperparamètres et le découpage restent identiques. Doc2Vec est réappris dans chaque pli, sans jamais voir les morceaux évalués. Ajouté à la baseline, il réduit la RMSE en validation croisée de 0,1326 à 0,1273, soit 3,9 %, sur les cinq plis, et le test confirme ce gain. Un peu moins de la moitié s'explique par le repérage des morceaux instrumentaux. Doc2Vec fait légèrement mieux que le TF-IDF avec vingt fois moins de colonnes, mais moins bien que les douze variables construites à partir des paroles. Contrairement au TF-IDF, il apporte encore quelque chose une fois ces variables présentes : la RMSE passe de 0,1248 à 0,1241, et les cinq plis s'améliorent. Ce gain reste faible, de l'ordre de 0,5 %. Doc2Vec complète donc nos variables sans les remplacer. Ces résultats traduisent une amélioration prédictive et non un effet causal.
