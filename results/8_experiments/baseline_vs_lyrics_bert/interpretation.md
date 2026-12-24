# Apport des vecteurs BERT des paroles : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/`, `baseline_vs_lyrics_tfidf/` et `baseline_vs_lyrics_doc2vec/` (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que le modèle de référence ».

Le vecteur BERT est réduit de **768 à 256 dimensions**, pour limiter le surapprentissage et se rapprocher de la taille des vecteurs Doc2Vec. Les raisons et les références sont dans le [README de la partie 6](../../6_text_mining/lyrics/README.md).

| Modèle | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| A. Baseline | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| **B. Baseline + 12 variables** | **0,1248** | **0,0994** | **0,467** | **0,1274** | **0,453** |
| C. Baseline + BERT paroles | 0,1263 | 0,1010 | 0,455 | 0,1299 | 0,431 |
| D. Baseline + 12 variables + BERT paroles | 0,1247 | 0,0995 | 0,469 | 0,1272 | 0,455 |

## 1. BERT aide-t-il à prédire la danceability ? (C contre A)

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + BERT paroles (C) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1263** | 0,0063 (−4,7 %) | 5 / 5 |
| MAE en CV | 0,1053 | **0,1010** | 0,0044 (−4,2 %) | 5 / 5 |
| R² en CV | 0,399 | **0,455** | +0,056 | 5 / 5 |
| RMSE sur le test | 0,1359 | **0,1299** | 0,0060 (−4,4 %) | – |
| R² sur le test | 0,377 | **0,431** | +0,054 | – |

- **Stabilité** : le gain de RMSE va de 0,0049 à 0,0083 selon le pli. Il est donc toujours nettement positif.
- **Le test confirme la CV** : le gain y est presque identique, sur des artistes jamais vus.

## 2. Une partie de ce gain vient des instrumentaux

Un morceau instrumental n'a pas de paroles : ses 256 cases sont vides. XGBoost traite les cases vides à part, donc **BERT révèle aussi quels morceaux sont instrumentaux.** Or cette information seule améliore déjà la baseline.

| Ajout à la baseline | RMSE en CV | Gain | Plis améliorés |
|---|---:|---:|---:|
| `is_instrumental` seule | 0,1302 | 0,0024 | 5 / 5 |
| BERT paroles (256 nombres) | 0,1263 | 0,0063 | 5 / 5 |

- **Plus d'un tiers du gain** de BERT (38 %) correspond à ce que donne déjà `is_instrumental`.
- **Le reste vient bien des paroles** : BERT fait mieux que `is_instrumental` de 0,0039, sur les 5 plis.

## 3. BERT fait-il mieux que le TF-IDF et Doc2Vec ?

**Oui s'il est seul avec la baseline, non une fois les 12 variables présentes.**

| RMSE en CV | TF-IDF (1 000 colonnes) | Doc2Vec (50 colonnes) | BERT paroles (256 colonnes) |
|---|---:|---:|---:|
| Ajouté à la baseline (C) | 0,1281 | 0,1273 | **0,1263** |
| Ajouté à la baseline + 12 variables (D) | 0,1250 | **0,1241** | 0,1247 |

- **Seul avec la baseline**, BERT bat le TF-IDF et Doc2Vec sur les 5 plis. Sur le test, il est toutefois à égalité avec Doc2Vec (0,1299 contre 0,1298).
- **Avec les 12 variables**, c'est Doc2Vec qui fait mieux que BERT, sur les 5 plis.

## 4. Fait-il mieux que les 12 variables ? (C contre B)

**Non : les 12 variables font mieux sur les 5 plis** (0,1248 contre 0,1263). BERT s'en approche toutefois plus que les deux autres méthodes : son gain représente 81 % du leur, contre 67 % pour Doc2Vec et 57 % pour le TF-IDF.

`words_per_minute` ajoutée seule à la baseline (0,1257) fait à peu près aussi bien que les 256 nombres de BERT : elle est meilleure sur 3 plis sur 5.

## 5. Apporte-t-il quelque chose en plus des 12 variables ? (D contre B)

**Non, le résultat n'est pas concluant.**

| Mesure | + 12 variables (B) | + 12 variables + BERT paroles (D) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1248 | 0,1247 | 0,0001 (−0,1 %) | 3 / 5 |
| MAE en CV | 0,0994 | 0,0995 | −0,0001 | 1 / 5 |
| R² en CV | 0,467 | 0,469 | +0,001 | 3 / 5 |
| RMSE sur le test | 0,1274 | 0,1272 | 0,0002 (−0,2 %) | – |
| R² sur le test | 0,453 | 0,455 | +0,002 | – |

- **Le gain change de signe selon le pli** : de −0,0006 à +0,0005. On ne peut donc pas le distinguer d'un effet du hasard.
- **L'inverse n'est pas vrai** : ajouter les 12 variables à BERT (D contre C) fait baisser l'erreur de 0,0016, sur les 5 plis.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- les 12 variables apportent deux fois moins à BERT (0,0016) qu'à Doc2Vec (0,0032). BERT contient donc sans doute déjà une partie de leur information, comme le ton ou la répétition, puisqu'il lit le texte en entier ;
- 256 colonnes donnent au modèle plus d'occasions d'apprendre des détails propres au train que les 50 de Doc2Vec ;
- BERT résume le sens des phrases. Or la danceability dépend surtout du rythme, que le débit des paroles décrit mieux que leur sens.

## 6. Quel modèle garder ?

**Dans cette expérience, le modèle B (baseline + 12 variables).** La RMSE de D est à peine plus basse, sur 3 plis seulement, et sa MAE n'est pas meilleure. À performance égale, on garde le modèle le plus simple : 15 variables au lieu de 271.

Parmi les trois représentations des paroles (TF-IDF, Doc2Vec et BERT), le meilleur modèle est **la baseline + les 12 variables + Doc2Vec** (RMSE de 0,1241 en CV). Une [autre expérience](../baseline_vs_lyrics_pca/interpretation.md) réduit les 256 nombres de BERT avec une PCA : le gain sur les 12 variables reste trop irrégulier pour conclure.

## 7. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Avec 256 colonnes de plus, un nouveau réglage pourrait donner un autre résultat.
- **256 dimensions sur 768** : le script ne teste pas le vecteur complet.
- **BERT n'est pas adapté à notre tâche** : il a été entraîné sur des textes courants, pas sur des paroles, et jamais pour prédire la danceability. Le fine-tuning est mesuré dans une [autre expérience](../baseline_vs_lyrics_bert_finetuned/interpretation.md).
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique.
- **Prédiction, pas causalité.** Un sens fréquent dans les morceaux dansants ne rend pas un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 8. Conclusion pour le travail

Nous avons mesuré l'apport de BERT, qui résume le sens des paroles de chaque morceau en 256 nombres, à un modèle XGBoost dont les hyperparamètres et le découpage restent identiques. Le modèle de langue est déjà entraîné et n'apprend rien sur nos données : ses vecteurs sont donc les mêmes dans tous les plis. Ajouté à la baseline, BERT réduit la RMSE en validation croisée de 0,1326 à 0,1263, soit 4,7 %, sur les cinq plis, et le test confirme ce gain. C'est la meilleure des trois représentations du texte en validation croisée, devant Doc2Vec et le TF-IDF. Elle reste cependant derrière les douze variables construites à partir des paroles, dont la RMSE est de 0,1248. Une fois ces variables présentes, BERT n'apporte plus de gain concluant : la RMSE est de 0,1247 et trois plis sur cinq seulement s'améliorent. Les vecteurs BERT aident donc à prédire la danceability, mais nos variables contiennent déjà l'essentiel de cette information. Ces résultats traduisent une amélioration prédictive et non un effet causal.
