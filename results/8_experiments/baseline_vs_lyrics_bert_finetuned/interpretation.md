# Apport du BERT fine-tuné : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/`, `baseline_vs_lyrics_tfidf/`, `baseline_vs_lyrics_doc2vec/` et `baseline_vs_lyrics_bert/` (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste. Un gain positif veut dire « mieux que le modèle de référence ».

Le BERT fine-tuné ajoute **une seule colonne** : la danceability qu'il devine en lisant les paroles. Chaque chanson est prédite par un BERT qui ne l'a jamais vue : c'est le **cross-fitting**. Le [README de la partie 6](../../6_text_mining/lyrics/README.md#le-cross-fitting--pourquoi-6-bert-) l'explique avec un schéma, et dit pourquoi on donne ce score à XGBoost plutôt que le nouveau vecteur de BERT.

| Modèle | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| A. Baseline | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| B. Baseline + 12 variables | 0,1248 | 0,0994 | 0,467 | 0,1274 | 0,453 |
| C. Baseline + BERT paroles fine-tuné | 0,1245 | 0,0989 | 0,469 | 0,1264 | 0,461 |
| **D. Baseline + 12 variables + BERT paroles fine-tuné** | **0,1232** | **0,0978** | **0,481** | **0,1249** | **0,474** |

## 1. Le BERT fine-tuné aide-t-il à prédire la danceability ? (C contre A)

**Oui, et le gain est stable.**

| Mesure | Baseline (A) | + BERT paroles fine-tuné (C) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1326 | **0,1245** | 0,0080 (−6,1 %) | 5 / 5 |
| MAE en CV | 0,1053 | **0,0989** | 0,0064 (−6,1 %) | 5 / 5 |
| R² en CV | 0,399 | **0,469** | +0,070 | 5 / 5 |
| RMSE sur le test | 0,1359 | **0,1264** | 0,0095 (−7,0 %) | – |
| R² sur le test | 0,377 | **0,461** | +0,084 | – |

- **Stabilité** : le gain de RMSE va de 0,0053 à 0,0113 selon le pli. Il est donc toujours nettement positif.
- **Le test confirme la CV**, sur des artistes jamais vus.

## 2. Une partie de ce gain vient des instrumentaux

Un morceau instrumental n'a pas de paroles : son score est vide, et XGBoost le voit. Or savoir qu'un morceau est instrumental améliore déjà la baseline.

| Ajout à la baseline | RMSE en CV | Gain | Plis améliorés |
|---|---:|---:|---:|
| `is_instrumental` seule | 0,1302 | 0,0024 | 5 / 5 |
| BERT paroles fine-tuné (1 nombre) | 0,1245 | 0,0080 | 5 / 5 |

- **Un peu moins d'un tiers du gain** (29 %) correspond à ce que donne déjà `is_instrumental`.
- **Le reste vient bien des paroles** : le score de BERT fait mieux que `is_instrumental` de 0,0057, sur les 5 plis.

## 3. Le fine-tuning fait-il mieux que les autres représentations ?

**Oui, dans les deux cas.**

| RMSE en CV | TF-IDF (1 000 colonnes) | Doc2Vec (50) | BERT paroles (256) | BERT paroles fine-tuné (1) |
|---|---:|---:|---:|---:|
| Ajouté à la baseline (C) | 0,1281 | 0,1273 | 0,1263 | **0,1245** |
| Ajouté à la baseline + 12 variables (D) | 0,1250 | 0,1241 | 0,1247 | **0,1232** |

- **Contre le BERT non fine-tuné** : 0,0018 de mieux avec la baseline, et 0,0015 avec les 12 variables, sur 4 plis sur 5 dans les deux cas.
- **Contre Doc2Vec**, la meilleure des trois autres avec les 12 variables : 0,0010 de mieux, sur 4 plis sur 5.
- **Pourquoi ?** Les trois autres méthodes résument le texte sans savoir à quoi il va servir. Le BERT fine-tuné, lui, a appris à y chercher ce qui est lié à la danceability.

## 4. Fait-il mieux que les 12 variables ? (C contre B)

**Il fait aussi bien, pas mieux** : 0,1245 contre 0,1248, avec un gain sur 3 plis seulement.

C'est tout de même un résultat intéressant : à partir du texte seul, BERT retrouve autant d'information utile que 12 variables choisies à la main, dont certaines mesurent le rythme.

## 5. Apporte-t-il quelque chose en plus des 12 variables ? (D contre B)

**Oui : c'est la seule représentation dont le gain dépasse 1 %.**

| Mesure | + 12 variables (B) | + 12 variables + BERT paroles fine-tuné (D) | Gain | Plis améliorés |
|---|---:|---:|---:|---:|
| RMSE en CV | 0,1248 | **0,1232** | 0,0016 (−1,3 %) | 5 / 5 |
| MAE en CV | 0,0994 | **0,0978** | 0,0017 (−1,7 %) | 5 / 5 |
| R² en CV | 0,467 | **0,481** | +0,013 | 5 / 5 |
| RMSE sur le test | 0,1274 | **0,1249** | 0,0025 (−2,0 %) | – |
| R² sur le test | 0,453 | **0,474** | +0,021 | – |

- **Le gain est petit mais régulier** : de 0,0005 à 0,0034 selon le pli, et le test le confirme.
- **Les 12 variables restent utiles** : ajoutées au score de BERT (D contre C), elles font baisser l'erreur de 0,0014, sur les 5 plis. Les deux sources se complètent.

**Comment l'expliquer ?** Ce sont des hypothèses, le script ne les teste pas :
- BERT lit le sens et le vocabulaire, alors que les 12 variables décrivent surtout la forme : le débit, les répétitions, le début du chant. BERT ne voit pas le temps : il ne sait pas si les mots sont chantés vite ou lentement ;
- une seule colonne laisse à XGBoost beaucoup moins d'occasions d'apprendre des détails propres au train que 256 ou 1 000.

## 6. Quel modèle garder ?

**Le modèle D : la baseline + les 12 variables + le BERT fine-tuné.** C'est le meilleur de toutes nos expériences, en CV comme sur le test. Il reste simple pour XGBoost : 16 variables. Une [dernière expérience](../baseline_vs_best_texts/interpretation.md) lui ajoute la biographie de l'artiste : l'erreur augmente, donc on garde ce modèle.

Son prix est le temps de calcul : le fine-tuning demande environ 2 heures sur une carte graphique, alors que les 12 variables se calculent directement à partir du texte, sans carte graphique.

## 7. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait changer les écarts.
- **Les réglages du fine-tuning viennent de la littérature**, et chaque BERT n'a été entraîné qu'une fois. Un autre tirage au hasard donnerait des scores un peu différents.
- **Une petite limite reste en validation croisée, même avec le cross-fitting** : les BERT qui ont prédit les chansons d'entraînement ont appris, entre autres, sur celles du pli évalué. Le test n'est pas concerné, et le gain y est au moins aussi grand.
- **Le score est difficile à expliquer** : on ne sait pas quels mots font monter ou baisser la danceability prédite.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique.
- **Prédiction, pas causalité.** Des paroles typiques des morceaux dansants ne rendent pas un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 8. Conclusion pour le travail

Nous avons entraîné BERT à prédire la danceability à partir des paroles, puis donné sa prédiction à un modèle XGBoost dont les hyperparamètres et le découpage restent identiques. Un modèle devine trop bien les chansons sur lesquelles il s'est entraîné. Nous avons donc utilisé le *cross-fitting* : chaque chanson est prédite par un BERT qui ne l'a jamais vue, cinq pour les plis d'entraînement, et un sixième pour le test. Ajouté à la baseline, ce score réduit la RMSE en validation croisée de 0,1326 à 0,1245, soit 6,1 %, sur les cinq plis. Il fait ainsi mieux que le TF-IDF, Doc2Vec et le BERT non fine-tuné, et aussi bien que les douze variables construites à la main. Surtout, il les complète : ensemble, ils atteignent une RMSE de 0,1232, soit 1,3 % de moins qu'avec les douze variables seules, et le test confirme ce gain (0,1249 contre 0,1274). Adapter le modèle de langue à la tâche est donc plus utile que d'ajouter un résumé général du texte. Ce gain reste modeste au regard du temps de calcul. Ces résultats traduisent une amélioration prédictive et non un effet causal.
