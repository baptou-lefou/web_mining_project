# Doc2Vec et biographies ensemble : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_pca/` et `baseline_vs_biographies/` (lancements du 24/12/2026). À relire si l'un de ces scripts est relancé.

On donne à XGBoost deux textes à la fois, chacun réduit par une PCA (analyse en composantes principales) :
- **Doc2Vec (PCA 80 %)** : les paroles de la chanson, résumées en 50 nombres par Doc2Vec, puis en 37 par la PCA ;
- **BERT biographie (PCA 90 %)** : la biographie Wikipédia de l'artiste, résumée en 256 nombres par BERT, puis en 150 par la PCA.

Pour chaque texte, on a pris la forme qui a la plus petite erreur en validation croisée. Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste.

| Modèle | Colonnes ajoutées par les textes | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| B. Baseline + 12 variables | – | 0,1248 | 0,0994 | 0,467 | 0,1274 | 0,453 |
| C. Baseline + Doc2Vec (PCA 80 %) | 37 | 0,1269 | 0,1014 | 0,449 | 0,1295 | 0,434 |
| C. Baseline + BERT biographie (PCA 90 %) | 150 | 0,1328 | 0,1061 | 0,396 | 0,1331 | 0,402 |
| C. Baseline + Doc2Vec (PCA 80 %) + BERT biographie (PCA 90 %) | 187 | 0,1288 | 0,1029 | 0,433 | 0,1280 | 0,448 |
| **D. Baseline + 12 variables + Doc2Vec (PCA 80 %)** | 37 | **0,1239** | **0,0988** | **0,475** | **0,1261** | **0,464** |
| D. Baseline + 12 variables + BERT biographie (PCA 90 %) | 150 | 0,1273 | 0,1014 | 0,446 | 0,1278 | 0,449 |
| D. Baseline + 12 variables + Doc2Vec (PCA 80 %) + BERT biographie (PCA 90 %) | 187 | 0,1262 | 0,1004 | 0,456 | 0,1267 | 0,458 |

## 1. La biographie aide-t-elle quand Doc2Vec est déjà là ?

**Non : en validation croisée, l'erreur augmente, sans puis avec les 12 variables.**

| On ajoute la biographie à… | RMSE en CV, avant | RMSE en CV, après | Effet en CV | Plis améliorés | Effet sur le test |
|---|---:|---:|---:|---:|---:|
| la baseline + Doc2Vec (C) | 0,1269 | 0,1288 | +1,5 % | 1 sur 5 | −1,2 % |
| la baseline + 12 variables + Doc2Vec (D) | 0,1239 | 0,1262 | +1,8 % | 1 sur 5 | +0,5 % |

Un pourcentage positif veut dire « plus d'erreur ».

- **Avec les 12 variables**, la validation croisée et le test sont d'accord : la biographie rend le modèle moins bon.
- **Sans elles**, ils ne sont pas d'accord : l'erreur baisse sur le test. On décide sur la moyenne des 5 plis, pas sur une seule mesure, donc on ne retient pas la biographie.

C'est la même conclusion que dans l'[expérience sur les biographies seules](../baseline_vs_biographies/interpretation.md).

## 2. Et Doc2Vec, aide-t-il quand la biographie est déjà là ?

**Oui, sur les 5 plis.** L'erreur en CV baisse de 3,0 % avec la baseline (de 0,1328 à 0,1288), et de 0,9 % avec les 12 variables (de 0,1273 à 0,1262), même si l'un de ces cinq derniers gains est presque nul. Le test le confirme.

Les paroles restent donc utiles à côté de la biographie, mais pas l'inverse.

## 3. Pourquoi la biographie n'aide-t-elle pas ?

Ce sont des hypothèses, le script ne les teste pas :
- **toutes les chansons d'un artiste ont la même biographie.** XGBoost peut s'en servir pour reconnaître les artistes du train et retenir leur danceability. Cela ne sert à rien pour un artiste nouveau, et tous ceux qu'on évalue le sont ;
- **elle prend beaucoup de place** : 150 colonnes, contre 37 pour les paroles ;
- **elle décrit l'artiste, pas la chanson.**

## 4. Quel modèle garder ?

**Ici, la baseline + les 12 variables + Doc2Vec (PCA 80 %), sans la biographie.** C'est le meilleur des modèles sans fine-tuning, en CV (0,1239) comme sur le test (0,1261).

Le meilleur de toutes nos expériences reste celui qui utilise le [BERT fine-tuné](../baseline_vs_lyrics_bert_finetuned/interpretation.md) : 0,1232 en CV et 0,1249 sur le test.

## 5. Limites

- **5 plis seulement**, et un effet qui change beaucoup de l'un à l'autre : avec les 12 variables, la biographie change la RMSE de −0,0010 à +0,0056 selon le pli.
- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait réduire la perte causée par autant de colonnes.
- **Les biographies sont courtes** : 109 mots en médiane.
- **Prédiction, pas causalité.** Ni des paroles ni une biographie ne rendent un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 6. Conclusion pour le travail

Nous avons donné au même modèle les paroles, représentées par Doc2Vec, et la biographie de l'artiste, représentée par BERT, chacune réduite par une analyse en composantes principales. La biographie n'améliore pas un modèle qui a déjà les paroles : avec les douze variables, la RMSE en validation croisée passe de 0,1239 à 0,1262, soit 1,8 % d'erreur en plus, et le test va dans le même sens (de 0,1261 à 0,1267). Doc2Vec, lui, reste utile en présence de la biographie, sur les cinq plis. La biographie décrit l'artiste et non la chanson, et ses nombreuses colonnes aident sans doute le modèle à reconnaître les artistes d'entraînement plutôt qu'à prédire de nouveaux artistes. Nous gardons donc Doc2Vec sans la biographie. Ces résultats portent sur la qualité de la prédiction, pas sur un effet causal.
