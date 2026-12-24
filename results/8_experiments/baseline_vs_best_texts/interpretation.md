# Le modèle complet (paroles + biographies) : interprétation

Écrit à partir des CSV de ce dossier et de ceux de `baseline_vs_lyrics_features/`, `baseline_vs_lyrics_bert_finetuned/` et `baseline_vs_biographies/` (lancements des 23 et 24/12/2026). À relire si l'un de ces scripts est relancé.

On réunit dans un même modèle la meilleure forme de chaque texte, choisie sur la validation croisée :
- **BERT paroles fine-tuné** : la danceability de la chanson, devinée par BERT à partir de ses paroles (1 colonne) ;
- **BERT biographie (PCA 90 %)** : la biographie Wikipédia de l'artiste, résumée en 256 nombres par BERT, puis réduite par une PCA, l'analyse en composantes principales (150 colonnes).

Tous les modèles sont des XGBoost avec les hyperparamètres de la baseline, les mêmes morceaux et les mêmes 5 plis groupés par artiste.

| Modèle | Colonnes ajoutées par les textes | RMSE en CV | MAE en CV | R² en CV | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | – | 0,1326 | 0,1053 | 0,399 | 0,1359 | 0,377 |
| B. Baseline + 12 variables | – | 0,1248 | 0,0994 | 0,467 | 0,1274 | 0,453 |
| C. Baseline + BERT paroles fine-tuné | 1 | 0,1245 | 0,0989 | 0,469 | 0,1264 | 0,461 |
| C. Baseline + BERT paroles fine-tuné + BERT biographie (PCA 90 %) | 151 | 0,1275 | 0,1017 | 0,443 | 0,1277 | 0,450 |
| **D. Baseline + 12 variables + BERT paroles fine-tuné** | 1 | **0,1232** | **0,0978** | **0,481** | **0,1249** | **0,474** |
| D. Baseline + 12 variables + BERT paroles fine-tuné + BERT biographie (PCA 90 %) | 151 | 0,1265 | 0,1005 | 0,452 | 0,1266 | 0,459 |

## 1. La biographie aide-t-elle quand le BERT fine-tuné est déjà là ?

**Non : l'erreur augmente sur les 5 plis, et le test le confirme.**

| On ajoute la biographie à… | RMSE en CV, avant | RMSE en CV, après | Effet en CV | Plis améliorés | Effet sur le test |
|---|---:|---:|---:|---:|---:|
| la baseline + BERT paroles fine-tuné (C) | 0,1245 | 0,1275 | +2,4 % | 0 sur 5 | +1,1 % |
| la baseline + 12 variables + BERT paroles fine-tuné (D) | 0,1232 | 0,1265 | +2,7 % | 0 sur 5 | +1,4 % |

Un pourcentage positif veut dire « plus d'erreur ».

Le résultat est le même que pour la biographie [sans les paroles](../baseline_vs_biographies/interpretation.md), puis [avec Doc2Vec](../baseline_vs_doc2vec_biographies/interpretation.md).

**Comment l'expliquer ?** C'est une hypothèse, le script ne la teste pas : les 150 colonnes de la biographie sont les mêmes pour toutes les chansons d'un artiste. XGBoost peut donc s'en servir pour reconnaître les artistes du train, ce qui ne sert à rien pour un artiste nouveau.

## 2. Et le BERT fine-tuné, aide-t-il quand la biographie est déjà là ?

**Oui.** Ajouté à la baseline et à la biographie, il fait baisser l'erreur en CV de 4,0 %, sur les 5 plis. Avec les 12 variables en plus, la baisse est de 0,7 %, sur 4 plis. Le test va dans le même sens.

Les paroles restent donc utiles à côté de la biographie, mais pas l'inverse.

## 3. Que gagne-t-on en tout, avec le meilleur modèle ?

| Ce qu'on ajoute, dans l'ordre | RMSE en CV | Effet de cet ajout | RMSE test | Effet de cet ajout | R² test |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,1326 | – | 0,1359 | – | 0,377 |
| + les 12 variables des paroles | 0,1248 | −5,9 % | 0,1274 | −6,3 % | 0,453 |
| + BERT paroles fine-tuné | **0,1232** | −1,3 % | **0,1249** | −2,0 % | **0,474** |
| **En tout** | | **−7,1 %** | | **−8,1 %** | **+0,097** |

- **Les 12 variables des paroles apportent le plus** : 0,0078 sur les 0,0094 de baisse en CV, soit plus des quatre cinquièmes.
- **L'ordre compte.** BERT vient après les 12 variables, qui contiennent déjà une partie de la même information. Ajouté directement à la baseline, il fait baisser l'erreur de 6,1 % en CV.

## 4. Quel modèle garder ?

**La baseline + les 12 variables + le BERT fine-tuné, sans la biographie.** C'est le meilleur de toutes nos expériences en validation croisée, et le test le confirme. Il n'utilise que 16 variables.

Tout ce qu'il contient vient de la chanson : ses métadonnées et ses paroles.

## 5. Limites

- **Hyperparamètres réglés pour la baseline**, qui n'a que 3 variables. Un nouveau réglage pourrait réduire la perte causée par les 150 colonnes de la biographie.
- **Les biographies sont courtes** : 109 mots en médiane. Des textes plus longs donneraient peut-être un autre résultat.
- **Une petite limite reste pour le BERT fine-tuné en validation croisée**, même avec le cross-fitting : elle est décrite dans [son interprétation](../baseline_vs_lyrics_bert_finetuned/interpretation.md). Le test n'est pas concerné.
- **5 plis seulement.** « Stable » est une règle de lecture, pas un test statistique.
- **Prédiction, pas causalité.** Ni des paroles ni une biographie ne rendent un morceau dansant.
- **Jeu commun** : les résultats valent pour des morceaux anglophones ou instrumentaux, d'artistes présents sur Wikipédia.

## 6. Conclusion pour le travail

Pour finir, nous avons réuni dans un même modèle la meilleure forme de chaque texte : la danceability devinée par BERT à partir des paroles, après fine-tuning, et la biographie Wikipédia de l'artiste, transformée en vecteur par BERT puis réduite par une analyse en composantes principales. La biographie n'améliore pas ce modèle : avec les douze variables, la RMSE passe de 0,1232 à 0,1265 en validation croisée, avec une hausse sur chacun des cinq plis, et de 0,1249 à 0,1266 sur le test. Nous retenons donc le modèle qui réunit les métadonnées, les douze variables des paroles et le score du BERT fine-tuné. Par rapport à la baseline, son erreur baisse de 7,1 % en validation croisée et de 8,1 % sur le test, où il explique 47 % de la variance de la danceability, contre 38 % au départ. L'essentiel de ce gain vient des douze variables construites à partir des paroles. Ces résultats traduisent une amélioration prédictive et non un effet causal.
