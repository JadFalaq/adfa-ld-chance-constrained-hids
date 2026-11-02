# Décisions à valider

Décisions prises seul, selon la lecture la plus prudente (règle R6).

- Short-list : règle appliquée telle que déclarée, avec le départage complété par « sans standardisation, puis plus petit support » pour obtenir un choix unique. Alternative : garder le meilleur score brut (log1p, standardisé, support 5). Impact : abstention de 20 % des plis pour le choix retenu, 0 % pour l'alternative.
- Porte du test pour l'unigramme (partie F). Le modèle gelé est l'unigramme, mais les matrices de test n'existent que pour n = 3, 5, 7. Décision : `seal.load_test(1, ...)` lit lui-même les seuls fichiers autorisés par le purpose et écrit une ligne au journal. Aucune matrice de test n'est écrite pour l'unigramme ; les 1000 traces d'exploration sont sauvegardées dans `outputs/exploration/` pour éviter un second accès. Alternative : exiger une matrice préconstruite, ce qui lirait aussi les traces scellées. Impact : un seul accès réel, restreint à l'exploration.
- Calibration de la référence F2 : le modèle de référence out-of-fold utilise la configuration gelée (C = 1, ridge_c = 0,1). Alternative : les scores de la CV imbriquée, dont la configuration change selon le pli. Impact : le décalage de +0,861 sigma dépend de cette référence.
