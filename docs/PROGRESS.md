# Avancement du mode autonome

| Partie | Statut | Tests | Chiffres clés | Date | Prochaine action |
| --- | --- | --- | --- | --- | --- |
| A | OK | 244 passed in 96.49s (0:01:36) | Short-list unigramme log1p, score 1,095 ; E9 non confirmé (73 %) ; E10 non confirmé (1,23) | 2026-11-02 | Partie B |
| B | OK | 244 passed in 79.92s (0:01:19) | NB préférée 98,3 % (Normal, trace) ; ZINB améliore l'AIC 30,5 % ; chi2 rejette NB 64,4 % | 2026-11-02 | Partie C |
| C | OK | 250 passed in 113.15s (0:01:53) | Normalité rejetée partout ; queue basse plus lourde ; class+cantelli dégénéré 5/5 | 2026-11-02 | Partie D |
| D | OK | 259 passed in 104.69s (0:01:44) | Seuil JS paires 0,523 : 2,8 % des attaques au-dessus ; noyaux JS et Hellinger positifs ; KL non positive | 2026-11-02 | Partie E |
| E | OK | 266 passed in 117.64s (0:01:57) | Rappel FPR 1 % : rf 0,828, svc 0,701, class_cal p=0,90 0,490 ; 6 modèles sur 17 en ABSTENTION | 2026-11-02 | Partie F |
| F | OK | 271 passed in 116.74s (0:01:56) | Décalage +0,861 sigma ; S_Normal 0,908 vers 0,826 ; tampon en ABSTENTION ; journal 7 lignes | 2026-11-02 | Partie G |
| G | OK | 278 passed in 124.97s (0:02:04) | Brouillon prereg, freeze et 13_final_eval testés, non exécutés ; pas de verrou ; journal 7 lignes | 2026-11-02 | Partie H |
| H | OK | 285 passed in 122.12s (0:02:02) | Exploratoire : insertion 10 % fait chuter le rappel de class de 0,526 à 0,159 ; robuste dégénéré sur comptes bruts | 2026-11-02 | Partie I |
| I | SKIPPED | sans objet | LID-DS absent de lid_ds_path, ~/Jad-projects et ~/Downloads ; rien téléchargé | 2026-11-02 | Partie J |
| J | OK | 289 passed in 150.93s (0:02:30) | Rapport, traçabilité, reproduction ; venv vierge vérifié | 2026-11-02 | Partie K |
| K | OK | 289 passed in 151.12s (0:02:31) | Bilan écrit ; journal 7 lignes, 1 exploration, 0 final ; pas de verrou | 2026-11-02 | Actions de l'utilisateur, voir le bilan |
