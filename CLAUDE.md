## 4. Règles permanentes (copiées dans `CLAUDE.md` à l'étape 0)

1. `ADFA-LD/`, `run.py`, `TRAINING/`, `VALIDATE/` et `PLAN_CODE.md` sont en **lecture seule**. Tout ce qui est généré va dans `outputs/` (ignoré par git), reproductible par script.
2. **Fit sur le train uniquement** : n-grammes retenus, features, information mutuelle, VDM, μ, Σ, hyperparamètres, seuils.
3. Tout accès aux jeux de test passe par `hids.seal.load_test(purpose)`. Il consigne l'accès dans `outputs/seal_log.jsonl`. Les purposes sont `assignment` (volet A, déjà fait), `final` (étape 13, après verrouillage de l'étape 11) et `exploration` (les normales de la moitié d'exploration de D11 seulement, jamais d'attaque ni de trace scellée).
4. L'**unité indépendante est la trace** (`trace_id` stable). Les découpages se font par trace, jamais par fenêtre. Les validations croisées sont groupées : groupe = dossier d'attaque, ou trace pour le Normal. Les incertitudes utilisent un bootstrap par grappes.
5. Reproductibilité : seed unique dans `config.yaml`, `numpy.random.default_rng` uniquement, tri explicite partout (aucune dépendance à `PYTHONHASHSEED` ni à l'ordre de `glob`), dépendances figées dans `requirements.txt`.
6. `pathlib` partout, aucun chemin absolu, compatible Windows et Linux.
7. Les formules se testent d'abord : exemples de l'énoncé, comptage brut de référence, Monte Carlo. On n'assouplit jamais un test sans le dire.
8. Les résultats défavorables ou nuls sont écrits dans `docs/LOG.md` à égalité avec les favorables.
9. Chaque script CLI accepte `--config`, écrit dans `outputs/<étape>/`, imprime un résumé court (pas de dump de matrices) et écrit `run_info.json` (hash git, versions, seed, durée).
10. Matrices creuses pour les n-grammes. Pas de CSV dense au-delà de 2 000 colonnes.
11. Pas de nouvelle dépendance sans l'annoncer.
12. Python : toujours utiliser le `.venv` du projet (`source .venv/bin/activate`). `.venv/`, `/ADFA-LD/`, `TRAINING/`, `VALIDATE/` et `outputs/` sont ignorés par git.
