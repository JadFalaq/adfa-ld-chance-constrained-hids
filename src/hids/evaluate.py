"""Métriques de classification et intervalles exacts."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_curve

from hids.data import NORMAL_CLASS


def clopper_pearson(successes, trials, alpha=0.05):
    """Intervalle exact d'une proportion binomiale. Unité : la trace, sans correction de grappe."""
    if trials == 0:
        return (float("nan"), float("nan"))
    low = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, trials - successes + 1)
    high = 1.0 if successes == trials else beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    return (float(low), float(high))


def binary_rates(y_true, y_pred, normal=NORMAL_CLASS):
    """Attaque = positif, quelle que soit la famille prédite. DR et FPR avec IC exacts."""
    attack_true = np.asarray(y_true) != normal
    attack_pred = np.asarray(y_pred) != normal
    tp = int(np.sum(attack_true & attack_pred))
    fn = int(np.sum(attack_true & ~attack_pred))
    fp = int(np.sum(~attack_true & attack_pred))
    tn = int(np.sum(~attack_true & ~attack_pred))
    dr_low, dr_high = clopper_pearson(tp, tp + fn)
    fpr_low, fpr_high = clopper_pearson(fp, fp + tn)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "dr": tp / (tp + fn) if tp + fn else float("nan"), "dr_low": dr_low, "dr_high": dr_high,
        "fpr": fp / (fp + tn) if fp + tn else float("nan"), "fpr_low": fpr_low, "fpr_high": fpr_high,
    }


def classification_summary(y_true, y_pred, labels, normal=NORMAL_CLASS):
    """Accuracy, macro-rappel, baseline « toujours Normal », taux binaires, rappel par classe."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    summary = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "baseline_always_normal": float(np.mean(y_true == normal)),
        **binary_rates(y_true, y_pred, normal),
    }
    for label in labels:
        mask = y_true == label
        summary[f"n_{label}"] = int(mask.sum())
        summary[f"recall_{label}"] = float(np.mean(y_pred[mask] == label)) if mask.any() else float("nan")
    return summary


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=list(labels))


def dr_at_fpr(is_attack, score, target_fpr):
    """Meilleur DR dont le FPR ne dépasse pas la cible, seuil lu sur ces mêmes données."""
    fpr, tpr, _ = roc_curve(is_attack, score)
    return float(tpr[fpr <= target_fpr].max())


def cluster_bootstrap_rate(detected, clusters, strata, n_boot, seed, level=0.95):
    """IC percentile d'un taux : grappes rééchantillonnées avec remise dans chaque strate.

    Trois tableaux alignés par trace ; le taux tiré est (détections) / (traces tirées).
    """
    table = pd.DataFrame({"detected": np.asarray(detected, dtype=int), "cluster": clusters, "stratum": strata})
    rng = np.random.default_rng(seed)
    hits, sizes = np.zeros(n_boot), np.zeros(n_boot)
    grouped = table.groupby(["stratum", "cluster"], sort=True)["detected"].agg(["sum", "size"]).reset_index()
    for _, group in grouped.groupby("stratum", sort=True):
        draws = rng.integers(len(group), size=(n_boot, len(group)))
        hits += group["sum"].to_numpy()[draws].sum(axis=1)
        sizes += group["size"].to_numpy()[draws].sum(axis=1)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(hits / sizes, [tail, 100 - tail])
    return (float(low), float(high))


def hoeffding_eps(n, delta):
    """Demi-largeur de Hoeffding bilatérale : sqrt(ln(2/delta) / (2n))."""
    return float(np.sqrt(np.log(2 / delta) / (2 * n)))


def rademacher_complexity(B, R, n):
    """Borne pour la classe linéaire ||w|| <= B, ||x|| <= R : B R / sqrt(n)."""
    return float(B * R / np.sqrt(n))


def rademacher_gap(B, R, n, delta):
    """Écart de généralisation pour la perte rampe de marge 1 (Lipschitz 1) : 2 B R / sqrt(n) + sqrt(ln(1/delta) / (2n))."""
    return float(2 * rademacher_complexity(B, R, n) + np.sqrt(np.log(1 / delta) / (2 * n)))


def measure_shift(reference, shifted):
    """Décalage d'une projection : (moyenne décalée - référence) / écart-type de référence, et rapport des écarts-types."""
    reference, shifted = np.asarray(reference, dtype=float), np.asarray(shifted, dtype=float)
    spread = reference.std(ddof=1)
    return {"decalage_sigma": float((shifted.mean() - reference.mean()) / spread),
            "rapport_ecarts_types": float(shifted.std(ddof=1) / spread)}


def average_precision(positive, scores):
    """Average precision (PR-AUC), même définition que sklearn.metrics.average_precision_score, vectorisée.

    Somme des (R_k - R_{k-1}) P_k sur les seuils distincts, par ordre de score décroissant.
    """
    positive = np.asarray(positive, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    scores, positive = scores[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    true_pos = np.cumsum(positive)[last]
    false_pos = (last + 1) - true_pos
    precision = true_pos / (true_pos + false_pos)
    recall = true_pos / positive.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def fold_average_precision(folds, rng, n_boot=0):
    """PR-AUC (average precision) moyenne sur les plis, et IC bootstrap percentile à 95 %.

    `folds` : liste de (scores, est_attaque, groupes) par pli. L'AP est calculée DANS chaque pli, car l'échelle des
    scores change d'un pli à l'autre ; le bootstrap rééchantillonne les groupes avec remise, séparément par pli et par
    classe, puis moyenne les AP des plis.
    """
    point = float(np.mean([average_precision(positive, scores) for scores, positive, _ in folds]))
    if n_boot == 0:
        return point, (float("nan"), float("nan"))
    # Index des traces de chaque groupe, calculé une fois par pli et par classe.
    prepared = []
    for scores, positive, groups in folds:
        strata = []
        for label in (True, False):
            members = np.flatnonzero(positive == label)
            unique, inverse = np.unique(groups[members], return_inverse=True)
            strata.append([members[inverse == k] for k in range(len(unique))])
        prepared.append((scores, positive, strata))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        values = []
        for scores, positive, strata in prepared:
            index = np.concatenate([np.concatenate([lists[k] for k in rng.integers(len(lists), size=len(lists))]) for lists in strata])
            values.append(average_precision(positive[index], scores[index]))
        draws[b] = np.mean(values)
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, (float(low), float(high))


def clopper_pearson_upper(failures, trials, delta=0.05):
    """Borne supérieure de Clopper-Pearson unilatérale de niveau 1 - delta. Pour 0 échec : 1 - delta^(1/n).

    Hypothèse : essais binomiaux indépendants. Des traces dépendantes (même session, quasi-doublons) réduisent la
    taille effective, et la borne est alors trop optimiste.
    """
    if trials == 0:
        return float("nan")
    if failures >= trials:
        return 1.0
    return float(beta.ppf(1 - delta, failures + 1, trials - failures))
