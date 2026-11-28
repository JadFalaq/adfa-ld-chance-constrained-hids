"""Diagnostics sur les traces : similarité de Jaccard, composantes, sous-échantillonnage."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2, kstest, kurtosis, norm, skew
from statsmodels.stats.diagnostic import normal_ad

from hids.data import NORMAL_CLASS


def jaccard_matrix(X):
    """Jaccard entre toutes les lignes de X binarisée. Deux lignes vides valent 0 par convention."""
    binary = csr_matrix(X, dtype=bool).astype(np.int32)
    intersection = (binary @ binary.T).toarray().astype(np.float64)
    sizes = np.diag(intersection)
    union = sizes[:, None] + sizes[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def nearest_neighbour_similarity(similarity, mask):
    """Similarité maximale de chaque ligne parmi les colonnes où `mask` (lignes × colonnes) est vrai."""
    return np.where(mask, similarity, -np.inf).max(axis=1)


def similarity_components(similarity, tau):
    """Étiquettes des composantes du graphe reliant les paires de similarité >= tau."""
    return connected_components(csr_matrix(similarity >= tau), directed=False)[1]


def subsample_normals(train_index, is_normal, frac, rng):
    """Garde toutes les attaques et la fraction `frac` des normales, en tirage sans remise emboîté.

    Avec un même état de `rng`, une fraction plus petite est incluse dans une plus grande.
    """
    train_index = np.asarray(train_index)
    normals = train_index[is_normal[train_index]]
    attacks = train_index[~is_normal[train_index]]
    shuffled = rng.permutation(normals)
    kept = shuffled[: int(np.floor(frac * len(normals)))]
    return np.sort(np.concatenate([attacks, kept]))


def canonical_groups(meta, X, tau=0.9):
    """Groupe de chaque trace : dossier pour une attaque, composante de Jaccard >= tau pour une normale."""
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    groups = meta["dossier"].to_numpy(dtype=object).copy()
    labels = similarity_components(jaccard_matrix(X[is_normal]), tau)
    groups[is_normal] = [f"normal_{label}" for label in labels]
    return groups


def normality_summary(z):
    """Anderson-Darling, distance KS au gaussien ajusté, asymétrie, kurtosis, quantiles 1 % et 5 % contre gaussiens."""
    z = np.asarray(z, dtype=float)
    statistic, p_value = normal_ad(z)
    mean, std = z.mean(), z.std(ddof=1)
    distance = kstest(z, norm(mean, std).cdf).statistic
    return {
        "n": len(z),
        "ad": float(statistic),
        "p_ad": float(p_value),
        "ks": float(distance),
        "asymetrie": float(skew(z)),
        "kurtosis": float(kurtosis(z)),
        "q01": float(np.quantile(z, 0.01)),
        "q01_gauss": float(mean + norm.ppf(0.01) * std),
        "q05": float(np.quantile(z, 0.05)),
        "q05_gauss": float(mean + norm.ppf(0.05) * std),
    }


def ellipse_row(d, p):
    """Marges de chance et rayons pour (d, p). Couverture de l'ellipse de rayon κ : CDF de chi2_d en κ²."""
    kappa = float(norm.ppf(p))
    return {
        "d": d,
        "p": p,
        "kappa_gauss": kappa,
        "kappa_cantelli": float(np.sqrt(p / (1 - p))),
        "rayon_gauss": float(np.sqrt(chi2.ppf(p, d))),
        "rayon_tchebychev": float(np.sqrt(d / (1 - p))),
        "couverture_ellipse_kappa": float(chi2.cdf(kappa**2, d)),
    }


def strata_table(satisfied, has_rare, lengths, n_length_bins=3, edges=None):
    """S par strate (appel rare présent ou non) et par tranche de longueur. `edges` fixe les bornes de longueur.

    Renvoie (lignes, bornes) ; les bornes par défaut sont les quantiles de `lengths`.
    """
    satisfied, has_rare, lengths = np.asarray(satisfied, bool), np.asarray(has_rare, bool), np.asarray(lengths, float)
    if edges is None:
        edges = np.quantile(lengths, np.linspace(0, 1, n_length_bins + 1)[1:-1])
    bins = np.digitize(lengths, edges)
    rows = []
    for rare in (True, False):
        for level in range(len(edges) + 1):
            mask = (has_rare == rare) & (bins == level)
            rows.append({"appel_rare": rare, "tranche_longueur": level, "traces": int(mask.sum()),
                         "S": float(satisfied[mask].mean()) if mask.any() else float("nan")})
        mask = has_rare == rare
        rows.append({"appel_rare": rare, "tranche_longueur": "toutes", "traces": int(mask.sum()),
                     "S": float(satisfied[mask].mean()) if mask.any() else float("nan")})
    return rows, np.asarray(edges)
