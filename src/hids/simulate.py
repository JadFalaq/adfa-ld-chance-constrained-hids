"""Lois de comptes simulées et leurs moments théoriques. Aucune donnée réelle ici."""
import numpy as np

LAWS = ("gaussian", "poisson", "negbin", "dirichlet_multinomial", "zinb")
_BASE_R = 2.0
_BASE_T = 200
_BASE_CONCENTRATION = 20.0


def _unknown(law):
    return ValueError(f"Loi inconnue : {law!r} (attendues : {', '.join(LAWS)})")


def _lengths(T):
    """Valeurs de la longueur, équiprobables : un entier donne une longueur fixe."""
    return np.atleast_1d(np.asarray(T, dtype=np.int64))


def sample(law, params, n, rng):
    """Renvoie X (n × d).

    Paramètres par loi :
    - gaussian : mean, cov ;
    - poisson : lam ;
    - negbin : lam, r (NB2, variance = lam + lam²/r, coordonnées indépendantes) ;
    - dirichlet_multinomial : alpha, T (entier, ou suite de longueurs équiprobables) ;
    - zinb : lam, r, pi0 (zéro structurel tiré indépendamment par coordonnée).
    """
    if law == "gaussian":
        return rng.multivariate_normal(np.asarray(params["mean"], float), np.asarray(params["cov"], float), size=n)
    if law == "poisson":
        lam = np.asarray(params["lam"], float)
        return rng.poisson(lam, size=(n, lam.size))
    if law == "negbin":
        return _sample_negbin(params, n, rng)
    if law == "dirichlet_multinomial":
        alpha = np.asarray(params["alpha"], float)
        lengths = rng.choice(_lengths(params["T"]), size=n)
        return rng.multinomial(lengths, rng.dirichlet(alpha, size=n))
    if law == "zinb":
        counts = _sample_negbin(params, n, rng)
        return np.where(rng.random(counts.shape) < params["pi0"], 0, counts)
    raise _unknown(law)


def _sample_negbin(params, n, rng):
    lam = np.asarray(params["lam"], float)
    r = np.broadcast_to(np.asarray(params["r"], float), lam.shape)
    return rng.negative_binomial(r, r / (r + lam), size=(n, lam.size))


def true_moments(law, params):
    """Renvoie (mu, Sigma) théoriques."""
    if law == "gaussian":
        return np.asarray(params["mean"], float), np.asarray(params["cov"], float)
    if law == "poisson":
        lam = np.asarray(params["lam"], float)
        return lam, np.diag(lam)
    if law == "negbin":
        lam = np.asarray(params["lam"], float)
        return lam, np.diag(lam + lam**2 / np.asarray(params["r"], float))
    if law == "zinb":
        lam = np.asarray(params["lam"], float)
        r = np.asarray(params["r"], float)
        pi0 = np.asarray(params["pi0"], float)
        variance = (1 - pi0) * (lam + lam**2 / r) + pi0 * (1 - pi0) * lam**2
        return (1 - pi0) * lam, np.diag(variance)
    if law == "dirichlet_multinomial":
        return _dirichlet_multinomial_moments(params)
    raise _unknown(law)


def _dirichlet_multinomial_moments(params):
    """À T fixé : Var_j = T p_j(1-p_j)(T+a0)/(1+a0), Cov_ij = -T p_i p_j (T+a0)/(1+a0).

    À T variable, variance totale : E[Cov(X|T)] + Var(T) p pᵀ.
    """
    alpha = np.asarray(params["alpha"], float)
    a0 = alpha.sum()
    p = alpha / a0
    lengths = _lengths(params["T"]).astype(float)
    conditional = np.mean(lengths * (lengths + a0)) / (1 + a0) * (np.diag(p) - np.outer(p, p))
    return lengths.mean() * p, conditional + lengths.var() * np.outer(p, p)


def perturb_params(law, params, kind, size):
    """Renvoie une copie décalée : kind vaut "mean_shift" ou "overdispersion".

    mean_shift multiplie les moyennes par (1+size). Pour dirichlet_multinomial, c'est T qui est
    multiplié, à p constant : le résultat doit rester entier.
    overdispersion divise r (negbin, zinb) ou a0 (dirichlet_multinomial, à p constant) par (1+size).
    """
    if law not in LAWS:
        raise _unknown(law)
    if size <= -1:
        raise ValueError(f"size doit être strictement supérieur à -1 : {size}")
    factor = 1 + size
    new = dict(params)
    if kind == "mean_shift":
        if law == "gaussian":
            new["mean"] = np.asarray(params["mean"], float) * factor
        elif law == "dirichlet_multinomial":
            new["T"] = _scaled_lengths(params["T"], factor)
        else:
            new["lam"] = np.asarray(params["lam"], float) * factor
        return new
    if kind == "overdispersion":
        if law in ("gaussian", "poisson"):
            raise ValueError(f"overdispersion n'a pas de sens pour la loi {law!r}")
        if law == "dirichlet_multinomial":
            new["alpha"] = np.asarray(params["alpha"], float) / factor
        else:
            new["r"] = np.asarray(params["r"], float) / factor
        return new
    raise ValueError(f"Perturbation inconnue : {kind!r} (attendues : mean_shift, overdispersion)")


def _scaled_lengths(T, factor):
    scaled = np.asarray(T, dtype=float) * factor
    rounded = np.round(scaled)
    if not np.allclose(scaled, rounded):
        raise ValueError(f"mean_shift donne une longueur T non entière : {scaled}")
    return rounded.astype(np.int64) if np.ndim(T) else int(rounded)


def base_params(law, d):
    """Paramètres de référence déterministes en dimension d."""
    lam = np.linspace(1.0, 5.0, d)
    if law == "gaussian":
        return {"mean": lam, "cov": np.diag(lam)}
    if law == "poisson":
        return {"lam": lam}
    if law == "negbin":
        return {"lam": lam, "r": _BASE_R}
    if law == "zinb":
        return {"lam": lam, "r": _BASE_R, "pi0": 0.3}
    if law == "dirichlet_multinomial":
        return {"alpha": lam / lam.sum() * _BASE_CONCENTRATION, "T": _BASE_T}
    raise _unknown(law)


def two_class_params(law, negative, effect_size):
    """Renvoie les paramètres de la classe +1 à partir de ceux de la classe -1.

    Moyennes multipliées par (1+effect_size). Pour dirichlet_multinomial, T est le même : seule la
    composition change, la première moitié des alpha est multipliée.
    """
    if law == "dirichlet_multinomial":
        alpha = np.array(negative["alpha"])
        if alpha.size < 2:
            raise ValueError("dirichlet_multinomial demande d >= 2")
        alpha[: alpha.size // 2] *= 1 + effect_size
        return {**negative, "alpha": alpha}
    return perturb_params(law, negative, "mean_shift", effect_size)


def make_two_class(law, d, effect_size, rng, n=1000):
    """Renvoie (X, y, {-1: params, +1: params}) avec n traces par classe, y dans {-1, +1}."""
    negative = base_params(law, d)
    positive = two_class_params(law, negative, effect_size)
    X = np.vstack([sample(law, negative, n, rng), sample(law, positive, n, rng)])
    y = np.concatenate([-np.ones(n, dtype=int), np.ones(n, dtype=int)])
    return X, y, {-1: negative, 1: positive}
