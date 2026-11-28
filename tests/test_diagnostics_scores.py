import numpy as np
import pytest
from scipy.stats import chi2
from statsmodels.stats.diagnostic import normal_ad

from hids.diagnostics import ellipse_row, normality_summary
from hids.evaluate import hoeffding_eps, rademacher_complexity, rademacher_gap


def test_anderson_darling_size_on_gaussian():
    rng = np.random.default_rng(1)
    rejected = sum(normal_ad(rng.normal(size=1000))[1] < 0.05 for _ in range(200))
    assert 0.02 <= rejected / 200 <= 0.09


def test_anderson_darling_power_on_lognormal():
    rng = np.random.default_rng(2)
    rejected = sum(normal_ad(rng.lognormal(size=1000))[1] < 0.05 for _ in range(200))
    assert rejected / 200 > 0.95


def test_hoeffding_value():
    assert round(hoeffding_eps(1000, 0.05), 5) == 0.04295


def test_ellipse_values():
    row = ellipse_row(2, 0.9)
    assert round(row["rayon_gauss"], 4) == 2.1460
    assert round(row["rayon_tchebychev"], 4) == 4.4721
    assert row["kappa_cantelli"] == pytest.approx(3.0)
    # Pour d = 2, la CDF de chi2 vaut 1 - exp(-x/2). κ = 1,2816 donne 0,5601, pas la valeur 0,5603 de la consigne
    # (écart noté dans docs/DEVIATIONS.md).
    assert round(1 - np.exp(-(1.2816**2) / 2), 4) == 0.5601
    assert round(row["couverture_ellipse_kappa"], 4) == 0.5601
    assert chi2.cdf(1.2816**2, 2) == pytest.approx(1 - np.exp(-(1.2816**2) / 2))


def test_rademacher_by_hand():
    # B = 2, R = 3, n = 10000 : complexité 6/100 = 0,06.
    assert rademacher_complexity(2, 3, 10000) == pytest.approx(0.06)
    # Écart : 0,12 + sqrt(ln(20) / 20000) = 0,12 + 0,012239...
    assert rademacher_gap(2, 3, 10000, 0.05) == pytest.approx(0.12 + np.sqrt(np.log(20) / 20000))


def test_normality_summary_shape():
    summary = normality_summary(np.random.default_rng(3).normal(size=2000))
    assert summary["n"] == 2000 and abs(summary["asymetrie"]) < 0.3 and summary["ks"] < 0.05


def test_strata_table_hand_example():
    from hids.diagnostics import strata_table

    satisfied = [True, False, True, True, False, False]
    has_rare = [True, True, True, False, False, False]
    lengths = [10, 100, 1000, 10, 100, 1000]
    rows, edges = strata_table(satisfied, has_rare, lengths, edges=[50, 500])
    by_key = {(r["appel_rare"], r["tranche_longueur"]): r for r in rows}
    assert by_key[(True, "toutes")]["S"] == pytest.approx(2 / 3) and by_key[(False, "toutes")]["S"] == pytest.approx(1 / 3)
    assert by_key[(False, 0)]["S"] == 1.0 and by_key[(False, 2)]["traces"] == 1
    assert edges.tolist() == [50, 500]


def test_strata_script_reads_no_sealed_data():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "scripts" / "17_strates_rares.py").read_text(encoding="utf-8")
    assert "load_test" not in source and "final_cache" not in source
