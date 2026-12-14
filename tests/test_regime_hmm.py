"""HMM 국면 분류 테스트 (합성 데이터, 실데이터 불필요)."""
import numpy as np
import pandas as pd
import pytest

from src.regime_hmm import classify, filtered_proba, fit_hmm


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    means = np.array([[0.03, 0.12, -0.01], [-0.02, 0.22, -0.06], [0.06, 0.35, -0.05], [-0.10, 0.55, -0.25]])
    states, s = [], 0
    for _ in range(900):
        if rng.random() < 0.03:
            s = int(rng.integers(4))
        states.append(s)
    x = means[states] + rng.normal(0, [0.01, 0.02, 0.01], size=(900, 3))
    dates = pd.bdate_range("2000-01-03", periods=900)
    feats = pd.DataFrame({"date": dates, "ret_20": x[:, 0], "vol_20": x[:, 1], "dd_60": x[:, 2]})
    fit = fit_hmm(feats, str(dates[499].date()), k=4, n_init=5)
    return feats, fit


def test_filtered_probabilities_sum_to_one(synthetic):
    feats, fit = synthetic
    p = filtered_proba(fit["model"], fit["scaler"].transform(feats[["ret_20", "vol_20", "dd_60"]]))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)


def test_no_look_ahead(synthetic):
    """뒤쪽 데이터를 잘라내도 앞쪽 날짜의 국면과 확률이 그대로여야 한다."""
    feats, fit = synthetic
    full = classify(fit, feats)
    cut = classify(fit, feats.iloc[:650])
    np.testing.assert_allclose(cut.filter(like="p").values, full.filter(like="p").values[:650], atol=1e-12)
    assert (cut.regime.values == full.regime.values[:650]).all()


def test_states_ordered_by_volatility(synthetic):
    _, fit = synthetic
    vol = fit["state_means"]["vol_20"].values
    assert (np.diff(vol) > 0).all()
