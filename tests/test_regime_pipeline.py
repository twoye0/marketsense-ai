"""합성 데이터로 유빈 모듈(전처리·특징·국면)을 점검한다. 네트워크 불필요."""
import numpy as np
import pandas as pd

from src.data_loader import clean_prices
from src.features import make_features
from src.regime import fit_regimes, label_regimes, select_k


def synthetic_prices(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    # 저변동(+), 중변동, 고변동(-) 구간이 번갈아 나타나는 로그수익률
    params = [(0.0004, 0.006), (0.0, 0.012), (-0.0010, 0.025)]
    rets, i = [], 0
    while len(rets) < n:
        mu, sd = params[i % 3]
        rets.extend(rng.normal(mu, sd, 250))
        i += 1
    rets = np.array(rets[:n])
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.DataFrame({"close": 1000 * np.exp(np.cumsum(rets))}, index=idx)


def test_clean_prices_columns_and_ret():
    raw = synthetic_prices(50)
    raw.iloc[10, 0] = np.nan                       # 결측 하나 주입
    out = clean_prices(raw)
    assert list(out.columns) == ["date", "close", "ret"]
    assert out["ret"].notna().all() and len(out) < 50


def test_features_no_lookahead_and_columns():
    df = clean_prices(synthetic_prices())
    f = make_features(df)
    assert list(f.columns) == ["date", "ret_20", "vol_20", "dd_60"]
    assert (f["dd_60"] <= 1e-12).all()
    # 미래 데이터를 바꿔도 과거 시점 특징은 변하지 않아야 한다
    df2 = df.copy()
    df2.loc[df2.index[-50:], "ret"] = 0.5
    df2.loc[df2.index[-50:], "close"] = df2["close"].iloc[-51] * np.exp(0.5 * np.arange(1, 51))
    f2 = make_features(df2)
    pd.testing.assert_frame_equal(f.iloc[:-50].reset_index(drop=True), f2.iloc[:-50].reset_index(drop=True))


def test_regimes_trained_on_past_only_and_ordered():
    f = make_features(clean_prices(synthetic_prices()))
    train_end = "2007-12-31"
    reg = fit_regimes(f, train_end, k=3)
    assert set(reg["regime"]) <= {0, 1, 2} and len(reg) == len(f)
    # 학습 구간 이후 데이터를 바꿔도 학습 구간 라벨은 동일해야 한다 (look-ahead 방지)
    f_mod = f.copy()
    f_mod.loc[f_mod["date"] > train_end, "vol_20"] *= 5
    reg2 = fit_regimes(f_mod, train_end, k=3)
    m = reg["date"] <= train_end
    assert (reg.loc[m, "regime"].values == reg2.loc[m, "regime"].values).all()
    # 번호 0이 가장 저변동
    vol = f.merge(reg, on="date").groupby("regime")["vol_20"].mean()
    assert vol.is_monotonic_increasing


def test_select_k_and_labels():
    f = make_features(clean_prices(synthetic_prices()))
    s = select_k(f, "2007-12-31")
    assert set(s) == {3, 4}
    reg = fit_regimes(f, "2007-12-31", 3)
    labels = label_regimes(f, reg)
    assert set(labels) == {"0", "1", "2"} and "저변동" in labels["0"] and "고변동" in labels["2"]
