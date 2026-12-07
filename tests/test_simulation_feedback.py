"""이지 모듈(변동성·시나리오·시뮬레이션·피드백) 점검. 네트워크 불필요."""
import numpy as np
import pandas as pd
import pytest

from config import TARGET_VOL, TRADING_DAYS
from src.feedback import compute_feedback, consistency_score
from src.simulation import detect_episodes, make_scenarios, run_simulation
from src.volatility import baseline_weight, ewma_vol, garch_vol


def make_df(n=1500, seed=1, crash_at=None):
    crash_at = crash_at if crash_at is not None else min(800, n // 2)
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0003, 0.01, n)
    ret[crash_at:crash_at + 40] = rng.normal(-0.02, 0.03, 40)      # 급락 구간
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.DataFrame({"date": idx.strftime("%Y-%m-%d"),
                         "close": 1000 * np.exp(np.cumsum(ret)), "ret": ret})


def test_ewma_vol_basic_and_no_lookahead():
    df = make_df()
    v = ewma_vol(df["ret"])
    assert v.iloc[:19].isna().all() and v.iloc[19:].notna().all()
    assert abs(v.iloc[100:].mean() - 0.01) < 0.004
    r2 = df["ret"].copy(); r2.iloc[-30:] = 0.2                      # 미래 변경
    v2 = ewma_vol(r2)
    assert np.allclose(v.iloc[:-30].dropna(), v2.iloc[:-30].dropna())


def test_baseline_weight_range_and_monotone():
    v = pd.Series([0.005, 0.01, 0.02, 0.05])
    w = baseline_weight(v)
    assert ((w >= 0) & (w <= 1)).all()
    assert w.is_monotonic_decreasing
    assert w.iloc[0] == 1.0                                          # 저변동 -> 100%
    exp = TARGET_VOL / (0.02 * np.sqrt(TRADING_DAYS))
    assert w.iloc[2] == pytest.approx(exp)


def test_garch_runs_and_train_end():
    df = make_df()
    r = pd.Series(df["ret"].values, index=pd.to_datetime(df["date"]))
    g = garch_vol(r, train_end="2013-12-31")
    assert len(g) == len(r) and (g > 0).all()


def test_run_simulation_extremes_and_shift():
    df = make_df(300)
    idx = pd.to_datetime(df["date"])
    full = run_simulation(df, pd.Series(1.0, index=idx))
    assert np.allclose(full["port_value"], full["stock_value"])
    cash = run_simulation(df, pd.Series(0.0, index=idx))
    assert np.allclose(cash["port_value"], 1.0) and (cash["mdd_running"] == 0).all()
    # 전일 비중을 당일 수익률에 적용: w가 두번째 날부터 0이면 첫날만 주식 수익
    w = pd.Series(0.0, index=idx); w.iloc[0] = 1.0
    sim = run_simulation(df, w)
    assert sim["weight"].iloc[0] == 1.0 and sim["weight"].iloc[1] == 1.0 and sim["weight"].iloc[2] == 0.0
    # 비중 범위 검증
    with pytest.raises(ValueError):
        run_simulation(df, pd.Series(1.5, index=idx))


def test_mdd_matches_manual():
    idx = pd.bdate_range("2020-01-01", periods=4)
    simple = np.array([0.10, -0.10, 0.06, 0.0])
    df = pd.DataFrame({"date": idx, "ret": np.log1p(simple)})
    sim = run_simulation(df, pd.Series(1.0, index=idx))
    assert sim["mdd_running"].min() == pytest.approx(-0.10)


def test_scenarios_find_crash_and_rolling():
    df = make_df()
    eps = detect_episodes(df, threshold=-0.20)
    assert len(eps) >= 1
    sc = make_scenarios(df, threshold=-0.20, window=120)
    assert any(k.startswith("하락장") or "금융위기" in k for k in sc)
    assert "rolling_0" in sc
    for a, b in sc.values():
        assert a < b and len(a) == 10


def test_feedback_values_and_ranges():
    df = make_df(400)
    idx = pd.to_datetime(df["date"])
    w_user = pd.Series(0.5, index=idx)
    sim = run_simulation(df, w_user)
    bw = baseline_weight(ewma_vol(df["ret"])).fillna(1.0)
    bw.index = idx
    fb = compute_feedback(sim, w_user, bw)
    assert set(fb) >= {"total_return", "mdd", "vs_stock100", "vs_baseline", "consistency"}
    assert -1 < fb["mdd"] <= 0 and 0 <= fb["consistency"] <= 1
    assert fb["total_return"] == pytest.approx(sim["port_value"].iloc[-1] - 1)
    # 주식 100%면 stock 대비 차이 0
    sim1 = run_simulation(df, pd.Series(1.0, index=idx))
    fb1 = compute_feedback(sim1, pd.Series(1.0, index=idx), bw)
    assert fb1["vs_stock100"]["return_diff"] == pytest.approx(0, abs=1e-12)


def test_consistency_clipped():
    assert consistency_score(pd.Series(np.random.default_rng(0).normal(0, 0.2, 500))) == 0.0
    r = pd.Series(np.random.default_rng(0).normal(0, TARGET_VOL / np.sqrt(TRADING_DAYS), 5000))
    assert consistency_score(r) > 0.95
