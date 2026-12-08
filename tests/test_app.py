"""앱 통합 테스트 (연우). 실행: pytest -q

더미 데이터와 app/fallbacks.py 로 돌아가므로 data/processed/ 가 없어도 된다.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from app import fallbacks, services  # noqa: E402

APP = os.path.join(ROOT, "app", "streamlit_app.py")


@pytest.fixture(scope="module")
def m() -> services.MarketData:
    return services.load_market()


@pytest.fixture(scope="module")
def ep(m):
    return next(s for s in services.scenarios(m) if s.kind == "episode")


# ---------------------------------------------------------------------------
# 데이터 규약
# ---------------------------------------------------------------------------
def test_dummy_matches_interface(m):
    assert list(m.kospi.columns[:3]) == ["date", "close", "ret"]
    assert pd.to_datetime(m.kospi["date"], format="%Y-%m-%d").is_monotonic_increasing
    r = np.log(m.kospi["close"]).diff()
    assert np.allclose(r.iloc[1:], m.kospi["ret"].iloc[1:])  # ret 은 로그수익률
    assert {"date", "ret_20", "vol_20", "dd_60"} <= set(m.features.columns)


def test_scenarios_have_enough_training_data(m):
    for sc in services.scenarios(m):
        cut = services.train_cutoff(m, sc)
        assert (m.features.dropna()["date"] <= cut).sum() >= services.MIN_TRAIN_ROWS


def test_scenarios_have_episodes_and_rolling(m):
    scs = services.scenarios(m)
    kinds = {s.kind for s in scs}
    assert kinds == {"episode", "rolling"}
    roll = [s for s in scs if s.kind == "rolling"]
    d = m.kospi["date"].tolist()
    assert all(d.index(s.end) - d.index(s.start) + 1 == config.ROLLING_WINDOW_DAYS for s in roll)


# ---------------------------------------------------------------------------
# 주별 비중 → 일별 비중 → 시뮬레이션 규칙
# ---------------------------------------------------------------------------
def test_weekly_to_daily_alignment(m, ep):
    ws = services.weeks(m, ep)
    frame = services.scenario_frame(m, ep)
    assert frame["date"].iloc[0] == ws[0].decision_day          # 첫 행 = 첫 주 결정일
    w = services.daily_weights(frame, ws, [i / 100 for i in range(len(ws))])
    dates = frame["date"].tolist()
    assert w.index.tolist() == dates                            # 날짜로 맞추는 run_simulation 도 쓸 수 있게
    # 결정일과 1주차 마지막 전날까지는 1주차 비중, 1주차 마지막 날은 2주차 비중 (다음 날 수익에 적용)
    i_last1 = dates.index(ws[0].last_day)
    assert w.iloc[0] == 0.0 and w.iloc[i_last1 - 1] == 0.0
    assert w.iloc[i_last1] == 0.01


def test_run_simulation_formula(m, ep):
    frame = services.scenario_frame(m, ep)
    w = pd.Series(np.linspace(0, 1, len(frame)), index=frame["date"].to_numpy())
    sim = services.call("simulation", "run_simulation", frame, w)
    assert {"date", "port_ret", "port_value", "stock_value", "mdd_running"} <= set(sim.columns)  # 규약 컬럼 (추가 컬럼 허용)
    r = np.expm1(frame["ret"].to_numpy())
    expect = w.shift(1).to_numpy()[1:] * r[1:] + (1 - w.shift(1).to_numpy()[1:]) * config.RF_DAILY
    assert np.allclose(sim["port_ret"].to_numpy()[1:], expect)
    assert sim["port_value"].iloc[0] == pytest.approx(1.0)


def test_stock100_equals_stock_value(m, ep):
    res = services.simulate(m, ep, [1.0] * len(services.weeks(m, ep)))
    assert np.allclose(res["sim"]["port_value"], res["sim"]["stock_value"])
    assert res["feedback"]["vs_stock100"]["return_diff"] == pytest.approx(0.0, abs=1e-12)
    assert res["feedback"]["vs_stock100"]["mdd_diff"] == pytest.approx(0.0, abs=1e-12)


def test_consistency_score_definition(m, ep):
    res = services.simulate(m, ep, [0.3] * len(services.weeks(m, ep)))
    sig = res["sim"]["port_ret"].iloc[1:].std(ddof=1) * np.sqrt(config.TRADING_DAYS)
    expect = np.clip(1 - abs(sig - config.TARGET_VOL) / config.TARGET_VOL, 0, 1)
    assert res["feedback"]["consistency"] == pytest.approx(expect)
    assert {"total_return", "mdd", "vs_stock100", "vs_baseline", "consistency"} <= set(res["feedback"])
    for key in ("vs_stock100", "vs_baseline"):
        assert set(res["feedback"][key]) == {"return_diff", "mdd_diff"}


def test_consistency_uses_trading_days_only(m, ep):
    """기준점(결정일) 행을 넣어 계산한 값과 달라야 하고, 거래일만으로 계산한 값과 같아야 한다."""
    res = services.simulate(m, ep, [0.3] * len(services.weeks(m, ep)))
    pr = res["sim"]["port_ret"]
    only_days = np.clip(1 - abs(pr.iloc[1:].std(ddof=1) * np.sqrt(config.TRADING_DAYS) - config.TARGET_VOL)
                        / config.TARGET_VOL, 0, 1)
    with_base = np.clip(1 - abs(pr.std(ddof=1) * np.sqrt(config.TRADING_DAYS) - config.TARGET_VOL)
                        / config.TARGET_VOL, 0, 1)
    assert res["feedback"]["consistency"] == pytest.approx(only_days)
    assert only_days != pytest.approx(with_base)


def test_baseline_is_weekly(m, ep):
    """기준 비중은 각 주 결정일 EWMA 비중을 그 주 첫 거래일부터 마지막 거래일까지 유지한다."""
    ws = services.weeks(m, ep)
    res = services.simulate(m, ep, [1.0] * len(ws))
    allw = services.baseline_all(m)
    applied = res["baseline_w"].shift(1)                      # t일 수익에 쓰인 비중
    for x, bw in zip(ws, res["baseline_week"]):
        assert bw == pytest.approx(allw[x.decision_day])
        days = [d for d in applied.index if x.first_day <= d <= x.last_day]
        assert np.allclose(applied[days].to_numpy(), bw)
    wk = ws[3]
    assert services.week_info(m, *services.regimes_for(m, services.train_cutoff(m, ep), 3), wk).baseline_w \
        == pytest.approx(res["baseline_week"][3])
    # 기준선 성과 = 주별 비중 × 그 주 코스피 수익률의 곱
    r = np.expm1(m.kospi.set_index("date")["ret"])
    expect = np.prod([np.prod(1 + bw * r[[d for d in applied.index if x.first_day <= d <= x.last_day]].to_numpy())
                      for x, bw in zip(ws, res["baseline_week"])]) - 1
    assert res["baseline_sim"]["port_value"].iloc[-1] - 1 == pytest.approx(expect)


def test_decision_day_return_not_counted(m, ep):
    """결정일(기준점) 수익률은 성과에 들어가지 않는다: 주식 100% = 결정일 종가 → 마지막 날 종가."""
    ws = services.weeks(m, ep)
    res = services.simulate(m, ep, [1.0] * len(ws))
    c = m.kospi.set_index("date")["close"]
    assert res["feedback"]["total_return"] == pytest.approx(c[ep.end] / c[ws[0].decision_day] - 1)
    assert res["sim"]["date"].iloc[0] == ws[0].decision_day and isinstance(res["sim"]["date"].iloc[0], str)


# ---------------------------------------------------------------------------
# look-ahead 방지: 결정일 이후 데이터를 바꿔도 국면·라벨·입력 화면 정보가 그대로여야 한다
# ---------------------------------------------------------------------------
def test_train_cutoff_is_decision_day(m, ep):
    ws = services.weeks(m, ep)
    cut = services.train_cutoff(m, ep)
    d = m.kospi["date"].tolist()
    assert cut == ws[0].decision_day == d[d.index(ws[0].first_day) - 1]


def _distort(m, sel):
    f2 = m.features.copy()
    f2.loc[sel(f2["date"]), ["ret_20", "vol_20", "dd_60"]] *= 5.0
    return services.MarketData(m.kospi, f2, m.source)


def test_regimes_use_only_data_through_cutoff(m, ep):
    cut = services.train_cutoff(m, ep)
    reg1, lab1 = services.regimes_for(m, cut, 3)
    m2 = _distort(m, lambda d: d > cut)                  # 첫 거래일부터 미래를 크게 왜곡
    reg2, lab2 = services.regimes_for(m2, cut, 3)
    upto = reg1["date"] <= cut
    assert (reg1.loc[upto, "regime"].to_numpy() == reg2.loc[reg2["date"] <= cut, "regime"].to_numpy()).all()
    assert lab1 == lab2
    wk = services.weeks(m, ep)[0]
    assert services.week_info(m, reg1, lab1, wk) == services.week_info(m2, reg2, lab2, wk)


def test_cutoff_day_itself_is_in_training(m, ep):
    """결정일 종가는 아는 정보이므로 학습에 들어가야 한다 (포함 규약)."""
    cut = services.train_cutoff(m, ep)
    f = fallbacks.fit_regimes(m.features, train_end=cut, k=3)
    f2 = fallbacks.fit_regimes(_distort(m, lambda d: d == cut).features, train_end=cut, k=3)
    assert not (f["regime"].to_numpy() == f2["regime"].to_numpy()).all()


def test_fit_regimes_rejects_short_history(m):
    with pytest.raises(ValueError):
        fallbacks.fit_regimes(m.features, train_end=m.features["date"].iloc[30], k=3)


# ---------------------------------------------------------------------------
# 화면 흐름 (Streamlit AppTest)
# ---------------------------------------------------------------------------
def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


def test_app_flow_episode():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    _ok(at)
    at.button(key="start").click().run()
    _ok(at)
    assert at.session_state.stage == "input"
    labels = [x.label for x in at.metric]
    assert {"변동성 (20일, 연율)", "낙폭 (60일 고점 대비)"} <= set(labels)
    at.slider(key="w_1").set_value(40).run()
    at.button(key="next_1").click().run()
    _ok(at)
    assert at.session_state.week_w == [0.4]
    at.button(key="back_2").click().run()
    assert at.session_state.week_w == []
    at.button(key="fill_1").click().run()
    _ok(at)
    assert at.session_state.stage == "result"
    assert {"누적수익률", "MDD", "일관성 점수"} <= {x.label for x in at.metric}


def test_app_flow_rolling():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    at.segmented_control(key="kind").set_value("롤링 구간").run()
    _ok(at)
    at.button(key="start").click().run()
    assert at.session_state.sc.kind == "rolling"
    at.button(key="fill_1").click().run()
    _ok(at)
    assert at.session_state.stage == "result"
