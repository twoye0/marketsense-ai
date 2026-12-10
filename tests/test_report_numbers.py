"""보고서에 사용한 실데이터가 별도로 준비된 경우에만 수치를 검증한다."""
import os
from pathlib import Path

import pandas as pd
import pytest

from src.regime import fit_regimes, select_k
from src.report_backtest import TRAIN_END, evaluate, summarize_rolling

@pytest.fixture(scope="module")
def data_dir():
    directory = os.environ.get("MARKETSENSE_REPORT_DATA_DIR")
    if directory is None:
        pytest.skip("보고서 데이터는 로컬에서 MARKETSENSE_REPORT_DATA_DIR로 지정합니다.")
    return Path(directory)

def test_report_regimes(data_dir):
    daily = pd.read_csv(data_dir / "kospi_daily.csv")
    feats = pd.read_csv(data_dir / "features.csv", parse_dates=["date"])
    assert len(daily) == 7379
    assert len(feats) == 7320
    scores = select_k(feats, str(TRAIN_END.date()))
    assert scores[3]["silhouette"] == pytest.approx(0.424849, abs=0.00005)
    assert scores[4]["silhouette"] == pytest.approx(0.433771, abs=0.00005)
    reg = fit_regimes(feats, str(TRAIN_END.date()), 4)
    assert reg["regime"].value_counts().sort_index().tolist() == [5184, 1264, 552, 320]

@pytest.fixture(scope="module")
def backtest(data_dir):
    return evaluate(data_dir)[0]

def test_report_rolling(backtest):
    summary = summarize_rolling(backtest)
    assert (summary["windows"] == 38).all()
    assert summary.loc["Regime", "mean_return_pct"] == pytest.approx(4.02835, abs=0.005)
    assert summary.loc["Regime", "mean_mdd_pct"] == pytest.approx(-11.23525, abs=0.005)
    assert summary.loc["EWMA", "mean_score"] == pytest.approx(0.853904, abs=0.0005)

def test_report_2020(backtest):
    crisis = backtest.query("kind == 'episode' and scenario == '2020'").set_index("strategy")
    assert crisis.loc["KOSPI 100%", "return_pct"] == pytest.approx(-4.40418, abs=0.005)
    assert crisis.loc["KOSPI 100%", "mdd_pct"] == pytest.approx(-35.70890, abs=0.005)
    assert crisis.loc["EWMA", "return_pct"] == pytest.approx(-10.95639, abs=0.005)


def test_app_matches_report_2020(data_dir, monkeypatch):
    from app import services

    monkeypatch.setattr(services.config, "KOSPI_CSV", str(data_dir / "kospi_daily.csv"))
    monkeypatch.setattr(services.config, "FEATURES_CSV", str(data_dir / "features.csv"))
    market = services.load_market()
    scenario = next(s for s in services.scenarios(market) if (s.start, s.end) == ("2020-01-22", "2020-06-17"))
    result = services.simulate(market, scenario, [1.0] * len(services.weeks(market, scenario)))
    assert result["feedback"]["total_return"] == pytest.approx(-0.0440418, abs=1e-6)
    assert result["feedback"]["mdd"] == pytest.approx(-0.357089, abs=1e-6)
    assert result["baseline_sim"]["port_value"].iloc[-1] - 1 == pytest.approx(-0.109564, abs=1e-6)
