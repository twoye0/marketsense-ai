"""보고서의 고정 학습 구간과 주별 비중 규칙을 재현한다."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from arch import arch_model
from config import RF_DAILY, ROLLING_WINDOW_DAYS, TARGET_VOL, TRADING_DAYS
from src.regime import fit_regimes
from src.simulation import detect_episodes
from src.volatility import ewma_vol, baseline_weight

TRAIN_END = pd.Timestamp("2007-12-31")
ANOMALY = pd.Timestamp("2026-07-31")
STRATEGIES = ["Regime", "EWMA", "KOSPI 100%", "GARCH"]
POLICY = {0: 1.0, 1: 0.75, 2: 0.50, 3: 0.25}
WINDOW = ROLLING_WINDOW_DAYS

def load_data(data_dir):
    daily = pd.read_csv(data_dir / "kospi_daily.csv", parse_dates=["date"]).set_index("date")
    features = pd.read_csv(data_dir / "features.csv", parse_dates=["date"])
    assert daily.index.is_unique and daily.index.is_monotonic_increasing
    assert not daily[["close", "ret"]].isna().any().any()
    np.testing.assert_allclose(np.log(daily.close).diff().iloc[1:], daily.ret.iloc[1:], atol=1e-12)
    assert set(features.date) <= set(daily.index)
    regimes = fit_regimes(features, str(TRAIN_END.date()), 4)
    return daily, regimes.set_index("date").regime

def garch_forecast(ret):
    train = 100 * ret.loc[:TRAIN_END]
    model = arch_model(train, mean="Zero", vol="GARCH", p=1, q=1)
    fit = model.fit(disp="off")
    assert fit.convergence_flag == 0
    omega, alpha, beta = fit.params[["omega", "alpha[1]", "beta[1]"]]
    var = float(fit.forecast(horizon=1).variance.iloc[-1, 0])
    oos = ret.loc[ret.index > TRAIN_END]
    result = {train.index[-1]: np.sqrt(var) / 100}
    for date, value in oos.items():
        var = omega + alpha * (100 * value)**2 + beta * var
        result[date] = np.sqrt(var) / 100
    return pd.Series(result)

def scenario_weights(decisions, index, start):
    # Reset at each scenario start, then reset on the first trading day of each new week.
    # Each weight is read from the preceding trading day's information.
    starts = pd.Series(index.to_period("W-FRI"), index=index)
    update = starts.ne(starts.shift())
    lagged = decisions.shift(1).loc[index]
    w = lagged.where(update, np.nan).ffill()
    assert w.notna().all().all() and w.ge(0).all().all() and w.le(1).all().all()
    assert w.iloc[0].equals(decisions.loc[:start].iloc[-2])
    return w

def assess_weights(simple, weights):
    assert simple.index.equals(weights.index)
    returns = weights.mul(simple, axis=0) + (1 - weights) * RF_DAILY
    values = (1 + returns).cumprod()
    drawdowns = values / values.cummax().clip(lower=1.0) - 1
    volatility = returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return pd.DataFrame({
        "return_pct": (values.iloc[-1] - 1) * 100,
        "mdd_pct": drawdowns.min() * 100,
        "annual_vol_pct": volatility * 100,
        "consistency": (1 - (volatility - TARGET_VOL).abs() / TARGET_VOL).clip(0, 1),
        "mean_stock_weight_pct": weights.mean() * 100,
    })

def evaluate(data_dir):
    daily, regime = load_data(data_dir)
    ret = daily.ret
    gvol = garch_forecast(ret)
    evol = ewma_vol(ret)
    decisions = pd.DataFrame({
        "Regime": regime.map(POLICY), "EWMA": baseline_weight(evol),
        "KOSPI 100%": pd.Series(1.0, index=ret.index), "GARCH": baseline_weight(gvol),
    }).reindex(ret.index)[STRATEGIES]
    ep_all = detect_episodes(daily.reset_index())
    episodes = [ep for ep in ep_all if ep["end"] > TRAIN_END]
    oos = daily.index[daily.index > TRAIN_END]
    rolling = [(f"rolling_{i//WINDOW+1:02}", oos[i], oos[i+WINDOW-1])
               for i in range(0, len(oos)-WINDOW+1, WINDOW)]
    cases = [("episode", str(ep["trough"].year), max(ep["start"], oos[0]), ep["end"]) for ep in episodes]
    cases += [("rolling", key, start, end) for key, start, end in rolling]
    cases += [("full", "full_oos", oos[0], oos[-1]), ("sensitivity", "before_flagged_return", oos[0], oos[oos < ANOMALY][-1])]
    simple = np.expm1(ret)
    rows = []
    for kind,key,start,end in cases:
        idx = daily.loc[start:end].index
        weights = scenario_weights(decisions, idx, start)
        summary = assess_weights(simple.loc[idx], weights)
        summary.index.name = "strategy"
        rows.append(summary.reset_index().assign(kind=kind, scenario=key, start=start, end=end, trading_days=len(idx),
                                                  includes_flagged_return=start<=ANOMALY<=end))
    results = pd.concat(rows, ignore_index=True)
    return results, pd.DataFrame(episodes)


def summarize_rolling(results):
    rolling = results[results.kind.eq("rolling")]
    return rolling.groupby("strategy", sort=False).agg(
        windows=("scenario", "size"),
        mean_return_pct=("return_pct", "mean"),
        mean_mdd_pct=("mdd_pct", "mean"),
        mean_vol_pct=("annual_vol_pct", "mean"),
        mean_score=("consistency", "mean"),
        median_score=("consistency", "median"),
        zero_scores=("consistency", lambda scores: scores.eq(0).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="재현용 MarketSense 연구 백테스트")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    results, _ = evaluate(args.data_dir)
    print(summarize_rolling(results).to_string())
