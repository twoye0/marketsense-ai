"""확장 백테스트와 변동성 예측 검증 (이지).

src/report_backtest.py의 데이터 검증·평가 구간·주별 비중 규칙(scenario_weights)·성과 계산(assess_weights)을
그대로 쓰고 아래를 더한다.

1. HMM 국면 전략: src/regime_hmm.py (K-Means와 같은 입력·학습 구간, 필터링 확률), 비중 100·75·50·25%
2. 학습 구간 국면별 비중: w_k = min(1, 15% / σ_k)
   σ_k = 학습 구간에서 K-Means 국면이 k였던 날 t의 다음 거래일 단순수익률 표준편차 × √252 (t, t+1 모두 학습 구간)
3. 고정 주식 비중 벤치마크: FIXED_WEIGHT (나머지 현금, 현금수익 0)
4. Sharpe·Sortino: 무위험수익률 0(config.RF_DAILY), 일별 포트폴리오 수익률로 연율화
   Sharpe = 평균 / 표준편차(ddof=1) × √252, Sortino = 평균 / √mean(min(r, 0)²) × √252
5. 상승·하락 구간: 120거래일 구간의 코스피 100% 누적수익률 > 0 이면 상승, 아니면 하락.
   구간이 끝난 뒤에야 알 수 있는 사후 구분이므로 결과 해석에만 쓴다. 모든 전략에 같은 구분을 적용한다.
6. EWMA·GARCH의 다음 거래일 분산 예측을 같은 날짜의 일별 로그수익률 제곱과 비교한 RMSE·MAE

사전 지정(결과를 보기 전에 정한 값): FIXED_WEIGHT = 0.50, 위 2·4·5의 정의,
변동성 평가 기간 = 표본 외 전체(2008-01-02~) + 2026-07-31 급등 이전까지의 민감도 구간.

실행: python -m src.extended_backtest --data-dir data/processed --out-dir results/extended
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from arch import arch_model

from config import RF_DAILY, TARGET_VOL, TRADING_DAYS
from src.regime_hmm import classify, fit_hmm, train_labels
from src.report_backtest import (ANOMALY, POLICY, TRAIN_END, WINDOW, assess_weights, garch_forecast,
                                 load_data, scenario_weights)
from src.simulation import detect_episodes
from src.volatility import baseline_weight, ewma_vol

FIXED_WEIGHT = 0.50
STRATEGIES = ["Regime", "Regime (train weights)", "Regime HMM", "EWMA", "GARCH", "KOSPI 100%", "Fixed 50%"]
ANN = np.sqrt(TRADING_DAYS)


# ---------- 변동성 모델 ----------
def garch_fit(ret: pd.Series):
    """report_backtest.garch_forecast와 같은 모델·같은 학습 구간(% 단위 로그수익률, 평균 0)."""
    res = arch_model(100 * ret.loc[:TRAIN_END], mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
    assert res.convergence_flag == 0
    return res


def garch_table(res) -> pd.DataFrame:
    t = pd.DataFrame({"estimate": res.params, "std_err": res.std_err, "t": res.tvalues, "p": res.pvalues})
    omega, alpha, beta = res.params[["omega", "alpha[1]", "beta[1]"]]
    extra = pd.DataFrame({"estimate": [alpha + beta, np.sqrt(omega / (1 - alpha - beta) * TRADING_DAYS) / 100,
                                       res.loglikelihood, res.nobs]},
                         index=["alpha+beta", "long_run_annual_vol", "loglik", "n_obs"])
    return pd.concat([t, extra])


def variance_forecast_errors(ret: pd.Series) -> pd.DataFrame:
    """t일 종가까지로 만든 t+1일 분산 예측을 r_{t+1}²와 비교. 단위는 (%)² (= 일별 분산 × 10⁴)."""
    ewma_var = ewma_vol(ret) ** 2                   # σ²_t = 0.94 σ²_{t-1} + 0.06 r²_t → t+1일 예측
    garch_var = garch_forecast(ret) ** 2            # 인덱스 t = h(t+1|t), 학습 마지막 날부터
    target = ret.shift(-1) ** 2                     # 같은 행에 r²_{t+1}
    target_date = pd.Series(ret.index, index=ret.index).shift(-1)
    df = pd.DataFrame({"ewma": ewma_var, "garch": garch_var, "realized": target, "target_date": target_date})
    df = df.loc[df.index >= garch_var.index[0]].dropna()
    df[["ewma", "garch", "realized"]] *= 1e4
    rows = []
    for name, sub in [("표본 외 전체", df), ("2026-07-31 이전", df[df.target_date < ANOMALY])]:
        for model in ("ewma", "garch"):
            err = sub[model] - sub.realized
            rows.append({"sample": name, "model": model.upper(), "n": len(sub),
                         "first_target": sub.target_date.iloc[0].date(), "last_target": sub.target_date.iloc[-1].date(),
                         "rmse_pct2": np.sqrt((err ** 2).mean()), "mae_pct2": err.abs().mean(),
                         "mean_forecast_pct2": sub[model].mean(), "mean_realized_pct2": sub.realized.mean()})
    return pd.DataFrame(rows)


# ---------- 비중 규칙 ----------
def train_policy(daily: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    """학습 구간 국면별 다음 거래일 수익률 변동성으로 비중을 산출해 보고서 규칙(100·75·50·25%)과 나란히 둔다."""
    simple = np.expm1(daily.ret)
    nxt = pd.DataFrame({"r_next": simple.shift(-1), "next_date": pd.Series(daily.index, index=daily.index).shift(-1)})
    pairs = nxt.join(regime.rename("regime"), how="inner")
    pairs = pairs[(pairs.index <= TRAIN_END) & (pairs.next_date <= TRAIN_END)]
    g = pairs.groupby("regime").r_next
    out = pd.DataFrame({"n_days": g.size(), "sigma_next_annual": g.std(ddof=1) * ANN})
    out["train_weight"] = (TARGET_VOL / out.sigma_next_annual).clip(upper=1.0)
    out["report_rule_weight"] = pd.Series(POLICY)
    return out


# ---------- 성과 ----------
def assess(simple: pd.Series, weights: pd.DataFrame) -> pd.DataFrame:
    base = assess_weights(simple, weights)
    r = weights.mul(simple, axis=0) + (1 - weights) * RF_DAILY
    base["sharpe"] = r.mean() / r.std(ddof=1) * ANN
    base["sortino"] = r.mean() / np.sqrt((r.clip(upper=0) ** 2).mean()) * ANN
    return base


def decisions_table(daily, regime, hmm_regime, policy_train):
    ret = daily.ret
    return pd.DataFrame({
        "Regime": regime.map(POLICY),
        "Regime (train weights)": regime.map(policy_train),
        "Regime HMM": hmm_regime.map(POLICY),
        "EWMA": baseline_weight(ewma_vol(ret)),
        "GARCH": baseline_weight(garch_forecast(ret)),
        "KOSPI 100%": pd.Series(1.0, index=ret.index),
        "Fixed 50%": pd.Series(FIXED_WEIGHT, index=ret.index),
    }).reindex(ret.index)[STRATEGIES]


def cases(daily):
    """report_backtest.evaluate와 같은 평가 구간."""
    episodes = [ep for ep in detect_episodes(daily.reset_index()) if ep["end"] > TRAIN_END]
    oos = daily.index[daily.index > TRAIN_END]
    out = [("episode", str(ep["trough"].year), max(ep["start"], oos[0]), ep["end"]) for ep in episodes]
    out += [("rolling", f"rolling_{i // WINDOW + 1:02}", oos[i], oos[i + WINDOW - 1])
            for i in range(0, len(oos) - WINDOW + 1, WINDOW)]
    out += [("full", "full_oos", oos[0], oos[-1]),
            ("sensitivity", "before_flagged_return", oos[0], oos[oos < ANOMALY][-1])]
    return out


def evaluate_extended(data_dir: Path) -> dict:
    daily, regime = load_data(data_dir)
    feats = pd.read_csv(data_dir / "features.csv", parse_dates=["date"])
    hfit = fit_hmm(feats, str(TRAIN_END.date()), 4)
    hmm = classify(hfit, feats).set_index("date")
    policy = train_policy(daily, regime)
    decisions = decisions_table(daily, regime, hmm.regime, policy.train_weight)
    simple = np.expm1(daily.ret)
    rows = []
    for kind, key, start, end in cases(daily):
        idx = daily.loc[start:end].index
        s = assess(simple.loc[idx], scenario_weights(decisions, idx, start))
        s.index.name = "strategy"
        rows.append(s.reset_index().assign(kind=kind, scenario=key, start=start.date(), end=end.date(), trading_days=len(idx)))
    results = pd.concat(rows, ignore_index=True)
    return {"results": results, "policy": policy, "hmm_fit": hfit, "hmm": hmm, "kmeans": regime,
            "garch": garch_table(garch_fit(daily.ret)), "vol_errors": variance_forecast_errors(daily.ret)}


def summarize(results: pd.DataFrame) -> dict:
    roll = results[results.kind.eq("rolling")].copy()
    agg = dict(windows=("scenario", "size"), mean_return_pct=("return_pct", "mean"), mean_mdd_pct=("mdd_pct", "mean"),
               mean_vol_pct=("annual_vol_pct", "mean"), mean_score=("consistency", "mean"),
               median_score=("consistency", "median"), zero_scores=("consistency", lambda x: x.eq(0).sum()),
               mean_sharpe=("sharpe", "mean"), median_sharpe=("sharpe", "median"),
               mean_sortino=("sortino", "mean"), median_sortino=("sortino", "median"),
               mean_stock_weight_pct=("mean_stock_weight_pct", "mean"))
    rolling = roll.groupby("strategy", sort=False).agg(**agg)
    kospi = roll[roll.strategy.eq("KOSPI 100%")].set_index("scenario").return_pct
    roll["market"] = np.where(roll.scenario.map(kospi) > 0, "상승 구간", "하락 구간")
    updown = roll.groupby(["market", "strategy"], sort=False).agg(
        windows=("scenario", "size"), mean_return_pct=("return_pct", "mean"), mean_mdd_pct=("mdd_pct", "mean"),
        mean_vol_pct=("annual_vol_pct", "mean"), mean_sharpe=("sharpe", "mean"), mean_sortino=("sortino", "mean"),
        mean_score=("consistency", "mean"))
    cols = ["strategy", "return_pct", "mdd_pct", "annual_vol_pct", "consistency", "sharpe", "sortino", "mean_stock_weight_pct"]
    full = results[results.kind.eq("full")][cols].set_index("strategy")
    sens = results[results.kind.eq("sensitivity")][cols].set_index("strategy")
    episodes = results[results.kind.eq("episode")].pivot(index="scenario", columns="strategy", values="mdd_pct")[STRATEGIES]
    return {"rolling": rolling, "updown": updown, "full_oos": full, "before_flagged": sens, "episode_mdd": episodes}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MarketSense 확장 백테스트 (HMM·학습 비중·고정 비중·Sharpe/Sortino·변동성 예측)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/extended"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = evaluate_extended(a.data_dir)
    summ = summarize(out["results"])
    hf = out["hmm_fit"]
    out["results"].to_csv(a.out_dir / "all_cases.csv", index=False)
    for name, table in summ.items():
        table.to_csv(a.out_dir / f"{name}.csv")
    out["policy"].to_csv(a.out_dir / "train_policy.csv")
    out["garch"].to_csv(a.out_dir / "garch_params.csv")
    out["vol_errors"].to_csv(a.out_dir / "vol_forecast_errors.csv", index=False)
    hf["inits"].to_csv(a.out_dir / "hmm_inits.csv", index=False)
    hf["state_means"].assign(label=list(train_labels(hf).values())).to_csv(a.out_dir / "hmm_states.csv")
    pd.crosstab(out["kmeans"].rename("kmeans"), out["hmm"].regime.rename("hmm")).to_csv(a.out_dir / "kmeans_vs_hmm.csv")
    pd.set_option("display.width", 200)
    print("GARCH(1,1) 모수:\n", out["garch"].round(6), "\n")
    print("분산 예측 오차 (%²):\n", out["vol_errors"].round(4).to_string(index=False), "\n")
    print("학습 구간 국면별 비중:\n", out["policy"].round(4), "\n")
    print("120거래일 38개 구간 평균:\n", summ["rolling"].round(4).to_string(), "\n")
    print("상승·하락 구간 (사후 구분, 해석용):\n", summ["updown"].round(4).to_string(), "\n")
    print("표본 외 전체:\n", summ["full_oos"].round(4).to_string())
