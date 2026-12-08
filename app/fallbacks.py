"""앱 전용 임시 구현 (연우).

`src/` 의 함수가 아직 NotImplementedError 인 동안 화면을 만들고 테스트하기 위한 것이다.
각 함수는 `src/` docstring 과 docs/INTERFACE.md 의 규약을 그대로 따른다.
`src/` 쪽 구현이 생기면 app/services.py 가 자동으로 그쪽을 쓰므로 이 파일은 지워도 된다.

- make_dummy_kospi : kospi_daily.csv 와 같은 모양의 더미 데이터 (실제 KOSPI 아님)
- 나머지          : src 함수와 같은 이름·시그니처·반환 컬럼
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (DD_WINDOW, EPISODE_DD_THRESHOLD, EWMA_LAMBDA, RET_WINDOW, RF_DAILY,
                    ROLLING_WINDOW_DAYS, TARGET_VOL, TRADING_DAYS, VOL_WINDOW)


# ---------------------------------------------------------------------------
# 더미 데이터 (data_loader.load_kospi 대체)
# ---------------------------------------------------------------------------
# 이름 붙은 에피소드가 더미에서도 잡히도록 넣는 하락 충격: (시작, 거래일 수, 누적 하락)
_SHOCKS = [("2008-06-02", 110, -0.45), ("2020-02-17", 25, -0.33), ("2022-01-03", 190, -0.34)]


def make_dummy_kospi(seed: int = 6, start: str = "1996-12-02", end: str = "2026-11-30") -> pd.DataFrame:
    """columns: date(YYYY-MM-DD 문자열), close, ret(로그수익률). 첫 행 ret 은 NaN."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # 2국면 전환 (평온/위기) + 지정 하락 충격
    p_stay = np.array([1 - 1 / 150, 1 - 1 / 40])
    mu = np.array([0.0006, -0.0004])
    sd = np.array([0.012, 0.024])
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = rng.random() < p_stay[state[t - 1]]
        state[t] = state[t - 1] if stay else 1 - state[t - 1]
    ret = mu[state] + sd[state] * rng.standard_normal(n)
    for s, length, total in _SHOCKS:
        i0 = dates.searchsorted(pd.Timestamp(s))
        i1 = min(i0 + length, n)
        ret[i0:i1] += np.log1p(total) / (i1 - i0)
        ret[i0:i1] += rng.standard_normal(i1 - i0) * 0.012  # 하락기 변동성 확대
        rebound = min(i1 + length, n)
        ret[i1:rebound] += -np.log1p(total) * 0.6 / max(rebound - i1, 1)
    close = 700 * np.exp(np.cumsum(ret))
    out = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": np.round(close, 2)})
    out["ret"] = np.log(out["close"]).diff()
    return out


# ---------------------------------------------------------------------------
# features.make_features
# ---------------------------------------------------------------------------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """date, ret_20, vol_20(연율화), dd_60. 모두 과거 창(뒤를 보지 않음)."""
    close = df["close"].astype(float)
    ret = df["ret"].astype(float)
    return pd.DataFrame({
        "date": df["date"],
        "ret_20": np.log(close / close.shift(RET_WINDOW)),
        "vol_20": ret.rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS),
        "dd_60": close / close.rolling(DD_WINDOW, min_periods=1).max() - 1,
    })


# ---------------------------------------------------------------------------
# regime.fit_regimes / label_regimes
# ---------------------------------------------------------------------------
FEATURE_COLS = ["ret_20", "vol_20", "dd_60"]


def fit_regimes(features: pd.DataFrame, train_end: str, k: int) -> pd.DataFrame:
    """train_end(포함)까지의 데이터로만 스케일러+K-Means 학습, 전체 구간에 regime 부여.

    앱은 train_end 로 첫 주 결정일(시나리오 첫 거래일 직전 거래일)을 넘긴다.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    f = features.dropna(subset=FEATURE_COLS).copy()
    train = f[pd.to_datetime(f["date"]) <= pd.Timestamp(train_end)]
    if len(train) < k * 20:
        raise ValueError(f"{train_end} 까지의 학습 데이터가 {len(train)}행뿐입니다.")
    scaler = StandardScaler().fit(train[FEATURE_COLS])
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(scaler.transform(train[FEATURE_COLS]))
    f["regime"] = km.predict(scaler.transform(f[FEATURE_COLS])).astype(int)
    return f[["date", "regime"]].reset_index(drop=True)


def label_regimes(features: pd.DataFrame, regimes: pd.DataFrame) -> dict:
    """군집별 평균 ret_20·vol_20 으로 사후 라벨."""
    m = features.merge(regimes, on="date")
    g = m.groupby("regime")[["ret_20", "vol_20"]].mean()
    rank = g["vol_20"].rank(method="first").astype(int)  # 1 = 가장 낮은 변동성
    labels = {}
    for r, row in g.iterrows():
        vol = "저변동" if rank[r] == 1 else ("고변동" if rank[r] == len(g) else "중변동")
        trend = "상승" if row["ret_20"] > 0.01 else ("하락" if row["ret_20"] < -0.01 else "횡보")
        labels[str(int(r))] = f"{vol} {trend}"
    # 같은 이름이 겹치면 번호를 붙인다
    seen: dict[str, int] = {}
    for key in sorted(labels, key=int):
        name = labels[key]
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            labels[key] = f"{name} {seen[name]}"
    return labels


# ---------------------------------------------------------------------------
# volatility
# ---------------------------------------------------------------------------
def ewma_vol(ret: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """일 단위 EWMA 변동성 (t 시점까지의 정보)."""
    r2 = ret.fillna(0.0) ** 2
    var = r2.ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var)


def baseline_weight(vol_daily: pd.Series, target: float = TARGET_VOL) -> pd.Series:
    """w_t = min(1, target / (vol_daily * sqrt(252)))."""
    ann = vol_daily * np.sqrt(TRADING_DAYS)
    return (target / ann).clip(upper=1.0).fillna(1.0)


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
_NAMED = [("2008 금융위기", "2008-10-24"), ("2020 코로나", "2020-03-19"), ("2022 금리 인상", "2022-09-30")]


def detect_episodes(df: pd.DataFrame, threshold: float = EPISODE_DD_THRESHOLD) -> list[tuple[str, str]]:
    """고점 대비 threshold 이하로 빠진 구간의 (고점일, 저점일)."""
    close = df["close"].to_numpy()
    dates = df["date"].to_numpy()
    eps, peak_i, trough_i, in_dd = [], 0, 0, False
    for i in range(1, len(close)):
        if close[i] >= close[peak_i]:
            if in_dd:
                eps.append((dates[peak_i], dates[trough_i]))
                in_dd = False
            peak_i = trough_i = i
        else:
            if close[i] < close[trough_i]:
                trough_i = i
            if close[trough_i] / close[peak_i] - 1 <= threshold:
                in_dd = True
    if in_dd:
        eps.append((dates[peak_i], dates[trough_i]))
    return [(str(a), str(b)) for a, b in eps]


def make_scenarios(df: pd.DataFrame) -> dict:
    """{"2008 금융위기": (start, end), ..., "rolling_0": (start, end), ...}

    에피소드: 고점(저점 전 최대 120거래일로 제한) → 저점 후 60거래일 (반등 일부 포함).
    알려진 위기 저점을 포함하면 그 이름을 붙인다.
    롤링: ROLLING_WINDOW_DAYS 거래일씩 겹치지 않게 자른 구간.
    """
    dates = pd.Index(df["date"].astype(str))
    out: dict[str, tuple[str, str]] = {}
    for peak, trough in detect_episodes(df):
        ti = dates.get_loc(trough)
        peak = max(peak, dates[max(ti - 120, 0)])
        end = dates[min(ti + 60, len(dates) - 1)]
        name = next((n for n, d in _NAMED if peak <= d <= end), f"{peak[:4]} 하락 에피소드")
        if name in out:
            name = f"{name} ({peak[:7]})"
        out[name] = (peak, end)
    # 롤링: 앞쪽은 국면 학습용으로 남겨 두기 위해 3년 뒤부터 시작
    first = 3 * TRADING_DAYS
    i, j = first, 0
    while i + ROLLING_WINDOW_DAYS <= len(dates):
        out[f"rolling_{j}"] = (dates[i], dates[i + ROLLING_WINDOW_DAYS - 1])
        i += ROLLING_WINDOW_DAYS
        j += 1
    return out


def run_simulation(df: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """date, port_ret, port_value, stock_value(주식100%), mdd_running.

    port_ret_t = w_{t-1} * r_t + (1 - w_{t-1}) * RF_DAILY,  r = exp(ret) - 1.
    weights 는 df 와 같은 순서·길이 (위치 기준). 첫 행은 기준점(가치 1)이다.
    """
    r = np.expm1(df["ret"].astype(float).to_numpy())
    w = pd.Series(np.asarray(weights, dtype=float)).shift(1).to_numpy()
    port = np.where(np.isnan(w), 0.0, w * r + (1 - w) * RF_DAILY)
    port[0] = 0.0
    stock = r.copy()
    stock[0] = 0.0
    pv = np.cumprod(1 + port)
    sv = np.cumprod(1 + np.nan_to_num(stock))
    out = pd.DataFrame({"date": df["date"].to_numpy(), "port_ret": port, "port_value": pv, "stock_value": sv})
    out["mdd_running"] = out["port_value"] / out["port_value"].cummax() - 1
    return out


# ---------------------------------------------------------------------------
# feedback
# ---------------------------------------------------------------------------
def _mdd(v: pd.Series) -> float:
    return float((v / v.cummax() - 1).min())


def consistency_score(port_ret: pd.Series, target: float = TARGET_VOL) -> float:
    """PR #1 과 같은 정의: clip(1 - |σ_p - target| / target, 0, 1), σ_p 는 연율화 실현변동성."""
    sigma_p = float(pd.Series(port_ret).std(ddof=1) * np.sqrt(TRADING_DAYS))
    return float(np.clip(1.0 - abs(sigma_p - target) / target, 0.0, 1.0))


def compute_feedback(sim: pd.DataFrame, weights: pd.Series, baseline_w: pd.Series) -> dict:
    """PR #1(src/feedback.py)과 같은 구조.
    {"total_return", "mdd", "vs_stock100": {"return_diff", "mdd_diff"}, "vs_baseline": {...},
     "consistency", "realized_vol"}. mdd_diff > 0 이면 비교 대상보다 낙폭이 얕다."""
    total = float(sim["port_value"].iloc[-1] / sim["port_value"].iloc[0] - 1)
    stock_total = float(sim["stock_value"].iloc[-1] / sim["stock_value"].iloc[0] - 1)
    base_df = sim[["date"]].copy()
    base_df["ret"] = np.log1p(sim["stock_value"].pct_change().fillna(0.0))
    base = run_simulation(base_df, baseline_w)
    base_total = float(base["port_value"].iloc[-1] / base["port_value"].iloc[0] - 1)
    sigma_p = float(sim["port_ret"].iloc[1:].std(ddof=1) * np.sqrt(TRADING_DAYS))
    consistency = float(np.clip(1 - abs(sigma_p - TARGET_VOL) / TARGET_VOL, 0, 1))
    mdd = _mdd(sim["port_value"])
    return {"total_return": total, "mdd": mdd,
            "vs_stock100": {"return_diff": total - stock_total, "mdd_diff": mdd - _mdd(sim["stock_value"])},
            "vs_baseline": {"return_diff": total - base_total, "mdd_diff": mdd - _mdd(base["port_value"])},
            "consistency": consistency, "realized_vol": sigma_p}
