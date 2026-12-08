"""시나리오 생성과 포트폴리오 시뮬레이션 (이지).

시점 규약: weights[t]는 t일 종가 이후 결정한 비중이고 t+1일 수익률에 적용된다.
첫날 수익률에는 weights의 첫 값(시작 시점 비중)을 쓴다."""
import numpy as np
import pandas as pd

from config import EPISODE_DD_THRESHOLD, RF_DAILY, ROLLING_WINDOW_DAYS

EPISODE_NAMES = {2008: "2008 금융위기", 2020: "2020 코로나", 2022: "2022 금리인상"}


def detect_episodes(df: pd.DataFrame, threshold: float = EPISODE_DD_THRESHOLD,
                    lookback: int = 250, post_trough_days: int = 60) -> list[dict]:
    """고점 대비 낙폭이 threshold 이하인 하락 사이클(신고가 갱신 ~ 다음 신고가)을 자동 탐지한다.
    사이클마다 최저점을 찾고, 시나리오 시작은 최저점 직전 lookback일 중 최고가 날짜,
    끝은 최저점 + post_trough_days일(데이터 끝을 넘지 않음)이다.
    한계: 한 사이클 안의 두 번째 하락은 별도 에피소드로 잡지 않는다."""
    d = df.reset_index(drop=True)
    close = d["close"].astype(float)
    dd = close / close.cummax() - 1.0
    cycle = (dd == 0).cumsum()
    out = []
    for _, idx in dd.groupby(cycle).groups.items():
        sub = dd.loc[idx]
        if sub.min() > threshold:
            continue
        trough = int(sub.idxmin())
        lo = max(0, trough - lookback)
        start = int(close.iloc[lo:trough + 1].idxmax())
        end = min(trough + post_trough_days, len(d) - 1)
        out.append({"start": d["date"].iloc[start], "end": d["date"].iloc[end],
                    "trough": d["date"].iloc[trough], "min_dd": float(sub.min())})
    return out


def make_scenarios(df: pd.DataFrame, threshold: float = EPISODE_DD_THRESHOLD,
                   window: int = ROLLING_WINDOW_DAYS, stride: int | None = None) -> dict:
    """{"2008 금융위기": (start, end), ..., "rolling_0": (start, end), ...}
    - 규칙 기반 에피소드: detect_episodes 결과 (2008/2020/2022 트로프 연도는 이름을 붙임)
    - 롤링 윈도우: window일 길이 창을 stride일(기본 window) 간격으로 이동
    날짜는 'YYYY-MM-DD' 문자열."""
    d = df.reset_index(drop=True)
    dates = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    scen = {}
    for ep in detect_episodes(d.assign(date=dates), threshold):
        year = pd.Timestamp(ep["trough"]).year
        name = EPISODE_NAMES.get(year, f"하락장 {year}")
        scen[name] = (str(ep["start"]), str(ep["end"]))
    stride = stride or window
    for i, s in enumerate(range(0, len(d) - window + 1, stride)):
        scen[f"rolling_{i}"] = (dates.iloc[s], dates.iloc[s + window - 1])
    return scen


def portfolio_path(r_simple: pd.Series, weights: pd.Series, rf_daily: float = RF_DAILY) -> pd.Series:
    """단순수익률 r과 비중으로 포트폴리오 일수익률을 계산한다.
    port_ret_t = w_{t-1} r_t + (1 - w_{t-1}) rf  (첫날은 weights의 첫 값)."""
    w = weights.reindex(r_simple.index)
    w_applied = w.shift(1)
    w_applied.iloc[0] = w.iloc[0]
    if w_applied.isna().any():
        raise ValueError("weights에 결측이 있거나 수익률 날짜 범위를 덮지 못합니다.")
    return w_applied * r_simple + (1.0 - w_applied) * rf_daily


def run_simulation(df: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """df: 시나리오 구간의 date, close, ret(로그수익률). weights: date 인덱스, 0~1.
    반환 컬럼: date, weight(적용 비중), stock_ret, port_ret, port_value, stock_value, mdd_running.
    value는 시작 1.0 기준 누적가치이고, mdd_running은 고점 대비 낙폭(0 이하)이다."""
    d = df[["date", "ret"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")
    w = pd.Series(weights).astype(float)
    w.index = pd.to_datetime(w.index)
    if ((w < 0) | (w > 1)).any():
        raise ValueError("비중은 0~1 범위여야 합니다.")
    r = np.exp(d["ret"]) - 1.0                          # 로그수익률 -> 단순수익률
    port_ret = portfolio_path(r, w)
    w_applied = w.reindex(r.index).shift(1)
    w_applied.iloc[0] = w.reindex(r.index).iloc[0]
    out = pd.DataFrame({
        "weight": w_applied, "stock_ret": r, "port_ret": port_ret,
        "port_value": (1 + port_ret).cumprod(), "stock_value": (1 + r).cumprod(),
    })
    out["mdd_running"] = out["port_value"] / out["port_value"].cummax() - 1.0
    return out.reset_index()
