"""화면과 src 모듈 사이의 연결층 (연우).

- src 함수를 먼저 부르고, 아직 NotImplementedError 이면 app/fallbacks.py 의 같은 함수를 쓴다.
- 가공 CSV(data/processed/)가 있으면 그것을, 없으면 더미 데이터를 쓴다.
- 국면은 첫 주 결정일(시나리오 첫 거래일 직전 거래일)까지의 데이터로만 학습한다 (look-ahead 방지, INTERFACE.md).
- 주별 비중 → 일별 비중: 한 주의 비중은 그 주 첫 거래일 직전 거래일 종가에 정한다.
  run_simulation 이 w.shift(1) 을 적용하므로, t일 비중 = "t+1일이 속한 주"의 비중.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from app import fallbacks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 어떤 함수가 임시 구현으로 돌았는지 화면에 보여 주기 위해 기록
USED_FALLBACK: set[str] = set()


def call(module: str, name: str, *args, **kwargs):
    """src.<module>.<name> 을 부르고, 아직 없거나 미구현이면 fallbacks.<name> 으로 대체."""
    fn = getattr(importlib.import_module(f"src.{module}"), name, None)
    try:
        if fn is None:
            raise NotImplementedError
        return fn(*args, **kwargs)
    except NotImplementedError:
        USED_FALLBACK.add(f"{module}.{name}")
        return getattr(fallbacks, name)(*args, **kwargs)


def _path(rel: str) -> str:
    return os.path.join(ROOT, rel)


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    kospi: pd.DataFrame      # date(str), close, ret
    features: pd.DataFrame   # date(str), ret_20, vol_20, dd_60
    source: str              # "processed" | "dummy"
    baseline: pd.Series | None = None


def load_market(seed: int = 6) -> MarketData:
    if os.path.exists(_path(config.KOSPI_CSV)):
        kospi = pd.read_csv(_path(config.KOSPI_CSV), dtype={"date": str})
        source = "processed"
    else:
        kospi = fallbacks.make_dummy_kospi(seed)
        source = "dummy"
    _check_columns(kospi, ["date", "close", "ret"], "kospi_daily")
    kospi = kospi.sort_values("date").reset_index(drop=True)
    if source == "processed" and os.path.exists(_path(config.FEATURES_CSV)):
        feats = pd.read_csv(_path(config.FEATURES_CSV), dtype={"date": str})
    else:
        feats = call("features", "make_features", kospi)
    _check_columns(feats, ["date", "ret_20", "vol_20", "dd_60"], "features")
    return MarketData(kospi, feats.sort_values("date").reset_index(drop=True), source)


def _check_columns(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: 규약 컬럼 {missing} 이 없습니다 (docs/INTERFACE.md).")


# ---------------------------------------------------------------------------
# 시나리오
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    key: str
    kind: str        # "episode" | "rolling"
    start: str
    end: str

    @property
    def title(self) -> str:
        if self.kind == "rolling":
            return f"롤링 {self.key.split('_')[-1]} · {self.start} ~ {self.end}"
        return f"{self.key} · {self.start} ~ {self.end}"


MIN_TRAIN_ROWS = 252   # 국면 학습에 필요한 최소 특징 행 수 (약 1년). PR #2 fit_regimes 는 100행 미만이면 오류.


def scenarios(m: MarketData) -> list[Scenario]:
    """결정일까지 특징 데이터가 MIN_TRAIN_ROWS 행 이상인 시나리오만 (화면에서 고른 뒤 학습 오류가 나지 않게)."""
    raw = call("simulation", "make_scenarios", m.kospi)
    feat_dates = m.features.dropna()["date"].astype(str).sort_values().to_numpy()
    days = m.kospi["date"].tolist()
    out = []
    for key, (s, e) in raw.items():
        s, e = str(pd.Timestamp(s).date()), str(pd.Timestamp(e).date())
        if s not in days or days.index(s) == 0:
            continue
        cutoff = days[days.index(s) - 1]
        if feat_dates.searchsorted(cutoff, side="right") < MIN_TRAIN_ROWS:
            continue
        out.append(Scenario(key, "rolling" if key.startswith("rolling_") else "episode", s, e))
    return out


# ---------------------------------------------------------------------------
# 국면 (첫 주 결정일까지의 데이터로만 학습)
# ---------------------------------------------------------------------------
def train_cutoff(m: MarketData, sc: "Scenario") -> str:
    """국면 학습 마감일 = 첫 주 결정일 (시나리오 첫 거래일 직전 거래일, 이날 종가까지는 아는 정보).

    시나리오 시작일(sc.start)을 그대로 넘기면, fit_regimes 가 train_end 를 '포함'으로 구현했을 때
    시작일 하루치가 학습에 섞인다. 직전 거래일을 '포함'으로 넘기면 미래 정보가 없다.
    """
    return weeks(m, sc)[0].decision_day


def regimes_for(m: MarketData, cutoff: str, k: int) -> tuple[pd.DataFrame, dict]:
    """cutoff(포함)까지의 데이터로 국면을 학습·라벨링한다. cutoff 는 train_cutoff() 로 구한다."""
    reg = call("regime", "fit_regimes", m.features, train_end=cutoff, k=k)
    _check_columns(reg, ["date", "regime"], "regimes")
    reg = reg.assign(date=pd.to_datetime(reg["date"]).dt.strftime("%Y-%m-%d"), regime=reg["regime"].astype(int))
    # 라벨도 학습 구간의 특징만으로 붙인다 — 뒤 구간 평균이 라벨에 섞이지 않게
    f_train = m.features[m.features["date"] <= cutoff]
    labels = call("regime", "label_regimes", f_train, reg[reg["date"] <= cutoff])
    labels = {str(k_): v for k_, v in labels.items()}
    return reg, labels


def regime_order(m: MarketData, reg: pd.DataFrame, cutoff: str) -> list[int]:
    """학습 구간 평균 vol_20 오름차순 국면 번호 (색 순서용)."""
    f = m.features.merge(reg, on="date")
    f = f[f["date"] <= cutoff]
    return f.groupby("regime")["vol_20"].mean().sort_values().index.astype(int).tolist()


# ---------------------------------------------------------------------------
# 주 단위
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Week:
    no: int                # 1부터
    first_day: str
    last_day: str
    decision_day: str      # 첫 거래일 직전 거래일 (이날 종가까지의 정보로 비중 결정)


def weeks(m: MarketData, sc: Scenario) -> list[Week]:
    d = m.kospi["date"]
    days = d[(d >= sc.start) & (d <= sc.end)].reset_index(drop=True)
    if days.empty:
        return []
    all_days = d.tolist()
    period = pd.to_datetime(days).dt.to_period("W-FRI")
    out = []
    for i, (_, grp) in enumerate(days.groupby(period.values, sort=True)):
        first = grp.iloc[0]
        idx = all_days.index(first)
        decision = all_days[idx - 1] if idx > 0 else first
        out.append(Week(i + 1, first, grp.iloc[-1], decision))
    return out


def scenario_frame(m: MarketData, sc: Scenario) -> pd.DataFrame:
    """결정일(첫 주 직전 거래일)부터 시나리오 끝까지의 kospi_daily. 첫 행이 기준점(가치 1).

    기준점 행의 ret 은 0 으로 둔다: 결정일 수익률은 시나리오 전에 이미 일어난 일이다.
    run_simulation 이 첫 행을 기준점으로 쓰든(임시 구현), 첫 행 수익률에 첫 비중을 적용하든(PR #1)
    결정일 수익률이 성과에 들어가지 않는다.
    """
    ws = weeks(m, sc)
    d = m.kospi["date"]
    frame = m.kospi[(d >= ws[0].decision_day) & (d <= sc.end)].reset_index(drop=True)
    frame.loc[0, "ret"] = 0.0
    return frame


def daily_weights(frame: pd.DataFrame, ws: list[Week], week_w: list[float]) -> pd.Series:
    """t일 비중 = t 다음 거래일이 속한 주의 비중. 마지막 날은 마지막 주 비중.

    index 는 frame 의 날짜 문자열이다. run_simulation 이 위치로 맞추든(shift(1)) 날짜로 맞추든 같은 결과가 나온다.
    """
    dates = frame["date"].tolist()
    firsts = [w.first_day for w in ws]
    out = np.empty(len(dates))
    k = 0
    for i in range(len(dates)):
        nxt = dates[i + 1] if i + 1 < len(dates) else dates[i]
        while k + 1 < len(firsts) and nxt >= firsts[k + 1]:
            k += 1
        out[i] = week_w[k] if k < len(week_w) else np.nan
    return pd.Series(out, index=pd.Index(dates, name="date"), name="weight")


def baseline_all(m: MarketData) -> pd.Series:
    """전체 기간 baseline 비중 (EWMA 는 과거만 보므로 전체로 계산해도 미래 정보 없음). index=date."""
    if m.baseline is None:
        vol = call("volatility", "ewma_vol", m.kospi["ret"].astype(float))
        w = pd.Series(np.asarray(call("volatility", "baseline_weight", vol), dtype=float), index=m.kospi["date"].values)
        m.baseline = w
    return m.baseline


def baseline_weekly(m: MarketData, ws: list[Week]) -> list[float]:
    """주별 기준 비중 = 각 주 결정일 종가까지의 EWMA 비중 (백테스트와 같은 주 1회 리밸런싱).

    입력 화면의 "기준 비중 (EWMA)" 와 같은 값이다.
    """
    w = baseline_all(m)
    return [float(w.get(x.decision_day, np.nan)) for x in ws]


def baseline_daily(m: MarketData, frame: pd.DataFrame, ws: list[Week]) -> pd.Series:
    """주별 기준 비중을 사용자 비중과 똑같이 일별로 편다: 그 주 첫 거래일 수익률부터 한 주 동안 유지."""
    return daily_weights(frame, ws, baseline_weekly(m, ws)).rename("baseline_w")


@dataclass
class WeekInfo:
    regime: int | None
    regime_label: str
    vol_20: float
    dd_60: float
    ret_20: float
    baseline_w: float


def week_info(m: MarketData, reg: pd.DataFrame, labels: dict, week: Week) -> WeekInfo:
    """결정일 종가 기준 정보만 (그 주 이후 값은 보지 않는다)."""
    f = m.features.set_index("date")
    row = f.loc[week.decision_day] if week.decision_day in f.index else None
    r = reg.set_index("date")["regime"]
    rg = int(r.loc[week.decision_day]) if week.decision_day in r.index else None
    w = baseline_all(m)
    return WeekInfo(rg, labels.get(str(rg), "–") if rg is not None else "–",
                    float(row["vol_20"]) if row is not None else np.nan,
                    float(row["dd_60"]) if row is not None else np.nan,
                    float(row["ret_20"]) if row is not None else np.nan,
                    float(w.get(week.decision_day, np.nan)))


def _sim(frame: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """run_simulation 결과의 date 를 'YYYY-MM-DD' 문자열로 맞춘다 (PR #1 은 Timestamp 로 돌려준다)."""
    sim = call("simulation", "run_simulation", frame, w)
    return sim.assign(date=pd.to_datetime(sim["date"]).dt.strftime("%Y-%m-%d"))


def simulate(m: MarketData, sc: Scenario, week_w: list[float]) -> dict:
    """feedback 은 compute_feedback 규약(PR #1):
    total_return, mdd, consistency, vs_stock100/vs_baseline = {"return_diff", "mdd_diff"}.

    - 기준선(EWMA)은 주 1회: 각 주 결정일 비중을 그 주 동안 유지한다 (baseline_daily).
    - 일관성 점수는 실제 거래일 수익률만 쓴다. sim 첫 행은 결정일 기준점(수익률 0)이라
      consistency_score 에 sim["port_ret"].iloc[1:] 을 넘겨 다시 계산한다.
    """
    ws = weeks(m, sc)
    frame = scenario_frame(m, sc)
    w = daily_weights(frame, ws, week_w)
    sim = _sim(frame, w)
    base_week = baseline_weekly(m, ws)
    base_w = baseline_daily(m, frame, ws)
    fb = dict(call("feedback", "compute_feedback", sim, w, base_w))
    trade = sim["port_ret"].iloc[1:]
    fb["consistency"] = float(call("feedback", "consistency_score", trade))
    fb["realized_vol"] = float(trade.std(ddof=1) * np.sqrt(config.TRADING_DAYS))
    base_sim = _sim(frame, base_w)
    return {"sim": sim, "weights": w, "baseline_w": base_w, "baseline_week": base_week, "baseline_sim": base_sim,
            "feedback": fb, "weeks": ws}

