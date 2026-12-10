"""더미 모드용 합성 가격. 실제 시장 데이터와 동일한 계산 모듈로 처리한다."""

import numpy as np
import pandas as pd

_SHOCKS = [("2008-06-02", 110, -0.45), ("2020-02-17", 25, -0.33), ("2022-01-03", 190, -0.34)]


def make_dummy_kospi(seed: int = 6, start: str = "1996-12-02", end: str = "2026-11-30") -> pd.DataFrame:
    """columns: date(YYYY-MM-DD 문자열), close, ret(로그수익률)."""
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
    return out.dropna(subset=["ret"]).reset_index(drop=True)
