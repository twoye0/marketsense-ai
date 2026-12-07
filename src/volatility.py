"""EWMA/GARCH 변동성과 baseline 비중 (이지).

시점 규약: 변동성/비중의 인덱스 t는 "t일 종가까지의 정보로 만든 값"이다.
이 비중은 t일 장 마감 후 결정되어 t+1일 수익률에 적용된다(simulation.py에서 shift)."""
import numpy as np
import pandas as pd

from config import EWMA_LAMBDA, TARGET_VOL, TRADING_DAYS, VOL_WINDOW


def ewma_vol(ret: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """일별 EWMA 변동성(일 단위): σ_t² = λ σ_{t-1}² + (1-λ) r_t².
    초기 VOL_WINDOW일은 표본분산으로 시드를 잡고, 그 이전 값은 NaN으로 둔다.
    연율화는 호출 쪽에서 * sqrt(252)."""
    r = pd.Series(ret).astype(float)
    if len(r) < VOL_WINDOW:
        return pd.Series(np.nan, index=r.index)
    var = np.full(len(r), np.nan)
    var[VOL_WINDOW - 1] = np.mean(r.iloc[:VOL_WINDOW].values ** 2)
    for i in range(VOL_WINDOW, len(r)):
        var[i] = lam * var[i - 1] + (1 - lam) * r.iloc[i] ** 2
    return pd.Series(np.sqrt(var), index=r.index)


def garch_vol(ret: pd.Series, train_end: str | None = None) -> pd.Series:
    """GARCH(1,1) 조건부 변동성(일 단위). train_end가 주어지면 그 날짜까지의 데이터로만
    모수를 추정하고, 이후 구간은 고정된 모수로 필터링한다 (look-ahead 방지).
    ewma_vol과 같은 시점 규약을 따른다."""
    try:
        from arch import arch_model
    except ImportError as e:
        raise ImportError("GARCH에는 arch 패키지가 필요합니다: pip install arch") from e
    r = pd.Series(ret).astype(float) * 100.0          # arch는 % 단위에서 수렴이 안정적
    fit_r = r
    if train_end is not None:
        fit_r = r[pd.to_datetime(r.index) <= pd.Timestamp(train_end)]
    res = arch_model(fit_r, mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
    fixed = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1).fix(res.params)
    return fixed.conditional_volatility / 100.0


def baseline_weight(vol_daily: pd.Series, target: float = TARGET_VOL) -> pd.Series:
    """변동성 타깃팅 baseline: w_t = min(1, target / (vol_daily * sqrt(252))). 레버리지 없음.
    vol이 NaN인 구간(워밍업)은 NaN으로 남는다."""
    ann = vol_daily * np.sqrt(TRADING_DAYS)
    return (target / ann).clip(lower=0.0, upper=1.0)
