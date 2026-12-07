"""EWMA/GARCH 변동성과 baseline 비중 (이지)."""
import pandas as pd
from config import EWMA_LAMBDA, TARGET_VOL


def ewma_vol(ret: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """일별 EWMA 변동성(일 단위). 연율화는 호출 쪽에서 * sqrt(252)."""
    raise NotImplementedError


def baseline_weight(vol_daily: pd.Series, target: float = TARGET_VOL) -> pd.Series:
    """w_t = min(1, target / (vol_daily * sqrt(252))). 레버리지 없음."""
    raise NotImplementedError
