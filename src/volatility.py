import pandas as pd

from config import EWMA_LAMBDA


def ewma_vol(ret: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """일별 EWMA 변동성(일 단위). 연율화는 호출 쪽에서 * sqrt(252)"""
    raise NotImplementedError
