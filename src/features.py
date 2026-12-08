"""국면 분류용 특징 생성 (유빈). 모든 특징은 해당 시점까지의 과거 데이터만 사용한다."""
import numpy as np
import pandas as pd

from config import DD_WINDOW, RET_WINDOW, TRADING_DAYS, VOL_WINDOW


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """입력: kospi_daily (date, close, ret).
    반환: date, ret_20(20일 누적 로그수익률), vol_20(20일 실현변동성, 연율화),
          dd_60(60일 고점 대비 낙폭, 0 이하) 컬럼."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)

    out = pd.DataFrame({"date": d["date"]})
    out["ret_20"] = d["ret"].rolling(RET_WINDOW).sum()
    out["vol_20"] = d["ret"].rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS)
    out["dd_60"] = d["close"] / d["close"].rolling(DD_WINDOW).max() - 1.0
    return out.dropna().reset_index(drop=True)
