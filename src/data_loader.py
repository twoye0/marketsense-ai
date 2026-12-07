"""KOSPI 데이터 수집·전처리 (유빈)."""
import pandas as pd
from config import KOSPI_CSV


def load_kospi(start: str = "1996-12-01", end: str | None = None) -> pd.DataFrame:
    """KOSPI 일별 종가를 수집해 date, close, ret(로그수익률) 컬럼으로 반환하고
    KOSPI_CSV에 저장한다. 휴장일은 제외(거래일 기준), 결측·이상치 점검 포함."""
    raise NotImplementedError
