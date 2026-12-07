"""국면 분류용 특징 생성 (유빈)."""
import pandas as pd


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """입력: kospi_daily (date, close, ret).
    반환: date, ret_20, vol_20(연율화), dd_60 컬럼. FEATURES_CSV에 저장."""
    raise NotImplementedError
