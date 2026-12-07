import pandas as pd


def fit_regimes(features: pd.DataFrame, train_end: str, k: int) -> pd.DataFrame:
    """train_end 이전 데이터로만 스케일러+K-Means 학습 후,
    전체 구간에 regime 컬럼을 붙여 반환 (look-ahead 방지)"""
    raise NotImplementedError
