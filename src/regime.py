"""K-Means 시장 국면 분류 (유빈)."""
import pandas as pd


def fit_regimes(features: pd.DataFrame, train_end: str, k: int) -> pd.DataFrame:
    """train_end 이전 데이터로만 스케일러+K-Means를 학습하고,
    전체 구간에 regime 컬럼을 붙여 반환한다 (look-ahead 방지)."""
    raise NotImplementedError


def label_regimes(features: pd.DataFrame, regimes: pd.DataFrame) -> dict:
    """군집 중심의 평균 수익률·변동성으로 사후 라벨링. {"0": "저변동 상승", ...}"""
    raise NotImplementedError
