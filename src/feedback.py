"""결과 피드백 지표 (이지)."""
import pandas as pd


def compute_feedback(sim: pd.DataFrame, weights: pd.Series, baseline_w: pd.Series) -> dict:
    """반환: {"total_return", "mdd", "vs_stock100", "vs_baseline", "consistency"}
    consistency = clip(1 - |sigma_p - TARGET_VOL| / TARGET_VOL, 0, 1)"""
    raise NotImplementedError
