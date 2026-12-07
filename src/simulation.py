"""시나리오 생성과 포트폴리오 시뮬레이션 (이지)."""
import pandas as pd


def make_scenarios(df: pd.DataFrame) -> dict:
    """{"2008 금융위기": (start, end), ..., "rolling_0": (start, end), ...}"""
    raise NotImplementedError


def run_simulation(df: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """반환 컬럼: date, port_ret, port_value, stock_value(주식100%), mdd_running.
    port_ret_t = w_{t-1} * r_t + (1 - w_{t-1}) * RF_DAILY (r은 단순수익률)."""
    raise NotImplementedError
