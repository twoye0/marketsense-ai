"""결과 피드백 지표 (이지)."""
import numpy as np
import pandas as pd

from config import TARGET_VOL, TRADING_DAYS
from src.simulation import portfolio_path


def _mdd(value: pd.Series) -> float:
    return float((value / value.cummax() - 1.0).min())


def consistency_score(port_ret: pd.Series, target: float = TARGET_VOL) -> float:
    """목표 변동성 일관성 = clip(1 - |σ_p - σ_target| / σ_target, 0, 1), σ_p는 연율화 실현변동성."""
    sigma_p = float(port_ret.std() * np.sqrt(TRADING_DAYS))
    return float(np.clip(1.0 - abs(sigma_p - target) / target, 0.0, 1.0))


def compute_feedback(sim: pd.DataFrame, weights: pd.Series, baseline_w: pd.Series) -> dict:
    """sim: run_simulation 결과. weights: 사용자 비중. baseline_w: baseline 비중(같은 날짜 범위).
    반환:
      total_return : 시뮬레이션 누적수익률
      mdd          : 최대 낙폭 (0 이하)
      vs_stock100  : {"return_diff", "mdd_diff"}  (포트폴리오 - 주식 100%, mdd_diff>0이면 낙폭이 더 얕음)
      vs_baseline  : {"return_diff", "mdd_diff"}  (포트폴리오 - baseline)
      consistency  : 목표 변동성 일관성 (0~1)
      realized_vol : 연율화 실현변동성 (참고용)"""
    s = sim.set_index("date")
    bw = pd.Series(baseline_w).astype(float)
    bw.index = pd.to_datetime(bw.index)
    base_ret = portfolio_path(s["stock_ret"], bw)
    base_value = (1 + base_ret).cumprod()
    port_mdd, stock_mdd, base_mdd = _mdd(s["port_value"]), _mdd(s["stock_value"]), _mdd(base_value)
    total = float(s["port_value"].iloc[-1] - 1.0)
    return {
        "total_return": total,
        "mdd": port_mdd,
        "vs_stock100": {"return_diff": total - float(s["stock_value"].iloc[-1] - 1.0),
                        "mdd_diff": port_mdd - stock_mdd},
        "vs_baseline": {"return_diff": total - float(base_value.iloc[-1] - 1.0),
                        "mdd_diff": port_mdd - base_mdd},
        "consistency": consistency_score(s["port_ret"]),
        "realized_vol": float(s["port_ret"].std() * np.sqrt(TRADING_DAYS)),
    }
