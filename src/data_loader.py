"""KOSPI 데이터 수집·전처리 (유빈)."""
import numpy as np
import pandas as pd

from config import KOSPI_CSV


def _download(start: str, end: str | None) -> pd.DataFrame:
    """FinanceDataReader(KS11)를 우선 사용하고, 없으면 yfinance(^KS11)로 대체."""
    try:
        import FinanceDataReader as fdr
        raw = fdr.DataReader("KS11", start, end)
        return raw[["Close"]].rename(columns={"Close": "close"})
    except Exception:
        import yfinance as yf
        raw = yf.download("^KS11", start=start, end=end, auto_adjust=False, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):      # 최신 yfinance는 컬럼이 MultiIndex
            close = close.iloc[:, 0]
        return close.to_frame("close")


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """index=날짜, 컬럼 close 인 원본을 받아 date, close, ret(로그수익률)로 정리한다.
    - 결측/0 이하 가격 제거, 중복 날짜 제거, 날짜 오름차순 정렬
    - 휴장일은 원래 데이터에 없으므로 거래일 기준이 유지된다."""
    df = raw.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["close"].notna() & (df["close"] > 0)]
    df["ret"] = np.log(df["close"]).diff()
    df = df.dropna(subset=["ret"])
    out = df.reset_index().rename(columns={df.index.name or "index": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out[["date", "close", "ret"]]


def load_kospi(start: str = "1996-12-01", end: str | None = None, save: bool = True) -> pd.DataFrame:
    """KOSPI 일별 종가를 수집해 date, close, ret(로그수익률) 컬럼으로 반환하고
    save=True면 KOSPI_CSV에 저장한다."""
    df = clean_prices(_download(start, end))
    if save:
        df.to_csv(KOSPI_CSV, index=False)
    return df


def read_kospi() -> pd.DataFrame:
    """저장된 KOSPI_CSV를 읽어 date를 datetime으로 변환해 반환."""
    df = pd.read_csv(KOSPI_CSV, parse_dates=["date"])
    return df


def check_quality(df: pd.DataFrame, max_abs_ret: float = 0.15) -> dict:
    """결측·이상치 점검용 요약. 일 수익률 절댓값이 max_abs_ret(기본 15%) 넘는 날을 표시."""
    d = pd.to_datetime(df["date"])
    gaps = d.diff().dt.days
    return {
        "rows": len(df),
        "start": str(d.min().date()),
        "end": str(d.max().date()),
        "n_missing": int(df[["close", "ret"]].isna().sum().sum()),
        "n_extreme_ret": int((df["ret"].abs() > max_abs_ret).sum()),
        "max_gap_days": int(gaps.max()) if len(df) > 1 else 0,
    }
