"""공통 상수. 전원 이 파일만 import 한다. 수정은 예영에게 먼저 말하기."""

TARGET_VOL = 0.15          # 목표 연 변동성 (확정)
RF_DAILY = 0.0             # 현금 일수익률 (확정: 0으로 단순화)
TRADING_DAYS = 252
EWMA_LAMBDA = 0.94

RET_WINDOW = 20            # 20일 롤링 수익률
VOL_WINDOW = 20            # 20일 실현변동성(연율화)
DD_WINDOW = 60             # 60일 고점 대비 낙폭

K_RANGE = (3, 4)           # K-Means 군집 수 후보

EPISODE_DD_THRESHOLD = -0.20   # 미확정: 이지가 조정 가능
ROLLING_WINDOW_DAYS = 120      # 롤링 윈도우 시나리오 길이

# 데이터 경로
RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
KOSPI_CSV = f"{PROC_DIR}/kospi_daily.csv"
FEATURES_CSV = f"{PROC_DIR}/features.csv"
REGIMES_CSV = f"{PROC_DIR}/regimes.csv"
REGIME_LABELS_JSON = f"{PROC_DIR}/regime_labels.json"
