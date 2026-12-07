# 인터페이스 규약

## 데이터 파일 (`data/processed/`)
| 파일 | 담당 | 컬럼 |
|---|---|---|
| `kospi_daily.csv` | 유빈 | `date, close, ret` (ret=로그수익률, date=YYYY-MM-DD) |
| `features.csv` | 유빈 | `date, ret_20, vol_20, dd_60` (vol_20은 연율화) |
| `regimes.csv` | 유빈 | `date, regime` (정수 0~k-1) |
| `regime_labels.json` | 유빈 | `{"0": "저변동 상승", ...}` |

## 시뮬레이션 규칙
- 비중은 전일 정보로 결정, 당일 수익률에 적용: `port_ret_t = w_{t-1} * r_t + (1 - w_{t-1}) * RF_DAILY`
- `ret`는 로그수익률이므로 포트폴리오 계산 전 단순수익률로 변환: `r = exp(ret) - 1`
- K-Means 학습은 각 시나리오 시작 시점 이전 데이터로만 수행 (look-ahead 방지)

## 확정 사항
- 목표 변동성 15%, 현금 수익률 0
- 일관성 점수 = 1 - |σ_p - σ_target| / σ_target (0~1로 clip)
