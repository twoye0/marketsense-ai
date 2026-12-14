# HMM·변동성 검증·확장 백테스트 실행 방법 (이지)

## 추가한 파일

| 파일 | 내용 |
| --- | --- |
| `src/regime_hmm.py` | 가우시안 HMM 국면 분류. K-Means와 같은 입력·학습 구간·번호 규칙, 필터링 확률로 국면 결정 |
| `src/extended_backtest.py` | HMM 국면 전략, 학습 구간 국면별 비중, 고정 50% 벤치마크, Sharpe·Sortino, 상승·하락 구간, EWMA·GARCH 분산 예측 RMSE·MAE |
| `tests/test_regime_hmm.py` | 합성 데이터 테스트: 필터링 확률 합 1, 미래 데이터 미사용, 상태 번호 순서 |

기존 파일은 고치지 않았다. `src/report_backtest.py`의 데이터 검증, 평가 구간, 주별 비중 규칙, 성과 계산 함수를 불러서 쓴다.

## 준비

```bash
pip install hmmlearn
```

`requirements.txt`에 `hmmlearn`을 추가해야 한다. 작성 환경은 hmmlearn 0.3.3이다.

데이터는 `report_backtest.py`와 같다. `data/processed/kospi_daily.csv`(date, close, ret)와 `data/processed/features.csv`(date, ret_20, vol_20, dd_60)를 쓴다. 두 파일은 Git에 올리지 않는다.

## 실행

```bash
python -m src.extended_backtest --data-dir data/processed --out-dir results/extended
python -m pytest -q tests/test_regime_hmm.py
MARKETSENSE_REPORT_DATA_DIR=data/processed python -m pytest -q tests/test_report_numbers.py
```

PowerShell에서는 마지막 줄 대신 아래 두 줄을 쓴다.

```powershell
$env:MARKETSENSE_REPORT_DATA_DIR = "data/processed"
python -m pytest -q tests/test_report_numbers.py
```

HMM을 초기값 100개로 적합해서 실행에 1~2분 걸린다.

## 출력 (results/extended/)

| 파일 | 내용 |
| --- | --- |
| `rolling.csv` | 120거래일 38개 구간 평균 (수익률·MDD·변동성·일관성·Sharpe·Sortino·평균 비중) |
| `updown.csv` | 상승·하락 구간별 평균 (사후 구분, 해석용) |
| `full_oos.csv`, `before_flagged.csv` | 표본 외 전체, 2026-07-31 이전까지 |
| `episode_mdd.csv` | 위기 구간별 최대낙폭 |
| `all_cases.csv` | 모든 구간·전략의 개별 결과 |
| `train_policy.csv` | 학습 구간 국면별 비중과 보고서 규칙(100·75·50·25%) |
| `garch_params.csv` | GARCH(1,1) ω·α·β, 표준오차, α+β, 장기 연율 변동성 |
| `vol_forecast_errors.csv` | EWMA·GARCH 다음 거래일 분산 예측 RMSE·MAE ((%)² 단위) |
| `hmm_inits.csv`, `hmm_states.csv`, `kmeans_vs_hmm.csv` | HMM 초기값별 로그우도, 상태 평균·라벨, K-Means와의 교차표 |

## 정의 (결과를 보기 전에 정함)

- **HMM:** 상태 4개, 공분산 full, 초기값 100개 중 학습 로그우도 최대. 평가일 t의 국면은 t일까지의 관측으로 계산한 필터링 확률 P(s_t | x_1..x_t)가 가장 큰 상태다. `predict`와 `predict_proba`는 미래 관측을 쓰므로 국면 결정에 쓰지 않는다.
- **HMM 비중:** K-Means와 같은 규칙이다. 변동성 순위 0~3번에 100·75·50·25%를 준다.
- **학습 구간 국면별 비중:** w_k = min(1, 15% / σ_k). σ_k는 학습 구간에서 K-Means 국면이 k였던 날의 다음 거래일 단순수익률 표준편차 × √252다.
- **고정 비중:** 주식 50%, 현금 50%, 현금수익 0.
- **Sharpe:** 평균 / 표준편차 × √252. **Sortino:** 평균 / √mean(min(r,0)²) × √252. 둘 다 무위험수익률 0이다.
- **상승·하락 구간:** 120거래일 구간의 코스피 누적수익률이 0보다 크면 상승이다. 사후 구분이므로 해석에만 쓴다.
- **분산 예측 평가:** t일 종가까지로 만든 t+1일 분산 예측을 r²_{t+1}(로그수익률)과 비교한다. 기간은 표본 외 전체(목표일 2008-01-02~2026-12-04)와 2026-07-31 이전까지다.
