# MarketSense AI

**코스피 시장 국면을 읽고, 주식 비중을 바꿨을 때 수익률과 낙폭이 어떻게 달라지는지 체험하는 금융수학 프로젝트.**

과거 시나리오에서 주식 비중을 매주 결정하고, 내 포트폴리오를 **EWMA 기준 전략**과 **코스피 100% 보유**에 비교합니다. 연구 백테스트에서는 **K-Means 국면 기반 전략**과 **GARCH**도 같은 구간에서 평가했습니다.

[빠른 실행](#빠른-실행) · [백테스트 결과](#백테스트-결과) · [데이터 규약](https://github.com/twoye0/marketsense-ai/blob/main/docs/INTERFACE.md)

## 앱에서 무엇을 볼 수 있나요?

| ① 시나리오 선택 | ② 주별 비중 결정 | ③ 결과 비교 |
| --- | --- | --- |
| 위기 에피소드 또는 120거래일 구간을 고릅니다. | 결정일 현재의 국면·변동성·낙폭을 보고 주식 비중 0~100%를 정합니다. | 누적수익률, 최대낙폭, 목표 변동성 일관성을 확인합니다. |

<p align="center">
  <a href="https://github.com/twoye0/marketsense-ai/blob/main/docs/images/covid2020_result_merged.png">
    <img src="https://raw.githubusercontent.com/twoye0/marketsense-ai/7256420d41ced1e2bd093170f69427061380a6c7/docs/images/covid2020_result_merged.png" width="540" alt="Streamlit 앱의 2020 코로나 시나리오 결과. 내 포트폴리오, 주 1회 EWMA, 코스피 100%의 누적수익률을 비교합니다.">
  </a>
  <br>
  <em>2020 코로나 실데이터 시연. 첫 주 40%, 둘째 주 60%, 이후 100%를 입력한 예시.</em>
</p>

## 백테스트 결과

2007년 말까지 학습하고 이후 **120거래일 비중첩 구간 38개**를 평가했습니다. 아래 값은 각 구간의 지표를 평균한 결과입니다. [전체 집계표 CSV](results/rolling_summary.csv)

| 비교 전략 | 누적수익률 | 최대낙폭 | 연율화 변동성 | 일관성 점수 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 국면 기반 | +4.03% | −11.24% | 16.33% | 0.741 |
| EWMA | +2.34% | −10.15% | 13.94% | **0.854** |
| GARCH | +2.18% | **−9.76%** | 13.31% | 0.847 |
| 코스피 100% | **+4.99%** | −12.56% | 18.82% | 0.676 |

- **시장 국면** — 학습 구간에서 비교한 두 후보 중 `k=4`를 선정했습니다. 2008년 9~12월에는 84거래일 중 78일(92.86%)이 하락 국면으로 분류됐습니다.
- **수익률과 낙폭** — 국면 전략은 코스피 100%보다 평균 낙폭이 얕았고, 평균 수익률도 낮았습니다.
- **목표 일관성** — 실현 연율화 변동성이 목표 **15%**에 가까울수록 1에 가까운 점수를 받습니다. 이 평가 구간에서 EWMA의 평균 점수가 가장 높았습니다.

## 계산 방식

**코스피 일별 종가 → 20일 수익률·20일 변동성·60일 낙폭 → K-Means 국면 → 주식 비중 → 성과 비교**

국면 전략의 주식 비중은 학습 군집의 변동성이 낮은 순서대로 **100% · 75% · 50% · 25%**입니다. 주간 비중은 첫 거래일 직전까지의 정보로 정합니다. 현금 일수익률은 0%로 두고 거래비용과 배당은 반영하지 않았습니다. 앱에서는 선택한 시나리오의 첫 거래일 전까지의 데이터로 국면을 학습합니다.

## 빠른 실행

저장소 루트에서 Python 3.11을 사용합니다. 데이터 파일 없이 실행하면 **더미 데이터 모드**로 열립니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Windows PowerShell에서는 두 번째 줄 대신 `.\.venv\Scripts\Activate.ps1`을 실행합니다.

<details>
<summary><strong>실데이터 연결과 테스트</strong></summary>

이용 권한을 확보한 코스피 종합지수 데이터를 `date,close,ret` 형식으로 준비해 `data/processed/kospi_daily.csv`에 둡니다. `ret`은 일별 로그수익률입니다. 앱은 `features.csv`가 없으면 특징값을 계산합니다.

```bash
python -m src.pipeline --cached --train-end 2007-12-31
python -m pytest -q
```

보고서에 사용한 정제 CSV 두 개를 확보했다면, 아래로 보고서 수치까지 확인할 수 있습니다. 경로는 실제 로컬 데이터 폴더로 바꿔 실행합니다.

```bash
python -m src.report_backtest --data-dir data/processed
MARKETSENSE_REPORT_DATA_DIR=data/processed python -m pytest -q
```

일별 시세를 내장한 블라인드 HTML은 별도 시연 파일입니다. [파일 형식과 계산 규약](https://github.com/twoye0/marketsense-ai/blob/main/docs/INTERFACE.md)

</details>

## 코드 안내

| 위치 | 내용 |
| --- | --- |
| [`app/`](https://github.com/twoye0/marketsense-ai/tree/main/app) | Streamlit 화면, 차트, 계산 모듈 연결 |
| [`src/`](https://github.com/twoye0/marketsense-ai/tree/main/src) | 데이터 전처리, K-Means, EWMA·GARCH, 시뮬레이션 |
| [`tests/`](https://github.com/twoye0/marketsense-ai/tree/main/tests) | 국면 분류, 전략 계산, 앱 통합 테스트 |
| [`config.py`](https://github.com/twoye0/marketsense-ai/blob/main/config.py) | 목표 변동성과 평가 구간 설정 |

[실데이터 통합 검증 기록](https://github.com/twoye0/marketsense-ai/pull/3#issuecomment-7502962976) · 금융수학 프로젝트 팀 **예영 · 유빈 · 이지 · 연우**

보고서가 인용한 통합 구현은 [`report-snapshot`](https://github.com/twoye0/marketsense-ai/tree/report-snapshot)입니다. [데이터 출처와 공개 범위](docs/DATA_SOURCES.md)에서 두 시뮬레이터의 차이를 확인할 수 있습니다.
