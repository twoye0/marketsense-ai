# MarketSense AI

코스피 시장 국면을 K-Means로 분류하고, 시나리오별로 주식 비중을 정해 수익률과 위험을 비교하는 금융수학 프로젝트입니다. 연구용 백테스트는 국면 기반 전략, EWMA·GARCH 변동성 목표 전략, 코스피 100% 보유를 비교합니다.

## 빠른 실행

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Windows PowerShell에서는 환경 활성화 명령으로 `.\.venv\Scripts\Activate.ps1`을 사용합니다. 가공 데이터가 없으면 앱은 더미 데이터로 열립니다. 시나리오를 고르고 주별 주식 비중을 입력하면 누적수익률, 최대낙폭(MDD), 일관성 점수를 확인할 수 있습니다.

```bash
python -m pytest -q
```

## 실데이터로 실행

이용 권한을 확보한 코스피 종합지수 거래일별 데이터를 로컬의 `data/processed/kospi_daily.csv`에 둡니다. 입력 형식은 [데이터·함수 인터페이스](docs/INTERFACE.md)를 따릅니다. `features.csv`가 없으면 앱이 주어진 가격과 수익률에서 특징값을 계산합니다.

아래 명령은 같은 로컬 CSV를 입력으로 받아 2007년 말까지의 특징값으로 국면 모델을 학습하고 특징값·국면·라벨을 저장합니다. 최초 데이터 수집에는 외부 연결이 필요하지만 캐시 실행은 로컬 파일만 사용합니다.

```bash
python -m src.pipeline --cached --train-end 2007-12-31
```

연구 백테스트는 2007년 말까지 학습한 모델을 고정하고 표본 외 구간에서 평가합니다. Streamlit 앱은 선택한 시나리오의 첫 거래일 직전까지 학습합니다. 연 목표 변동성은 **15%**, 현금 일수익률은 **0%**, 비중 결정 주기는 **주 1회**입니다.

## 저장소 안내

| 위치 | 내용 |
| --- | --- |
| [`app/`](app/) | Streamlit 화면과 모듈 연결 |
| [`src/`](src/) | 데이터 전처리, 국면 분류, 변동성 추정, 시뮬레이션 |
| [`tests/`](tests/) | 국면 파이프라인, 시뮬레이션, 앱 통합 테스트 |
| [`config.py`](config.py) | 비교 전략에 공통으로 사용하는 설정 |
| [`docs/INTERFACE.md`](docs/INTERFACE.md) | 로컬 데이터 형식과 계산 규약 |

[Streamlit 2020 코로나 검증 화면](docs/images/covid2020_result_merged.png)과 [앱 통합 검증 기록](https://github.com/twoye0/marketsense-ai/pull/3#issuecomment-7502962976)을 확인할 수 있습니다. 발표용 블라인드 HTML은 별도 시연 파일입니다.

원본과 가공 일별 데이터는 로컬에서 관리합니다. 데이터가 내장된 시연 파일을 공유할 때는 해당 데이터의 이용 조건을 확인합니다.

이 시뮬레이터는 금융수학 교육용입니다.
