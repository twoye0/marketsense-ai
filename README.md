# MarketSense AI

KOSPI 시장 국면과 변동성을 분석하고 변동성 목표 전략을 시뮬레이션하는 프로젝트입니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 구성

| 위치 | 담당 | 역할 |
| --- | --- | --- |
| `src/data_loader.py`, `src/features.py`, `src/regime.py` | 유빈 | 데이터, 특성, 국면 분류 |
| `src/volatility.py`, `src/simulation.py`, `src/feedback.py` | 이지 | 변동성, 시뮬레이션, 피드백 |
| `app/streamlit_app.py` | 연우 | Streamlit 대시보드 |
| `tests/`, `docs/` | | 테스트와 계획서·보고서 |

모듈은 파일 형식과 함수 시그니처로 연결하고 공통 상수는 `config.py`에서 가져옵니다. 원본 데이터는 Git에서 제외한 `data/raw/`에 보관하며 가공 결과는 `data/processed/`에서 관리합니다.

| 가공 파일 | 규약 |
| --- | --- |
| `kospi_daily.csv` | `date, close, ret`. 날짜는 `YYYY-MM-DD`, `ret`은 로그수익률 |
| `features.csv` | `date, ret_20, vol_20, dd_60`. `vol_20`은 연율화 변동성 |
| `regimes.csv` | `date, regime`. 국면은 0부터 k−1까지의 정수 |
| `regime_labels.json` | 국면 번호를 문자열 키로 쓰는 사후 해석 라벨. 예시 `{"0": "저변동 상승"}` |

## 시뮬레이션 규약

- t일에 계산한 비중은 다음 거래일 수익률에 적용합니다. 날짜별 수익률에 비중을 맞출 때 `weight.shift(1)`을 사용합니다.
- 포트폴리오 수익률을 계산하기 전에 KOSPI 로그수익률을 `numpy.expm1(ret)`로 단순수익률로 변환합니다. 전 거래일 주식 비중에 해당 일의 주식 단순수익률을 적용하고, 나머지 비중에는 현금 일수익률을 적용합니다.
- 연 목표 변동성은 15%, 현금 일수익률은 0%입니다. 일 단위 EWMA 변동성은 호출부에서 `sqrt(TRADING_DAYS)`를 곱해 연율화합니다.
- 에피소드 탐지에 쓰는 낙폭 기준 −20%는 잠정값이며 `config.py`에서 조정합니다.

함수 선언과 docstring은 `src/`에서 확인할 수 있습니다. 데이터와 시뮬레이션 계약은 [인터페이스 규약](docs/INTERFACE.md)을 참고하세요.
