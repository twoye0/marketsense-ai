"""가우시안 HMM 시장 국면 분류 (이지).

K-Means(src/regime.py)와 같은 조건으로 맞춘다.
- 입력: 같은 3개 특징(ret_20, vol_20, dd_60), 같은 features.csv
- 학습: train_end 이전(포함) 데이터로만 StandardScaler와 HMM을 적합하고 이후 고정
- 초기화: 서로 다른 시드로 N_INIT번 적합해 학습 로그우도가 가장 높은 모델 선택 (K-Means n_init=10과 같은 역할).
  HMM 우도는 국소해가 많아 시드 0~9(10회)로는 국소해에 머물렀다. 학습 로그우도만 기준으로 100회로 늘렸다.
- 번호: 학습된 상태 평균의 vol_20 오름차순으로 0..k-1 (0 = 가장 저변동)
- 라벨: 학습된 상태 평균 ret_20의 부호로 상승·하락 (학습 기반 라벨, 표본 외 정보 미사용)

평가일 t의 국면은 t일까지의 관측만 쓴 필터링 확률 P(s_t | x_1..x_t)가 가장 큰 상태로 정한다.
hmmlearn의 predict/predict_proba는 전체 수열을 보고 계산하므로(미래 관측 사용) 국면 결정에는 쓰지 않는다.
"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler

from src.regime import FEATURE_COLS, _split_train

N_INIT = 100
COVARIANCE_TYPE = "full"
N_ITER = 1000
TOL = 1e-4


def fit_hmm(features: pd.DataFrame, train_end: str, k: int = 4, n_init: int = N_INIT, seed: int = 0) -> dict:
    """학습 구간으로 스케일러와 HMM을 적합한다. 시드 seed..seed+n_init-1 중 학습 로그우도 최대 모델을 고른다."""
    train = _split_train(features, train_end).sort_values("date")
    scaler = StandardScaler().fit(train[FEATURE_COLS])
    x = scaler.transform(train[FEATURE_COLS])
    fits = []
    for s in range(seed, seed + n_init):
        m = GaussianHMM(n_components=k, covariance_type=COVARIANCE_TYPE, n_iter=N_ITER, tol=TOL, random_state=s)
        m.fit(x)
        # hmmlearn의 monitor_.converged는 최대 반복에 닿아도 True이므로, 최대 반복 전에 멈췄는지로 판단한다.
        fits.append({"seed": s, "loglik": float(m.score(x)), "converged": bool(m.monitor_.iter < N_ITER),
                     "n_iter": int(m.monitor_.iter), "model": m})
    best = max(fits, key=lambda f: f["loglik"])
    model = best["model"]
    means = scaler.inverse_transform(model.means_)
    order = np.argsort(means[:, FEATURE_COLS.index("vol_20")])
    return {"model": model, "scaler": scaler, "order": order, "k": k,
            "state_means": pd.DataFrame(means[order], columns=FEATURE_COLS),
            "seed": best["seed"], "loglik": best["loglik"], "converged": best["converged"], "n_iter": best["n_iter"],
            "inits": pd.DataFrame([{key: f[key] for key in ("seed", "loglik", "converged", "n_iter")} for f in fits]),
            "n_train": len(train)}


def filtered_proba(model: GaussianHMM, x: np.ndarray) -> np.ndarray:
    """forward 알고리즘. 행 t는 x_1..x_t만으로 계산한 P(s_t | x_1..x_t)이다."""
    k = model.n_components
    log_b = np.column_stack([multivariate_normal(model.means_[j], model.covars_[j]).logpdf(x) for j in range(k)])
    with np.errstate(divide="ignore"):
        log_a = np.log(model.transmat_)
        log_alpha = np.log(model.startprob_) + log_b[0]
    out = np.empty_like(log_b)
    out[0] = log_alpha - logsumexp(log_alpha)
    for t in range(1, len(x)):
        log_alpha = logsumexp(out[t - 1][:, None] + log_a, axis=0) + log_b[t]
        out[t] = log_alpha - logsumexp(log_alpha)
    return np.exp(out)


def classify(fit: dict, features: pd.DataFrame) -> pd.DataFrame:
    """고정된 모델로 전체 구간을 필터링해 date, regime, p0..p{k-1}(번호 재배열 후)을 반환한다."""
    f = features.copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").reset_index(drop=True)
    proba = filtered_proba(fit["model"], fit["scaler"].transform(f[FEATURE_COLS]))[:, fit["order"]]
    out = pd.DataFrame(proba, columns=[f"p{i}" for i in range(fit["k"])])
    out.insert(0, "regime", proba.argmax(axis=1))
    out.insert(0, "date", f["date"])
    return out


def fit_hmm_regimes(features: pd.DataFrame, train_end: str, k: int = 4, n_init: int = N_INIT, seed: int = 0) -> pd.DataFrame:
    """fit_regimes(K-Means)와 같은 형태로 date, regime(+필터링 확률)을 반환한다."""
    return classify(fit_hmm(features, train_end, k, n_init, seed), features)


def train_labels(fit: dict) -> dict:
    """학습된 상태 평균으로 붙인 라벨. {"0": "저변동 상승", ...}"""
    k = fit["k"]
    names = {2: ["저변동", "고변동"], 3: ["저변동", "중변동", "고변동"],
             4: ["저변동", "중저변동", "중고변동", "고변동"]}.get(k, [f"변동성{i}" for i in range(k)])
    return {str(i): f"{names[i]} {'상승' if row.ret_20 >= 0 else '하락'}"
            for i, row in fit["state_means"].iterrows()}
