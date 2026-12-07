"""K-Means 시장 국면 분류 (유빈)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import K_RANGE

FEATURE_COLS = ["ret_20", "vol_20", "dd_60"]


def _split_train(features: pd.DataFrame, train_end: str) -> pd.DataFrame:
    f = features.copy()
    f["date"] = pd.to_datetime(f["date"])
    train = f[f["date"] <= pd.Timestamp(train_end)]
    if len(train) < 100:
        raise ValueError(f"train_end={train_end} 이전 데이터가 너무 적습니다 ({len(train)}행).")
    return train


def select_k(features: pd.DataFrame, train_end: str, k_range=K_RANGE) -> dict:
    """k_range 범위(양끝 포함)에서 학습 구간 silhouette과 inertia를 계산한다. (elbow/silhouette 용)"""
    train = _split_train(features, train_end)
    X = StandardScaler().fit_transform(train[FEATURE_COLS])
    res = {}
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        res[k] = {"silhouette": float(silhouette_score(X, km.labels_)), "inertia": float(km.inertia_)}
    return res


def fit_regimes(features: pd.DataFrame, train_end: str, k: int) -> pd.DataFrame:
    """train_end 이전(포함) 데이터로만 스케일러+K-Means를 학습하고,
    전체 구간에 regime 컬럼을 붙여 반환한다 (look-ahead 방지).
    군집 번호는 학습 구간 군집 중심의 변동성(vol_20) 오름차순으로 재배열한다.
    (0 = 가장 저변동, k-1 = 가장 고변동 → 재학습해도 번호의 의미가 유지됨)"""
    train = _split_train(features, train_end)
    scaler = StandardScaler().fit(train[FEATURE_COLS])
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(scaler.transform(train[FEATURE_COLS]))

    centers = scaler.inverse_transform(km.cluster_centers_)
    order = np.argsort(centers[:, FEATURE_COLS.index("vol_20")])
    remap = {int(old): new for new, old in enumerate(order)}

    f = features.copy()
    f["date"] = pd.to_datetime(f["date"])
    raw_labels = km.predict(scaler.transform(f[FEATURE_COLS]))
    return pd.DataFrame({"date": f["date"], "regime": [remap[int(x)] for x in raw_labels]})


def label_regimes(features: pd.DataFrame, regimes: pd.DataFrame) -> dict:
    """국면별 평균 수익률·변동성으로 사후 라벨링. {"0": "저변동 상승", ...}
    변동성 순서(저/중/고)와 평균 20일 수익률 부호(상승/하락)를 조합한다."""
    m = features.merge(regimes, on="date")
    stat = m.groupby("regime")[FEATURE_COLS].mean().sort_index()
    k = len(stat)
    names = {2: ["저변동", "고변동"], 3: ["저변동", "중변동", "고변동"],
             4: ["저변동", "중저변동", "중고변동", "고변동"]}.get(k, [f"변동성{i}" for i in range(k)])
    labels = {}
    for i, (reg, row) in enumerate(stat.iterrows()):
        trend = "상승" if row["ret_20"] >= 0 else "하락"
        labels[str(int(reg))] = f"{names[i]} {trend}"
    return labels


def regime_summary(features: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
    """RQ1 검증용: 국면별 일수와 특징 평균/표준편차 요약표."""
    m = features.merge(regimes, on="date")
    g = m.groupby("regime")[FEATURE_COLS]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    s.insert(0, "n_days", m.groupby("regime").size())
    return s
