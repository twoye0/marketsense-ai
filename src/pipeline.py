"""데이터 → 특징 → 국면 분류까지 한 번에 실행 (유빈).
사용: python -m src.pipeline            (네트워크로 KOSPI 수집)
      python -m src.pipeline --cached   (저장된 kospi_daily.csv 사용)"""
import argparse
import json

from config import FEATURES_CSV, REGIME_LABELS_JSON, REGIMES_CSV
from src.data_loader import check_quality, load_kospi, read_kospi
from src.features import make_features
from src.regime import fit_regimes, label_regimes, select_k


def main(train_end: str = "2007-12-31", k: int | None = None, cached: bool = False):
    df = read_kospi() if cached else load_kospi()
    df["date"] = df["date"].astype(str)
    print("품질 점검:", check_quality(df))

    feats = make_features(df)
    feats.to_csv(FEATURES_CSV, index=False)

    scores = select_k(feats, train_end)
    print("k 후보별 silhouette/inertia:", scores)
    if k is None:
        k = max(scores, key=lambda x: scores[x]["silhouette"])
    print("선택된 k =", k)

    reg = fit_regimes(feats, train_end, k)
    reg.to_csv(REGIMES_CSV, index=False)
    labels = label_regimes(feats, reg)
    with open(REGIME_LABELS_JSON, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print("국면 라벨:", labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", default="2007-12-31")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--cached", action="store_true")
    a = ap.parse_args()
    main(a.train_end, a.k, a.cached)
