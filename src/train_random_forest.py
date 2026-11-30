"""
Huấn luyện Random Forest cho bài toán Fake News Detection.

Dữ liệu train/val/test đều được common.load_split() tạo từ
WELFake_Dataset.csv trong data/external. Không đọc data/processed và
không nạp thêm split "external" riêng.

Chạy:
    python src/train_random_forest.py
    python src/train_random_forest.py --max-features 50000 --n-estimators 200
"""
from __future__ import annotations

import argparse
import time

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (
    MODELS_DIR,
    compute_metrics,
    confusion,
    load_split,
    print_metrics,
    save_metrics,
)

OUT_DIR = MODELS_DIR / "random_forest"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=15)
    ap.add_argument("--min-samples-leaf", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    # common.load_split tao va doc cac split tu WELFake external.
    train, val, test = (
        load_split(name) for name in ("train", "val", "test")
    )
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    # Chi fit TF-IDF tren train de tranh ro ri du lieu.
    vec = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    print("\nDang vector hoa van ban bang TF-IDF...")
    x_train = vec.fit_transform(train["text"])
    x_val = vec.transform(val["text"])
    x_test = vec.transform(test["text"])

    print(f"So features: {len(vec.get_feature_names_out()):,}")
    print(f"Train matrix: {x_train.shape}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, OUT_DIR / "tfidf.joblib")

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_features="sqrt",
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42,
        n_jobs=args.n_jobs,
    )

    print("\nDang huan luyen Random Forest...")
    start = time.time()
    clf.fit(x_train, train["label"])
    train_seconds = round(time.time() - start, 2)

    val_pred = clf.predict(x_val)
    test_pred = clf.predict(x_test)

    results = {
        "model": "Random Forest",
        "dataset": "WELFake external",
        "parameters": {
            "n_estimators": args.n_estimators,
            "max_features": "sqrt",
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "random_state": 42,
            "tfidf_max_features": args.max_features,
            "ngram_range": [1, 2],
            "min_df": 2,
            "n_jobs": args.n_jobs,
        },
        "train_seconds": train_seconds,
        "val": compute_metrics(val["label"], val_pred),
        "test": compute_metrics(test["label"], test_pred),
        "confusion_test": confusion(test["label"], test_pred),
    }

    print("\n=== RANDOM FOREST RESULTS ===")
    print(f"Thoi gian train: {train_seconds}s")
    print_metrics("val", results["val"])
    print_metrics("test", results["test"])
    print("\nConfusion Matrix (Test):")
    print(results["confusion_test"])

    joblib.dump(clf, OUT_DIR / "random_forest.joblib")
    save_metrics("random_forest", results)
    print(f"\nDa luu model vao {OUT_DIR}")


if __name__ == "__main__":
    main()
