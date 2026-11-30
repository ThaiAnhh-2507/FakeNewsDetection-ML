"""
Huấn luyện Random Forest cho bài toán Fake News Detection.

Dùng cùng cơ chế đọc dữ liệu với train_baseline.py thông qua common.load_split.
Các tập bắt buộc: train, val, test.
Tập external là tùy chọn: nếu tồn tại sẽ được đánh giá, nếu không có thì bỏ qua.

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


def load_optional_external():
    """Đọc tập external nếu common.load_split('external') tìm thấy dữ liệu."""
    try:
        external = load_split("external")
    except (FileNotFoundError, OSError):
        print("External: không tìm thấy, bỏ qua đánh giá external.")
        return None

    if external is None or len(external) == 0:
        print("External: tập dữ liệu rỗng, bỏ qua.")
        return None

    required_columns = {"text", "label"}
    missing = required_columns.difference(external.columns)
    if missing:
        print(
            "External: thiếu cột " + ", ".join(sorted(missing)) + ", bỏ qua."
        )
        return None

    print(f"External {len(external):,}")
    return external


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=15)
    ap.add_argument("--min-samples-leaf", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    # Đọc giống train_baseline.py: common.load_split chịu trách nhiệm chọn đúng file.
    train, val, test = (load_split(name) for name in ("train", "val", "test"))
    external = load_optional_external()

    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    # Chỉ fit TF-IDF trên train để tránh rò rỉ dữ liệu.
    vec = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    print("\nĐang vector hóa văn bản bằng TF-IDF...")
    x_train = vec.fit_transform(train["text"])
    x_val = vec.transform(val["text"])
    x_test = vec.transform(test["text"])
    x_external = vec.transform(external["text"]) if external is not None else None

    print(f"Số features: {len(vec.get_feature_names_out()):,}")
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

    print("\nĐang huấn luyện Random Forest...")
    start = time.time()
    clf.fit(x_train, train["label"])
    train_seconds = round(time.time() - start, 2)

    val_pred = clf.predict(x_val)
    test_pred = clf.predict(x_test)

    results = {
        "model": "Random Forest",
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

    if external is not None and x_external is not None:
        external_pred = clf.predict(x_external)
        results["external"] = compute_metrics(external["label"], external_pred)
        results["confusion_external"] = confusion(
            external["label"], external_pred
        )

    print("\n=== RANDOM FOREST RESULTS ===")
    print(f"Thời gian train: {train_seconds}s")
    print_metrics("val", results["val"])
    print_metrics("test", results["test"])
    print("\nConfusion Matrix (Test):")
    print(results["confusion_test"])

    if "external" in results:
        print_metrics("external", results["external"])
        print("\nConfusion Matrix (External):")
        print(results["confusion_external"])

    joblib.dump(clf, OUT_DIR / "random_forest.joblib")
    save_metrics("random_forest", results)
    print(f"\nĐã lưu model vào {OUT_DIR}")


if __name__ == "__main__":
    main()
