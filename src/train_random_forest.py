"""
Train Random Forest for Fake News Detection.

Run:
    python src/train_random_forest.py
"""

from __future__ import annotations

import json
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
)

OUT_DIR = MODELS_DIR / "random_forest"


def main() -> None:
    # 1. Load dataset
    train, val, test = (
        load_split(name) for name in ("train", "val", "test")
    )

    print(f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")

    # 2. TF-IDF vectorization
    print("\nDang vector hoa van ban bang TF-IDF...")

    vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    x_train = vec.fit_transform(train["text"])
    x_val = vec.transform(val["text"])
    x_test = vec.transform(test["text"])

    print(f"So features: {len(vec.get_feature_names_out()):,}")
    print(f"Train matrix: {x_train.shape}")

    # 3. Create output folder
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Train Random Forest
    clf = RandomForestClassifier(
        n_estimators=10,
        max_features="sqrt",
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1,
    )

    print("\nDang huan luyen Random Forest...")
    start = time.time()

    clf.fit(x_train, train["label"])

    train_seconds = round(time.time() - start, 2)
    print(f"Thoi gian train: {train_seconds} giay")

    # 5. Evaluate
    val_pred = clf.predict(x_val)
    test_pred = clf.predict(x_test)

    results = {
        "model": "Random Forest",
        "parameters": {
            "n_estimators": 10,
            "max_features": "sqrt",
            "max_depth": 15,
            "min_samples_leaf": 3,
            "random_state": 42,
            "tfidf_max_features": 5000,
            "ngram_range": [1, 2],
            "min_df": 2,
            "n_jobs": 1,
        },
        "train_seconds": train_seconds,
        "val": compute_metrics(val["label"], val_pred),
        "test": compute_metrics(test["label"], test_pred),
        "confusion_test": confusion(test["label"], test_pred),
    }

    print("\n=== RANDOM FOREST RESULTS ===")
    print_metrics("Val", results["val"])
    print_metrics("Test", results["test"])
    print("\nConfusion Matrix (Test):")
    print(results["confusion_test"])

    # 6. Save model and vectorizer
    joblib.dump(clf, OUT_DIR / "random_forest.joblib")
    joblib.dump(vec, OUT_DIR / "tfidf.joblib")

    # 7. Save metrics separately
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDa luu model va ket qua tai: {OUT_DIR}")


if __name__ == "__main__":
    main()