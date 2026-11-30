"""Duong dan, nap WELFake external va tinh metric dung chung cho cac script."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from text_utils import build_input

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"  # Giu lai de code cu khong loi import.
EXTERNAL_DIR = ROOT / "data" / "external"
EXTERNAL_FILE = EXTERNAL_DIR / "WELFake_Dataset.csv"
EXTERNAL_SPLITS_DIR = EXTERNAL_DIR / "splits"
MODELS_DIR = ROOT / "models"
METRICS_FILE = MODELS_DIR / "metrics.json"
LABEL_NAMES = {0: "REAL", 1: "FAKE"}

_SPLIT_SEED = 42
_MIN_BODY_WORDS = 30


def _build_external_splits() -> None:
    """Lam sach WELFake va tao train/val/test theo ty le 70/15/15."""
    if not EXTERNAL_FILE.exists():
        raise SystemExit(
            f"Khong thay {EXTERNAL_FILE}\n"
            "Hay dat WELFake_Dataset.csv vao data/external/."
        )

    print(f"Dang doc du lieu external: {EXTERNAL_FILE}")
    df = pd.read_csv(
        EXTERNAL_FILE,
        usecols=lambda column: column in {"title", "text", "label"},
        low_memory=False,
    )

    required = {"title", "text", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"WELFake thieu cot: {sorted(missing)}")

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.loc[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    # WELFake va du an cung dung: 0=REAL, 1=FAKE.
    df["body_words"] = df["text"].str.split().str.len().fillna(0).astype(int)
    df = df.loc[df["body_words"] >= _MIN_BODY_WORDS].copy()
    df["content"] = [
        build_input(title, body)
        for title, body in zip(df["title"], df["text"])
    ]
    df = df.loc[df["content"].ne("")].copy()

    # Loai mau trung va mau trung noi dung nhung mau thuan nhan truoc khi chia.
    df["key"] = df["content"].str[:300]
    label_counts = df.groupby("key")["label"].nunique()
    conflict_keys = label_counts[label_counts > 1].index
    df = df.loc[~df["key"].isin(conflict_keys)].copy()
    df = df.drop_duplicates("key").reset_index(drop=True)

    if df.empty or df["label"].nunique() < 2:
        raise SystemExit("WELFake khong du hai lop sau khi lam sach.")

    train, temp = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=_SPLIT_SEED,
    )
    val, test = train_test_split(
        temp,
        test_size=0.50,
        stratify=temp["label"],
        random_state=_SPLIT_SEED,
    )

    EXTERNAL_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "source": str(EXTERNAL_FILE),
        "seed": _SPLIT_SEED,
        "min_body_words": _MIN_BODY_WORDS,
        "usable_rows": int(len(df)),
        "usable_real": int((df["label"] == 0).sum()),
        "usable_fake": int((df["label"] == 1).sum()),
    }

    for name, part in (("train", train), ("val", val), ("test", test)):
        out = part[["content", "label"]].rename(columns={"content": "text"})
        out.to_csv(
            EXTERNAL_SPLITS_DIR / f"{name}.csv",
            index=False,
            encoding="utf-8",
        )
        stats[f"{name}_rows"] = int(len(out))
        stats[f"{name}_real"] = int((out["label"] == 0).sum())
        stats[f"{name}_fake"] = int((out["label"] == 1).sum())

    (EXTERNAL_SPLITS_DIR / "split_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Da tao WELFake splits tai: {EXTERNAL_SPLITS_DIR}")


def load_split(name: str) -> pd.DataFrame:
    """Nap train/val/test tu data/external/splits, khong doc data/processed."""
    if name not in {"train", "val", "test"}:
        raise ValueError("name phai la 'train', 'val' hoac 'test'")

    path = EXTERNAL_SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        _build_external_splits()

    df = pd.read_csv(path)
    required = {"text", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"{path} thieu cot: {sorted(missing)}")

    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not df["label"].isin([0, 1]).all():
        raise SystemExit(f"{path} co label ngoai 0/1")
    return df


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }


def confusion(y_true, y_pred) -> list:
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def print_metrics(title: str, m: dict) -> None:
    print(
        f"  {title:<10} acc={m['accuracy']:.4f}  "
        f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
        f"f1={m['f1']:.4f}"
    )


def save_metrics(model_key: str, results: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    if METRICS_FILE.exists():
        try:
            data = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data[model_key] = results
    METRICS_FILE.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
