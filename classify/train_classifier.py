#!/usr/bin/env python3
"""
train_classifier.py
Trains a model-fingerprinting classifier on features/dataset.csv and reports
accuracy / macro-F1. Built for ablation studies: you can restrict the
feature columns used (by group prefix), restrict to one temperature or one
turn-count, or sweep across all of them and print a comparison table.

Feature groups (see features/pcap_to_features.py):
    size    packet-size statistics
    timing  inter-arrival-time statistics
    burst   burst-structure statistics
    dir     direction / volume-ratio statistics
    all     every group above

Examples:
    # single run: all features, all temperatures, all turn counts
    python3 train_classifier.py

    # only timing features
    python3 train_classifier.py --feature-groups timing

    # only size+burst features, single-turn sessions only
    python3 train_classifier.py --feature-groups size,burst --turns 1

    # accuracy vs. temperature table
    python3 train_classifier.py --sweep-temperature

    # accuracy vs. feature-group table
    python3 train_classifier.py --sweep-features

    # accuracy vs. single-turn vs. multi-turn
    python3 train_classifier.py --sweep-turns
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_CSV = ROOT_DIR / "features" / "dataset.csv"

LABEL_COLS = {"model", "category", "session_idx", "n_turns", "temperature", "repeat", "filename"}
FEATURE_GROUPS = ["size", "timing", "burst", "dir"]

RANDOM_STATE = 42


def feature_columns(df: pd.DataFrame, groups: list) -> list:
    cols = []
    for col in df.columns:
        if col in LABEL_COLS or col.startswith("meta_"):
            continue
        prefix = col.split("_")[0]
        if prefix in groups:
            cols.append(col)
    return cols


def train_eval(df: pd.DataFrame, groups: list, test_size: float = 0.3) -> dict:
    cols = feature_columns(df, groups)
    if not cols:
        raise ValueError(f"No feature columns matched groups={groups}")

    X = df[cols].to_numpy(dtype=np.float64)
    y_raw = df["model"].to_numpy()

    n_classes = len(np.unique(y_raw))
    if n_classes < 2:
        raise ValueError("Need at least 2 distinct models in the data to train a classifier")

    counts = pd.Series(y_raw).value_counts()
    n = len(df)
    n_test = round(n * test_size)
    n_train = n - n_test
    # A stratified split needs at least one sample of every class on both
    # sides, and scikit-learn additionally requires n_test/n_train >= n_classes.
    min_needed_per_class = max(2, int(np.ceil(1 / min(test_size, 1 - test_size))))
    thin = counts[counts < min_needed_per_class]
    if not thin.empty or n_test < n_classes or n_train < n_classes:
        raise ValueError(
            f"Not enough sessions for a stratified train/test split at "
            f"test_size={test_size} ({n} sessions total, counts={counts.to_dict()}). "
            f"Collect more repeats with collector/main.py for these models "
            f"(roughly >={min_needed_per_class} sessions per model), or pass a "
            f"different --test-size."
        )

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # MLPClassifier's early_stopping carves its own validation split out of
    # the training set (10% by default); on very small datasets that split
    # can end up with fewer samples than classes and crash. Only enable it
    # once there's enough training data for that internal split to be safe.
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=500,
        random_state=RANDOM_STATE,
        early_stopping=len(X_train) >= 50,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return {
        "n_features": len(cols),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
    }


def load_dataset(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"Dataset not found: {path}\nRun features/build_dataset.py first.")
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET_CSV))
    ap.add_argument("--feature-groups", default="all",
                     help="Comma-separated: size,timing,burst,dir or 'all'")
    ap.add_argument("--temperature", default="all", help="Filter to one temperature, or 'all'")
    ap.add_argument("--turns", default="all", help="Filter to one n_turns value, or 'all'")
    ap.add_argument("--sweep-temperature", action="store_true")
    ap.add_argument("--sweep-features", action="store_true")
    ap.add_argument("--sweep-turns", action="store_true")
    ap.add_argument("--test-size", type=float, default=0.3,
                     help="Fraction held out for testing (lower this for small datasets)")
    args = ap.parse_args()

    df = load_dataset(args.dataset)

    if args.temperature != "all":
        df = df[df["temperature"] == float(args.temperature)]
    if args.turns != "all":
        df = df[df["n_turns"] == int(args.turns)]

    groups = FEATURE_GROUPS if args.feature_groups == "all" else args.feature_groups.split(",")

    if args.sweep_temperature:
        print(f"{'temperature':>12} {'n':>6} {'accuracy':>10} {'macro_f1':>10}")
        for temp in sorted(df["temperature"].unique()):
            sub = df[df["temperature"] == temp]
            try:
                r = train_eval(sub, groups, args.test_size)
                print(f"{temp:>12} {len(sub):>6} {r['accuracy']:>10.3f} {r['macro_f1']:>10.3f}")
            except ValueError as e:
                print(f"{temp:>12} {len(sub):>6}   (skipped: {e})")
        return

    if args.sweep_turns:
        print(f"{'n_turns':>10} {'n':>6} {'accuracy':>10} {'macro_f1':>10}")
        for n_turns in sorted(df["n_turns"].unique()):
            sub = df[df["n_turns"] == n_turns]
            try:
                r = train_eval(sub, groups, args.test_size)
                print(f"{n_turns:>10} {len(sub):>6} {r['accuracy']:>10.3f} {r['macro_f1']:>10.3f}")
            except ValueError as e:
                print(f"{n_turns:>10} {len(sub):>6}   (skipped: {e})")
        return

    if args.sweep_features:
        combos = {
            "size": ["size"],
            "timing": ["timing"],
            "burst": ["burst"],
            "dir": ["dir"],
            "size+timing": ["size", "timing"],
            "size+timing+dir": ["size", "timing", "dir"],
            "all": FEATURE_GROUPS,
        }
        print(f"{'feature_set':>20} {'n_features':>12} {'accuracy':>10} {'macro_f1':>10}")
        for name, grp in combos.items():
            try:
                r = train_eval(df, grp, args.test_size)
                print(f"{name:>20} {r['n_features']:>12} {r['accuracy']:>10.3f} {r['macro_f1']:>10.3f}")
            except ValueError as e:
                print(f"{name:>20}   (skipped: {e})")
        return

    result = train_eval(df, groups, args.test_size)
    print(f"Feature groups : {groups}")
    print(f"Features used  : {result['n_features']}")
    print(f"Train / Test   : {result['n_train']} / {result['n_test']}")
    print(f"Accuracy       : {result['accuracy']:.3f}")
    print(f"Macro F1       : {result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
