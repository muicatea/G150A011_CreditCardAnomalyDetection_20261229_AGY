"""
信用卡詐欺偵測模型比較實驗
10 種模型 x 3 種採樣策略 (Original, SMOTE, ADASYN) = 30 組實驗

嚴格遵守防資料洩漏原則：
1. 先進行分層切分 (Stratified Split 80/20, random_state=42)
2. StandardScaler 只在 X_train 上 fit，再 transform X_train 與 X_test
3. SMOTE / ADASYN 只在標準化後的訓練集上 fit_resample，測試集完全不動
4. 每完成一組實驗立即寫入 results.csv（支援斷點續跑）
"""

from __future__ import annotations

import csv
import gc
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.2
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
RESULTS_PATH = BASE_DIR / "results.csv"

CSV_COLUMNS = [
    "Model",
    "Strategy",
    "PR-AUC",
    "ROC-AUC",
    "F1",
    "Precision",
    "Recall",
    "TP",
    "FP",
    "FN",
    "TN",
    "Train_Time_s",
    "Predict_Time_s",
    "Resample_Time_s",
    "Total_Time_s",
    "Train_Rows",
    "Train_Pos",
]


def build_models() -> dict[str, object]:
    """建立 10 種分類器實例（每次呼叫都會回傳全新未訓練模型）。"""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            algorithm="brute",
            n_jobs=-1,
        ),
        "NaiveBayes": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def load_done_keys(results_path: Path) -> set[tuple[str, str]]:
    """讀取已完成之 (Model, Strategy) 組合以支援續跑。"""
    if not results_path.exists():
        return set()
    df = pd.read_csv(results_path)
    if df.empty or not {"Model", "Strategy"}.issubset(df.columns):
        return set()
    return set(zip(df["Model"].astype(str), df["Strategy"].astype(str)))


def append_result_row(results_path: Path, row: dict) -> None:
    """立即附加一筆結果並 flush + fsync 到磁碟。"""
    file_exists = results_path.exists() and results_path.stat().st_size > 0
    with open(results_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def get_resampled_data(
    strategy: str, X_train_scaled: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """僅在標準化後的訓練集上進行採樣。"""
    t0 = time.perf_counter()
    if strategy == "Original":
        return X_train_scaled, y_train, 0.0
    elif strategy == "SMOTE":
        sampler = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
        return X_res, y_res, time.perf_counter() - t0
    elif strategy == "ADASYN":
        sampler = ADASYN(random_state=RANDOM_STATE)
        X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
        return X_res, y_res, time.perf_counter() - t0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def main() -> None:
    print(f"=== Loading dataset: {DATA_PATH} ===", flush=True)
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=np.int64)
    del df
    gc.collect()

    print(
        f"Dataset shape: {X.shape}, positives: {int(y.sum())} "
        f"({y.mean() * 100:.4f}%), negatives: {int((y == 0).sum())}",
        flush=True,
    )

    # 1. 先分層切分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    del X, y
    gc.collect()

    print(
        f"Train shape: {X_train.shape} (pos={int(y_train.sum())}), "
        f"Test shape: {X_test.shape} (pos={int(y_test.sum())})",
        flush=True,
    )

    # 2. 標準化只在訓練集上 fit
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    del X_train, X_test
    gc.collect()

    strategies = ["Original", "SMOTE", "ADASYN"]
    model_names = list(build_models().keys())
    total_runs = len(strategies) * len(model_names)

    done_keys = load_done_keys(RESULTS_PATH)
    print(f"Already completed: {len(done_keys)}/{total_runs}", flush=True)

    run_idx = 0
    for strategy in strategies:
        pending_models = [m for m in model_names if (m, strategy) not in done_keys]
        if not pending_models:
            run_idx += len(model_names)
            print(f"\n--- Skipping strategy {strategy} (all done) ---", flush=True)
            continue

        print(f"\n--- Strategy: {strategy} (resampling train set...) ---", flush=True)
        X_res, y_res, resample_time = get_resampled_data(
            strategy, X_train_scaled, y_train
        )
        train_rows = int(X_res.shape[0])
        train_pos = int(y_res.sum())
        print(
            f"Resampled train shape: {X_res.shape}, pos={train_pos}, "
            f"neg={train_rows - train_pos}, resample_time={resample_time:.2f}s",
            flush=True,
        )

        for model_name in model_names:
            run_idx += 1
            if (model_name, strategy) in done_keys:
                print(
                    f"[{run_idx:2d}/{total_runs}] SKIP {model_name} | {strategy}",
                    flush=True,
                )
                continue

            model = build_models()[model_name]
            print(
                f"[{run_idx:2d}/{total_runs}] START {model_name} | {strategy} ...",
                flush=True,
            )

            # 訓練
            t_train_start = time.perf_counter()
            model.fit(X_res, y_res)
            train_time = time.perf_counter() - t_train_start

            # 預測（機率與 0.5 閾值類別）
            t_pred_start = time.perf_counter()
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = (y_proba >= 0.5).astype(np.int64)
            predict_time = time.perf_counter() - t_pred_start

            # 評估指標
            pr_auc = float(average_precision_score(y_test, y_proba))
            roc_auc = float(roc_auc_score(y_test, y_proba))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            precision = float(precision_score(y_test, y_pred, zero_division=0))
            recall = float(recall_score(y_test, y_pred, zero_division=0))
            tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, y_pred).ravel())

            total_time = train_time + predict_time + resample_time

            row = {
                "Model": model_name,
                "Strategy": strategy,
                "PR-AUC": round(pr_auc, 6),
                "ROC-AUC": round(roc_auc, 6),
                "F1": round(f1, 6),
                "Precision": round(precision, 6),
                "Recall": round(recall, 6),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "Train_Time_s": round(train_time, 4),
                "Predict_Time_s": round(predict_time, 4),
                "Resample_Time_s": round(resample_time, 4),
                "Total_Time_s": round(total_time, 4),
                "Train_Rows": train_rows,
                "Train_Pos": train_pos,
            }
            append_result_row(RESULTS_PATH, row)
            done_keys.add((model_name, strategy))

            print(
                f"[{run_idx:2d}/{total_runs}] DONE {model_name:20s} | {strategy:8s} | "
                f"PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f} F1={f1:.4f} "
                f"P={precision:.4f} R={recall:.4f} "
                f"TP={tp} FP={fp} FN={fn} | "
                f"train={train_time:.2f}s pred={predict_time:.2f}s",
                flush=True,
            )

            del model, y_proba, y_pred
            gc.collect()

        if strategy != "Original":
            del X_res, y_res
            gc.collect()

    print("\n=== ALL 30 EXPERIMENTS COMPLETED ===", flush=True)
    final_df = pd.read_csv(RESULTS_PATH)
    final_df_sorted = final_df.sort_values("PR-AUC", ascending=False).reset_index(
        drop=True
    )
    print(f"Total rows in {RESULTS_PATH}: {len(final_df_sorted)}", flush=True)
    print("\nTop 10 by PR-AUC:")
    print(
        final_df_sorted[
            ["Model", "Strategy", "PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "TP", "FP", "FN", "Train_Time_s"]
        ]
        .head(10)
        .to_string(index=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
