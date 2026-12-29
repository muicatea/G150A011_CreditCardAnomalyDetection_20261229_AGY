"""
針對 results.csv 中 PR-AUC 前 3 名之 (Model, Strategy) 組合，進行降維實驗：
1. 實驗 A（完整資料集 80/20 分層切分，227,845 train / 56,962 test）：
   - 基準 (30D 原始標準化特徵)
   - PCA (n_components = 2, 5, 10, 15, 20)，僅在訓練集 fit
   - UMAP (n_components = 2, 10)，於訓練集分層抽樣 (30,000 筆含全部詐欺) fit 後 transform 全量 train/test
   （註：SMOTE/ADASYN 亦僅於降維後的訓練集執行，避免資料洩漏）
2. 實驗 B（t-SNE 同基準抽樣 2D 公平比較）：
   - 因 sklearn TSNE 無 transform()，抽樣 10,000 筆（全部 492 筆詐欺 + 隨機 9,508 筆正常，
     再做 80/20 分層切分 -> 8,000 train / 2,000 test，測試集含 98 筆詐欺）
   - 同場比較 Raw 30D vs PCA(2D) vs UMAP(2D) vs t-SNE(2D) 於前 3 名模型之表現
   - 同時計算 2D 投影的 Silhouette Score（類別分離度）與 Trustworthiness（局部鄰域保留度）
3. 產生視覺化圖表至 figures/ 與數值結果 JSON/CSV 至 dr_results/。
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import build_models

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
RESULTS_PATH = BASE_DIR / "results.csv"
FIG_DIR = BASE_DIR / "figures"
OUT_DIR = BASE_DIR / "dr_results"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


def resample_train(
    strategy: str, X_tr: np.ndarray, y_tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if strategy == "Original":
        return X_tr, y_tr
    elif strategy == "SMOTE":
        return SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    elif strategy == "ADASYN":
        try:
            return ADASYN(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
        except ValueError:
            # 極少數情況下若低維度鄰居無異類樣本，改用 SMOTE 並於日誌標記
            print("    [WARN] ADASYN failed in low dim; falling back to SMOTE", flush=True)
            return SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    raise ValueError(strategy)


def eval_model_combo(
    model_name: str,
    strategy: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    X_res, y_res = resample_train(strategy, X_tr, y_tr)
    resample_t = time.perf_counter() - t0

    model = build_models()[model_name]
    t1 = time.perf_counter()
    model.fit(X_res, y_res)
    train_t = time.perf_counter() - t1

    t2 = time.perf_counter()
    y_proba = model.predict_proba(X_te)[:, 1]
    y_pred = (y_proba >= 0.5).astype(np.int64)
    pred_t = time.perf_counter() - t2

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_te, y_pred).ravel())
    return {
        "PR-AUC": round(float(average_precision_score(y_te, y_proba)), 6),
        "ROC-AUC": round(float(roc_auc_score(y_te, y_proba)), 6),
        "F1": round(float(f1_score(y_te, y_pred, zero_division=0)), 6),
        "Precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 6),
        "Recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 6),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Resample_Time_s": round(resample_t, 3),
        "Train_Time_s": round(train_t, 3),
        "Predict_Time_s": round(pred_t, 3),
    }


def make_model_comparison_plots(res_df: pd.DataFrame) -> None:
    # PR-AUC Heatmap (10 models x 3 strategies)
    pivot = res_df.pivot(index="Model", columns="Strategy", values="PR-AUC")
    pivot = pivot[["Original", "SMOTE", "ADASYN"]]
    pivot["Mean"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("Mean", ascending=False).drop(columns=["Mean"])

    plt.figure(figsize=(8.5, 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "PR-AUC (Average Precision)"},
    )
    plt.title("Credit Card Fraud Detection: PR-AUC across 10 Models x 3 Strategies")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_prauc.png", dpi=150)
    plt.close()


def main() -> None:
    print("=== Loading results.csv to identify Top 3 by PR-AUC ===", flush=True)
    res_df = pd.read_csv(RESULTS_PATH)
    make_model_comparison_plots(res_df)

    top3_df = res_df.sort_values("PR-AUC", ascending=False).head(3).reset_index(drop=True)
    top3 = [(row["Model"], row["Strategy"]) for _, row in top3_df.iterrows()]
    print("Top 3 combinations:", top3, flush=True)

    # Load full dataset
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=np.int64)
    del df
    gc.collect()

    # Exact same stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    del X_train, X_test
    gc.collect()

    # ------------------------------------------------------------------
    # Full PCA variance profile
    # ------------------------------------------------------------------
    print("\n=== Fitting full PCA on X_train_scaled for explained variance ===", flush=True)
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train_s)
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    k_90 = int(np.searchsorted(cum_evr, 0.90) + 1)
    k_95 = int(np.searchsorted(cum_evr, 0.95) + 1)
    k_99 = int(np.searchsorted(cum_evr, 0.99) + 1)
    print(f"Components for 90%={k_90}, 95%={k_95}, 99%={k_99}", flush=True)

    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(1, len(evr) + 1)
    ax1.bar(xs, evr * 100, alpha=0.65, color="#4C78A8", label="Individual Variance (%)")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual Explained Variance (%)", color="#4C78A8")
    ax2 = ax1.twinx()
    ax2.plot(xs, cum_evr * 100, color="#E45756", marker="o", markersize=4, label="Cumulative Variance (%)")
    ax2.axhline(95, color="gray", linestyle="--", linewidth=1, label=f"95% threshold (k={k_95})")
    ax2.set_ylabel("Cumulative Explained Variance (%)", color="#E45756")
    ax2.set_ylim(0, 105)
    ax1.set_title("PCA Explained Variance Ratio (Fit on Train Set)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_explained_variance.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # Experiment A: Full Dataset (Baseline 30D + PCA + UMAP)
    # ------------------------------------------------------------------
    print("\n=== Experiment A: Full Dataset PCA & UMAP ===", flush=True)
    full_records = []

    # Baseline 30D rows from results.csv
    for _, r in top3_df.iterrows():
        full_records.append(
            {
                "Model": r["Model"],
                "Strategy": r["Strategy"],
                "Method": "Baseline",
                "n_components": 30,
                "DR_Fit_Time_s": 0.0,
                "PR-AUC": r["PR-AUC"],
                "ROC-AUC": r["ROC-AUC"],
                "F1": r["F1"],
                "Precision": r["Precision"],
                "Recall": r["Recall"],
                "TP": int(r["TP"]),
                "FP": int(r["FP"]),
                "FN": int(r["FN"]),
                "TN": int(r["TN"]),
                "Resample_Time_s": r["Resample_Time_s"],
                "Train_Time_s": r["Train_Time_s"],
                "Predict_Time_s": r["Predict_Time_s"],
                "Explained_Var": 1.0,
            }
        )

    # PCA for k = 2, 5, 10, 15, 20
    pca_ks = [2, 5, 10, 15, 20]
    for k in pca_ks:
        t0 = time.perf_counter()
        pca = PCA(n_components=k, random_state=RANDOM_STATE)
        X_tr_p = pca.fit_transform(X_train_s)
        X_te_p = pca.transform(X_test_s)
        dr_t = time.perf_counter() - t0
        exp_var = float(pca.explained_variance_ratio_.sum())
        print(f"\n[PCA k={k}] fit+transform={dr_t:.2f}s, explained_var={exp_var:.4f}", flush=True)

        for model_name, strategy in top3:
            metrics = eval_model_combo(model_name, strategy, X_tr_p, y_train, X_te_p, y_test)
            rec = {
                "Model": model_name,
                "Strategy": strategy,
                "Method": "PCA",
                "n_components": k,
                "DR_Fit_Time_s": round(dr_t, 3),
                "Explained_Var": round(exp_var, 4),
                **metrics,
            }
            full_records.append(rec)
            print(
                f"  PCA({k:2d}) {model_name} | {strategy}: "
                f"PR-AUC={rec['PR-AUC']:.4f} ROC-AUC={rec['ROC-AUC']:.4f} "
                f"F1={rec['F1']:.4f} TP={rec['TP']} FP={rec['FP']} FN={rec['FN']}",
                flush=True,
            )
        del X_tr_p, X_te_p
        gc.collect()

    # UMAP (fit on 30,000 train subsample keeping ALL 394 train frauds, transform full train & test)
    rng = np.random.default_rng(RANDOM_STATE)
    fraud_tr_idx = np.where(y_train == 1)[0]
    norm_tr_idx = np.where(y_train == 0)[0]
    norm_sub_idx = rng.choice(norm_tr_idx, size=30000 - len(fraud_tr_idx), replace=False)
    umap_fit_idx = np.concatenate([fraud_tr_idx, norm_sub_idx])
    rng.shuffle(umap_fit_idx)
    X_umap_fit = X_train_s[umap_fit_idx]

    umap_ks = [2, 10]
    for k in umap_ks:
        t0 = time.perf_counter()
        reducer = umap.UMAP(
            n_components=k,
            n_neighbors=15,
            min_dist=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        reducer.fit(X_umap_fit)
        fit_t = time.perf_counter() - t0
        t1 = time.perf_counter()
        X_tr_u = reducer.transform(X_train_s)
        X_te_u = reducer.transform(X_test_s)
        trans_t = time.perf_counter() - t1
        dr_t = fit_t + trans_t
        print(
            f"\n[UMAP k={k}] fit(30k)={fit_t:.2f}s transform(full)={trans_t:.2f}s",
            flush=True,
        )

        for model_name, strategy in top3:
            metrics = eval_model_combo(model_name, strategy, X_tr_u, y_train, X_te_u, y_test)
            rec = {
                "Model": model_name,
                "Strategy": strategy,
                "Method": "UMAP",
                "n_components": k,
                "DR_Fit_Time_s": round(dr_t, 3),
                "Explained_Var": None,
                **metrics,
            }
            full_records.append(rec)
            print(
                f"  UMAP({k:2d}) {model_name} | {strategy}: "
                f"PR-AUC={rec['PR-AUC']:.4f} ROC-AUC={rec['ROC-AUC']:.4f} "
                f"F1={rec['F1']:.4f} TP={rec['TP']} FP={rec['FP']} FN={rec['FN']}",
                flush=True,
            )
        del X_tr_u, X_te_u, reducer
        gc.collect()

    full_df = pd.DataFrame(full_records)
    full_df.to_csv(OUT_DIR / "full_dr_comparison.csv", index=False, encoding="utf-8")

    # Plot PCA k vs PR-AUC
    plt.figure(figsize=(9, 5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, (model_name, strategy) in enumerate(top3):
        sub_pca = full_df[
            (full_df["Model"] == model_name)
            & (full_df["Strategy"] == strategy)
            & (full_df["Method"] == "PCA")
        ].sort_values("n_components")
        base_val = full_df[
            (full_df["Model"] == model_name)
            & (full_df["Strategy"] == strategy)
            & (full_df["Method"] == "Baseline")
        ]["PR-AUC"].iloc[0]
        label = f"{model_name} ({strategy})"
        plt.plot(
            sub_pca["n_components"],
            sub_pca["PR-AUC"],
            marker="o",
            linewidth=2,
            color=palette[idx],
            label=f"{label} - PCA",
        )
        plt.axhline(
            base_val,
            color=palette[idx],
            linestyle="--",
            alpha=0.65,
            label=f"{label} - 30D Baseline ({base_val:.4f})",
        )
    plt.xticks(pca_ks)
    plt.xlabel("Number of PCA Components (k)")
    plt.ylabel("Test PR-AUC")
    plt.title("Top 3 Models: Test PR-AUC vs PCA Dimensions (Full Dataset)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "dr_pca_k_prauc.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # Experiment B: Matched Subsample 2D Comparison (PCA vs UMAP vs t-SNE)
    # ------------------------------------------------------------------
    print("\n=== Experiment B: Matched 10,000-row Subsample (PCA vs UMAP vs t-SNE) ===", flush=True)
    fraud_all = np.where(y == 1)[0]
    norm_all = np.where(y == 0)[0]
    norm_sample = rng.choice(norm_all, size=10000 - len(fraud_all), replace=False)
    sub_idx = np.concatenate([fraud_all, norm_sample])
    rng.shuffle(sub_idx)
    X_sub = X[sub_idx]
    y_sub = y[sub_idx]

    # Standardize on subsample train split for downstream comparison; for t-SNE joint 2D
    # embedding (since TSNE has no .transform()), note explicitly in markdown that the 2D
    # embedding is computed transductively on the 10k standardized sample (standard for t-SNE).
    tr_pos_idx, te_pos_idx = train_test_split(
        np.arange(len(y_sub)), test_size=0.2, stratify=y_sub, random_state=RANDOM_STATE
    )
    sub_scaler = StandardScaler()
    X_sub_tr_s = sub_scaler.fit_transform(X_sub[tr_pos_idx])
    X_sub_te_s = sub_scaler.transform(X_sub[te_pos_idx])
    y_sub_tr = y_sub[tr_pos_idx]
    y_sub_te = y_sub[te_pos_idx]

    X_sub_all_s = np.empty_like(X_sub)
    X_sub_all_s[tr_pos_idx] = X_sub_tr_s
    X_sub_all_s[te_pos_idx] = X_sub_te_s

    print(
        f"Subsample: total={len(y_sub)} (fraud={int(y_sub.sum())}), "
        f"train={len(y_sub_tr)} (fraud={int(y_sub_tr.sum())}), "
        f"test={len(y_sub_te)} (fraud={int(y_sub_te.sum())})",
        flush=True,
    )

    # Fit PCA(2), UMAP(2), t-SNE(2)
    embeddings_all: dict[str, np.ndarray] = {}
    embeddings_tr: dict[str, np.ndarray] = {}
    embeddings_te: dict[str, np.ndarray] = {}
    dr_times: dict[str, float] = {}
    quality_rows = []

    # 1. PCA 2D (inductive: fit on train only)
    t0 = time.perf_counter()
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    Z_tr_pca = pca2.fit_transform(X_sub_tr_s)
    Z_te_pca = pca2.transform(X_sub_te_s)
    dr_times["PCA"] = time.perf_counter() - t0
    Z_all_pca = np.empty((len(y_sub), 2))
    Z_all_pca[tr_pos_idx] = Z_tr_pca
    Z_all_pca[te_pos_idx] = Z_te_pca
    embeddings_all["PCA"] = Z_all_pca
    embeddings_tr["PCA"] = Z_tr_pca
    embeddings_te["PCA"] = Z_te_pca

    # 2. UMAP 2D (inductive: fit on train only)
    t0 = time.perf_counter()
    umap2 = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    Z_tr_umap = umap2.fit_transform(X_sub_tr_s)
    Z_te_umap = umap2.transform(X_sub_te_s)
    dr_times["UMAP"] = time.perf_counter() - t0
    Z_all_umap = np.empty((len(y_sub), 2))
    Z_all_umap[tr_pos_idx] = Z_tr_umap
    Z_all_umap[te_pos_idx] = Z_te_umap
    embeddings_all["UMAP"] = Z_all_umap
    embeddings_tr["UMAP"] = Z_tr_umap
    embeddings_te["UMAP"] = Z_te_umap

    # 3. t-SNE 2D (transductive: no .transform() in sklearn)
    t0 = time.perf_counter()
    tsne2 = TSNE(
        n_components=2,
        perplexity=30,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    Z_all_tsne = tsne2.fit_transform(X_sub_all_s)
    dr_times["t-SNE"] = time.perf_counter() - t0
    embeddings_all["t-SNE"] = Z_all_tsne
    embeddings_tr["t-SNE"] = Z_all_tsne[tr_pos_idx]
    embeddings_te["t-SNE"] = Z_all_tsne[te_pos_idx]

    # Geometry quality metrics on subsample (silhouette + trustworthiness on 3,000 subset for speed)
    tw_idx = rng.choice(len(y_sub), size=3000, replace=False)
    for name in ["PCA", "UMAP", "t-SNE"]:
        Z = embeddings_all[name]
        sil = float(silhouette_score(Z, y_sub))
        tw = float(trustworthiness(X_sub_all_s[tw_idx], Z[tw_idx], n_neighbors=15))
        # Fraud centroid distance / overall spread
        c0 = Z[y_sub == 0].mean(axis=0)
        c1 = Z[y_sub == 1].mean(axis=0)
        std_all = Z.std(axis=0).mean()
        norm_sep = float(np.linalg.norm(c1 - c0) / (std_all + 1e-12))
        q = {
            "Method": name,
            "Fit_Time_s": round(dr_times[name], 3),
            "Silhouette_Class": round(sil, 4),
            "Trustworthiness_15": round(tw, 4),
            "Normalized_Centroid_Dist": round(norm_sep, 4),
        }
        quality_rows.append(q)
        print(f"  Quality [{name:5s}]: {q}", flush=True)

    quality_df = pd.DataFrame(quality_rows)
    quality_df.to_csv(OUT_DIR / "subsample_2d_quality.csv", index=False, encoding="utf-8")

    # Side-by-side 2D scatter plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ax, name in zip(axes, ["PCA", "UMAP", "t-SNE"]):
        Z = embeddings_all[name]
        normal_mask = y_sub == 0
        fraud_mask = y_sub == 1
        ax.scatter(
            Z[normal_mask, 0],
            Z[normal_mask, 1],
            s=4,
            alpha=0.28,
            color="#4C78A8",
            label="Normal (n=9,508)",
            rasterized=True,
        )
        ax.scatter(
            Z[fraud_mask, 0],
            Z[fraud_mask, 1],
            s=14,
            alpha=0.85,
            color="#E45756",
            edgecolor="white",
            linewidth=0.25,
            label="Fraud (n=492)",
            rasterized=True,
        )
        qrow = quality_df[quality_df["Method"] == name].iloc[0]
        ax.set_title(
            f"{name} (2D) — {qrow['Fit_Time_s']:.1f}s\n"
            f"Trustworthiness={qrow['Trustworthiness_15']:.3f} | "
            f"Silhouette={qrow['Silhouette_Class']:.3f}",
            fontsize=10.5,
        )
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend(loc="best", fontsize=8, markerscale=1.6)
        ax.grid(alpha=0.2)
    plt.suptitle(
        "2D Dimensionality Reduction Comparison (10,000-row Subsample: 492 Fraud + 9,508 Normal)",
        fontsize=12.5,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "dr_2d_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Downstream Top 3 evaluation on matched 10k subsample (Raw 30D vs PCA 2D vs UMAP 2D vs t-SNE 2D)
    sub_records = []
    feature_sets = [
        ("Baseline_30D", 30, X_sub_tr_s, X_sub_te_s, 0.0),
        ("PCA", 2, embeddings_tr["PCA"], embeddings_te["PCA"], dr_times["PCA"]),
        ("UMAP", 2, embeddings_tr["UMAP"], embeddings_te["UMAP"], dr_times["UMAP"]),
        ("t-SNE", 2, embeddings_tr["t-SNE"], embeddings_te["t-SNE"], dr_times["t-SNE"]),
    ]
    for method_name, dim, Xtr, Xte, dt in feature_sets:
        for model_name, strategy in top3:
            metrics = eval_model_combo(model_name, strategy, Xtr, y_sub_tr, Xte, y_sub_te)
            rec = {
                "Model": model_name,
                "Strategy": strategy,
                "Method": method_name,
                "n_components": dim,
                "DR_Fit_Time_s": round(dt, 3),
                **metrics,
            }
            sub_records.append(rec)
            print(
                f"  Sub10k {method_name:12s} | {model_name} ({strategy}): "
                f"PR-AUC={rec['PR-AUC']:.4f} ROC-AUC={rec['ROC-AUC']:.4f} "
                f"F1={rec['F1']:.4f} P={rec['Precision']:.4f} R={rec['Recall']:.4f}",
                flush=True,
            )

    sub_df = pd.DataFrame(sub_records)
    sub_df.to_csv(OUT_DIR / "subsample_2d_models.csv", index=False, encoding="utf-8")

    # Save summary metadata JSON for markdown generation
    meta = {
        "top3": [{"Model": m, "Strategy": s} for m, s in top3],
        "pca_variance": {
            "k_2": round(float(cum_evr[1]), 4),
            "k_5": round(float(cum_evr[4]), 4),
            "k_10": round(float(cum_evr[9]), 4),
            "k_15": round(float(cum_evr[14]), 4),
            "k_20": round(float(cum_evr[19]), 4),
            "k_90pct": k_90,
            "k_95pct": k_95,
            "k_99pct": k_99,
        },
        "subsample": {
            "total": int(len(y_sub)),
            "fraud": int(y_sub.sum()),
            "normal": int((y_sub == 0).sum()),
            "train": int(len(y_sub_tr)),
            "test": int(len(y_sub_te)),
            "test_fraud": int(y_sub_te.sum()),
        },
    }
    (OUT_DIR / "dr_summary_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== ALL DIMENSION REDUCTION EXPERIMENTS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
