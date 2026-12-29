"""
從真實實驗檔案建置繁體中文靜態網站 docs/index.html（無外部 CDN 依賴，零虛構數據）。
資料來源：
- results.csv
- dr_results/eda_summary.json
- dr_results/full_dr_comparison.csv
- dr_results/subsample_2d_models.csv
- dr_results/subsample_2d_quality.csv
- dr_results/dr_summary_meta.json
- algorithms/*.md
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(exist_ok=True)

REPO_URL = "https://github.com/muicatea/G150A011_CreditCardAnomalyDetection_20261229_AGY"
PAGES_URL = "https://muicatea.github.io/G150A011_CreditCardAnomalyDetection_20261229_AGY/"

MODEL_FILE_MAP = [
    ("ExtraTrees", "extra_trees.md", "極端隨機樹"),
    ("RandomForest", "random_forest.md", "隨機森林"),
    ("XGBoost", "xgboost.md", "極限梯度提升"),
    ("LightGBM", "lightgbm.md", "輕量梯度提升"),
    ("HistGradientBoosting", "hist_gradient_boosting.md", "直方圖梯度提升"),
    ("AdaBoost", "adaboost.md", "自適應提升"),
    ("DecisionTree", "decision_tree.md", "決策樹"),
    ("KNN", "knn.md", "K 近鄰"),
    ("LogisticRegression", "logistic_regression.md", "邏輯迴歸"),
    ("NaiveBayes", "naive_bayes.md", "高斯樸素貝氏"),
]


def load_payload() -> dict:
    results_df = pd.read_csv(ROOT / "results.csv")
    full_dr_df = pd.read_csv(ROOT / "dr_results" / "full_dr_comparison.csv")
    sub_models_df = pd.read_csv(ROOT / "dr_results" / "subsample_2d_models.csv")
    sub_quality_df = pd.read_csv(ROOT / "dr_results" / "subsample_2d_quality.csv")
    dr_meta = json.loads((ROOT / "dr_results" / "dr_summary_meta.json").read_text(encoding="utf-8"))
    eda = json.loads((ROOT / "dr_results" / "eda_summary.json").read_text(encoding="utf-8"))

    # Replace NaN with None for valid strict JSON
    def clean_records(df: pd.DataFrame) -> list[dict]:
        return json.loads(df.to_json(orient="records"))

    docs = []
    for model_key, filename, zh_name in MODEL_FILE_MAP:
        md_path = ROOT / "algorithms" / filename
        sub_res = results_df[results_df["Model"] == model_key]
        best_pr = float(sub_res["PR-AUC"].max())
        best_strat = str(sub_res.sort_values("PR-AUC", ascending=False).iloc[0]["Strategy"])
        docs.append(
            {
                "model": model_key,
                "zh": zh_name,
                "filename": filename,
                "best_pr_auc": round(best_pr, 4),
                "best_strategy": best_strat,
                "raw_url": f"{REPO_URL}/blob/main/algorithms/{filename}",
                "markdown": md_path.read_text(encoding="utf-8"),
            }
        )

    return {
        "repo_url": REPO_URL,
        "pages_url": PAGES_URL,
        "results": clean_records(results_df),
        "eda": eda,
        "dr_meta": dr_meta,
        "full_dr": clean_records(full_dr_df),
        "sub_models": clean_records(sub_models_df),
        "sub_quality": clean_records(sub_quality_df),
        "docs": docs,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>信用卡詐欺偵測實驗報告｜10 模型 × 3 採樣 × 降維分析</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --primary: #2563eb;
      --primary-dark: #1d4ed8;
      --primary-soft: #eff6ff;
      --navy: #0f172a;
      --navy-2: #1e293b;
      --green: #059669;
      --green-soft: #ecfdf5;
      --amber: #d97706;
      --amber-soft: #fffbeb;
      --red: #dc2626;
      --red-soft: #fef2f2;
      --purple: #7c3aed;
      --purple-soft: #f5f3ff;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15,23,42,.08), 0 1px 2px rgba(15,23,42,.04);
      --shadow-md: 0 6px 20px rgba(15,23,42,.08);
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-family: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.65;
    }
    a { color: var(--primary); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre { font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace; }

    /* Header */
    .hero {
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
      color: #fff;
      padding: 28px 24px 0;
      box-shadow: var(--shadow-md);
    }
    .hero-inner {
      max-width: 1280px;
      margin: 0 auto;
    }
    .hero-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
      padding-bottom: 20px;
    }
    .hero-badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: .04em;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(255,255,255,.14);
      color: #dbeafe;
      margin-bottom: 8px;
    }
    .hero h1 {
      margin: 0 0 6px;
      font-size: clamp(22px, 3vw, 30px);
      font-weight: 800;
      letter-spacing: -.01em;
    }
    .hero p {
      margin: 0;
      color: #cbd5e1;
      font-size: 14.5px;
      max-width: 780px;
    }
    .hero-actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .btn-ghost {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      color: #fff;
      background: rgba(255,255,255,.12);
      border: 1px solid rgba(255,255,255,.22);
      cursor: pointer;
      transition: .15s ease;
    }
    .btn-ghost:hover { background: rgba(255,255,255,.22); text-decoration: none; }

    /* Nav Tabs */
    .tabs {
      display: flex;
      gap: 4px;
      overflow-x: auto;
      scrollbar-width: thin;
      padding-bottom: 0;
    }
    .tab-btn {
      appearance: none;
      border: none;
      background: transparent;
      color: #cbd5e1;
      font-size: 14.5px;
      font-weight: 600;
      padding: 12px 18px;
      cursor: pointer;
      border-bottom: 3px solid transparent;
      white-space: nowrap;
      transition: .15s ease;
      font-family: inherit;
    }
    .tab-btn:hover { color: #fff; background: rgba(255,255,255,.06); }
    .tab-btn.active {
      color: #fff;
      border-bottom-color: #60a5fa;
      background: rgba(255,255,255,.09);
      border-top-left-radius: 8px;
      border-top-right-radius: 8px;
    }

    /* Main Layout */
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px 20px 60px;
    }
    .tab-panel { display: none; animation: fadeIn .2s ease; }
    .tab-panel.active { display: block; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

    /* Cards & Grids */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
      box-shadow: var(--shadow);
    }
    .kpi-label { font-size: 12.5px; color: var(--subtle); font-weight: 600; margin-bottom: 4px; }
    .kpi-val { font-size: 26px; font-weight: 800; color: var(--text); letter-spacing: -.02em; line-height: 1.2; }
    .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .kpi-card.accent { border-left: 4px solid var(--primary); }
    .kpi-card.danger { border-left: 4px solid var(--red); }
    .kpi-card.success { border-left: 4px solid var(--green); }
    .kpi-card.purple { border-left: 4px solid var(--purple); }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: var(--shadow);
      margin-bottom: 20px;
    }
    .card h2 {
      margin: 0 0 6px;
      font-size: 18px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card h3 { margin: 16px 0 8px; font-size: 15.5px; font-weight: 700; }
    .card-desc { margin: 0 0 14px; color: var(--muted); font-size: 13.5px; }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 18px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
    }

    /* Pipeline Flow */
    .flow {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }
    .flow-step {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-top: 3px solid var(--primary);
      border-radius: 10px;
      padding: 14px;
      font-size: 13px;
    }
    .flow-step .step-no {
      font-size: 11px;
      font-weight: 700;
      color: var(--primary);
      text-transform: uppercase;
      letter-spacing: .05em;
    }
    .flow-step strong { display: block; margin: 4px 0; font-size: 14px; color: var(--text); }

    /* Callouts */
    .callout {
      border-radius: 10px;
      padding: 14px 16px;
      font-size: 13.5px;
      border: 1px solid;
      margin: 12px 0;
    }
    .callout.info { background: var(--primary-soft); border-color: #bfdbfe; color: #1e3a8a; }
    .callout.warn { background: var(--amber-soft); border-color: #fde68a; color: #78350f; }
    .callout.good { background: var(--green-soft); border-color: #a7f3d0; color: #064e3b; }

    /* Badges */
    .badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }
    .badge-Original { background: #e0f2fe; color: #075985; }
    .badge-SMOTE { background: #dcfce7; color: #166534; }
    .badge-ADASYN { background: #f3e8ff; color: #6b21a8; }
    .badge-Baseline, .badge-Baseline_30D { background: #e2e8f0; color: #1e293b; }
    .badge-PCA { background: #dbeafe; color: #1e40af; }
    .badge-UMAP { background: #fef3c7; color: #92400e; }
    .badge-t-SNE { background: #fee2e2; color: #991b1b; }

    /* Filter Toolbar */
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .toolbar-left, .toolbar-right {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .pill {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--muted);
      padding: 7px 13px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: .12s ease;
      font-family: inherit;
    }
    .pill:hover { border-color: var(--primary); color: var(--primary); }
    .pill.active { background: var(--primary); border-color: var(--primary); color: #fff; }
    .search-input {
      padding: 7px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 13.5px;
      min-width: 220px;
      outline: none;
      font-family: inherit;
    }
    .search-input:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37,99,235,.15); }
    .btn-primary {
      appearance: none;
      border: none;
      background: var(--primary);
      color: #fff;
      font-size: 13px;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 8px;
      cursor: pointer;
      font-family: inherit;
    }
    .btn-primary:hover { background: var(--primary-dark); }
    .count-tag { font-size: 12.5px; color: var(--subtle); font-weight: 600; }

    /* Tables */
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      background: #fff;
    }
    thead th {
      background: #f8fafc;
      color: #334155;
      font-weight: 700;
      text-align: left;
      padding: 10px 11px;
      border-bottom: 2px solid var(--border);
      white-space: nowrap;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    thead th.sortable { cursor: pointer; user-select: none; }
    thead th.sortable:hover { background: #eff6ff; color: var(--primary); }
    thead th.sort-active { color: var(--primary); background: #eff6ff; }
    tbody td {
      padding: 9px 11px;
      border-bottom: 1px solid #f1f5f9;
      white-space: nowrap;
    }
    tbody tr:hover { background: #f8fafc; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .rank-num {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 50%;
      font-size: 11.5px;
      font-weight: 800;
      background: #e2e8f0;
      color: #334155;
    }
    .rank-1 { background: #fef08a; color: #854d0e; }
    .rank-2 { background: #e2e8f0; color: #1e293b; }
    .rank-3 { background: #fed7aa; color: #9a3412; }
    .metric-cell { min-width: 96px; }
    .bar-bg {
      height: 5px;
      border-radius: 99px;
      background: #e2e8f0;
      margin-top: 3px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 99px; }

    /* Figures */
    .figure-box {
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: #fff;
    }
    .figure-box img {
      width: 100%;
      height: auto;
      display: block;
      cursor: zoom-in;
    }
    .figure-cap {
      padding: 10px 14px;
      font-size: 12.5px;
      color: var(--muted);
      background: var(--surface-alt);
      border-top: 1px solid var(--border);
    }

    /* Interactive SVG chart */
    .svg-wrap { width: 100%; overflow-x: auto; }
    .legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12.5px; color: var(--muted); margin-bottom: 8px; }
    .legend span { display: inline-flex; align-items: center; gap: 6px; }
    .legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }

    /* Algorithm Docs Layout */
    .docs-layout {
      display: grid;
      grid-template-columns: 270px 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .docs-layout { grid-template-columns: 1fr; }
    }
    .doc-nav {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
      box-shadow: var(--shadow);
      position: sticky;
      top: 16px;
    }
    .doc-nav-title {
      font-size: 12px;
      font-weight: 700;
      color: var(--subtle);
      text-transform: uppercase;
      letter-spacing: .05em;
      padding: 4px 10px 8px;
    }
    .doc-item {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      text-align: left;
      border: none;
      background: transparent;
      padding: 9px 10px;
      border-radius: 8px;
      cursor: pointer;
      font-family: inherit;
      color: var(--text);
      margin-bottom: 2px;
      transition: .12s ease;
    }
    .doc-item:hover { background: var(--surface-alt); }
    .doc-item.active { background: var(--primary-soft); color: var(--primary-dark); font-weight: 700; }
    .doc-item-name { font-size: 13.5px; }
    .doc-item-zh { display: block; font-size: 11.5px; color: var(--subtle); font-weight: 400; }
    .doc-item-score {
      font-size: 11.5px;
      font-weight: 700;
      color: var(--muted);
      background: #f1f5f9;
      padding: 2px 7px;
      border-radius: 999px;
      font-variant-numeric: tabular-nums;
    }
    .doc-item.active .doc-item-score { background: #dbeafe; color: #1e40af; }

    .doc-viewer {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 24px 28px;
      box-shadow: var(--shadow);
      min-width: 0;
    }
    .doc-meta-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      padding-bottom: 14px;
      margin-bottom: 16px;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
      color: var(--muted);
    }

    /* Rendered Markdown Styles */
    .md h1 { font-size: 24px; margin: 0 0 12px; color: var(--navy); }
    .md h2 { font-size: 18px; margin: 24px 0 10px; padding-bottom: 5px; border-bottom: 1px solid var(--border); color: var(--navy-2); }
    .md h3 { font-size: 15.5px; margin: 16px 0 8px; }
    .md p { margin: 8px 0; font-size: 14.5px; color: #1e293b; }
    .md ul, .md ol { margin: 8px 0 12px; padding-left: 22px; font-size: 14.5px; }
    .md li { margin: 4px 0; }
    .md blockquote {
      margin: 12px 0;
      padding: 10px 14px;
      border-left: 4px solid var(--primary);
      background: var(--primary-soft);
      border-radius: 0 8px 8px 0;
      font-size: 13.5px;
      color: #1e3a8a;
    }
    .md code {
      background: #f1f5f9;
      color: #be123c;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 12.8px;
    }
    .md .code-block {
      position: relative;
      margin: 12px 0;
      border-radius: 10px;
      overflow: hidden;
      background: #0f172a;
      color: #e2e8f0;
    }
    .md .code-block pre {
      margin: 0;
      padding: 16px 18px;
      overflow-x: auto;
      font-size: 12.5px;
      line-height: 1.55;
    }
    .md .code-block pre code {
      background: transparent;
      color: inherit;
      padding: 0;
    }
    .md .copy-btn {
      position: absolute;
      top: 8px;
      right: 8px;
      background: rgba(255,255,255,.14);
      border: 1px solid rgba(255,255,255,.22);
      color: #e2e8f0;
      font-size: 11.5px;
      padding: 4px 9px;
      border-radius: 6px;
      cursor: pointer;
    }
    .md .copy-btn:hover { background: rgba(255,255,255,.24); }
    .md .math-block {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-left: 3px solid #64748b;
      border-radius: 6px;
      padding: 10px 14px;
      margin: 12px 0;
      font-family: "Cascadia Code", Consolas, monospace;
      font-size: 13px;
      overflow-x: auto;
      color: #0f172a;
    }
    .md table { margin: 12px 0; border: 1px solid var(--border); }

    /* Code blocks in deploy tab */
    pre.cmd {
      background: #0f172a;
      color: #e2e8f0;
      padding: 14px 16px;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 12.8px;
      line-height: 1.6;
      margin: 10px 0;
    }

    /* Image Lightbox Modal */
    .modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15,23,42,.86);
      z-index: 999;
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }
    .modal.open { display: flex; }
    .modal img { max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }

    footer {
      text-align: center;
      padding: 20px;
      color: var(--subtle);
      font-size: 12.5px;
      border-top: 1px solid var(--border);
      background: #fff;
    }
    .top3-card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-top: 4px solid var(--primary);
      border-radius: 10px;
      padding: 16px;
    }
    .top3-card.rank-card-1 { border-top-color: #eab308; }
    .top3-card.rank-card-2 { border-top-color: #64748b; }
    .top3-card.rank-card-3 { border-top-color: #ea580c; }
    .top3-metrics {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-top: 12px;
      text-align: center;
    }
    .top3-metrics div {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 4px;
    }
    .top3-metrics small { display: block; font-size: 11px; color: var(--subtle); }
    .top3-metrics b { font-size: 14px; font-variant-numeric: tabular-nums; }
  </style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <div class="hero-top">
        <div>
          <span class="hero-badge">G150A011 · 真實實驗數據報告 · 無任何虛構資料</span>
          <h1>信用卡詐欺偵測實驗平台</h1>
          <p>以 Kaggle <code>creditcard.csv</code>（284,807 筆交易）實際執行 10 種分類器 × 3 種採樣策略共 30 組比較，並對 PR-AUC 前 3 名進行 PCA、UMAP、t-SNE 降維分析。</p>
        </div>
        <div class="hero-actions">
          <a class="btn-ghost" id="btnRepoTop" target="_blank" rel="noopener">GitHub 儲存庫 ↗</a>
          <button class="btn-ghost" id="btnDownloadCsvTop" type="button">下載 results.csv</button>
        </div>
      </div>
      <nav class="tabs" role="tablist">
        <button class="tab-btn active" data-tab="overview" role="tab">專案總覽與 EDA</button>
        <button class="tab-btn" data-tab="models" role="tab">30 組模型比較</button>
        <button class="tab-btn" data-tab="dr" role="tab">降維實驗</button>
        <button class="tab-btn" data-tab="docs" role="tab">演算法文件</button>
        <button class="tab-btn" data-tab="deploy" role="tab">佈署說明</button>
      </nav>
    </div>
  </header>

  <main>
    <!-- TAB 1: Overview & EDA -->
    <section id="tab-overview" class="tab-panel active">
      <div class="kpi-grid" id="overviewKpis"></div>

      <div class="card">
        <h2>防資料洩漏實驗流程</h2>
        <p class="card-desc">所有模型與降維實驗皆共用同一組隨機種子（<code>random_state=42</code>），確保 30 組結果與降維結果可公平比較。</p>
        <div class="flow" id="pipelineFlow"></div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>PR-AUC 前 5 名排行榜（取自 <code>results.csv</code>）</h2>
          <p class="card-desc">在極端不平衡資料集上（0.1727% 詐欺），PR-AUC（Average Precision）是最能反映模型真實風險排序品質的指標。</p>
          <div class="table-wrap" id="top5Wrap"></div>
        </div>
        <div class="card">
          <h2>交易金額（Amount）統計摘要</h2>
          <p class="card-desc">直接由 <code>creditcard.csv</code> 實算。詐欺交易中位數較低（9.25），但平均值（122.21）與 P95（640.90）明顯高於正常交易。</p>
          <div class="table-wrap" id="amountStatsWrap"></div>
          <div class="callout warn" id="edaDupNote"></div>
        </div>
      </div>

      <div class="card">
        <h2>10 種模型 × 3 種採樣策略：PR-AUC 分組長條圖（即時繪自 <code>results.csv</code>）</h2>
        <p class="card-desc">清楚可見 <code>ExtraTrees</code> 與 <code>RandomForest</code> 在三種策略下皆最穩定；<code>LightGBM</code> 與 <code>HistGradientBoosting</code> 在預設參數下受過採樣顯著拉升；<code>KNN</code> 與 <code>DecisionTree</code> 則在過採樣後大幅退化。</p>
        <div class="legend">
          <span><i style="background:#2563eb"></i>Original</span>
          <span><i style="background:#10b981"></i>SMOTE</span>
          <span><i style="background:#8b5cf6"></i>ADASYN</span>
        </div>
        <div class="svg-wrap" id="prAucBarChart"></div>
      </div>

      <div class="grid-2">
        <div class="figure-box">
          <img src="figures/eda_overview.png" alt="EDA Overview: Amount Distribution and Feature Correlations" class="zoomable" />
          <div class="figure-cap"><strong>圖 1：</strong>左圖為 <code>log1p(Amount)</code> 常態化分佈對比；右圖為與 <code>Class</code> 相關係數絕對值最高的前 10 名特徵（V17、V14、V12、V10 呈現顯著負相關）。</div>
        </div>
        <div class="figure-box">
          <img src="figures/eda_time_series.png" alt="48h Transaction Volume" class="zoomable" />
          <div class="figure-cap"><strong>圖 2：</strong>48 小時交易量時間分佈。正常交易呈現明顯日夜雙峰週期，詐欺交易則在低峰時段依然持續出現。</div>
        </div>
      </div>
    </section>

    <!-- TAB 2: 30 Model Comparison -->
    <section id="tab-models" class="tab-panel">
      <div class="card">
        <h2>30 組模型完整比較表</h2>
        <p class="card-desc">支援<strong>篩選採樣方式</strong>、<strong>搜尋演算法名稱</strong>、<strong>點擊任一欄位標題升／降冪排序</strong>。評估指標皆於未經採樣之真實測試集（56,962 筆、詐欺 98 筆，閾值 = 0.5）計算。</p>

        <div class="toolbar">
          <div class="toolbar-left" id="strategyFilters">
            <button class="pill active" data-strategy="ALL" type="button">全部 (30)</button>
            <button class="pill" data-strategy="Original" type="button">Original (10)</button>
            <button class="pill" data-strategy="SMOTE" type="button">SMOTE (10)</button>
            <button class="pill" data-strategy="ADASYN" type="button">ADASYN (10)</button>
          </div>
          <div class="toolbar-right">
            <input type="search" id="modelSearch" class="search-input" placeholder="搜尋演算法（例如 Extra、XGB、KNN）..." />
            <span class="count-tag" id="filteredCount">顯示 30 / 30 筆</span>
            <button class="btn-primary" id="btnExportFiltered" type="button">匯出目前結果 CSV</button>
          </div>
        </div>

        <div class="table-wrap" style="max-height: 68vh; overflow: auto;">
          <table id="modelsTable">
            <thead>
              <tr id="modelsTableHead"></tr>
            </thead>
            <tbody id="modelsTableBody"></tbody>
          </table>
        </div>
      </div>

      <div class="grid-3">
        <div class="callout good">
          <strong>全場冠軍 ExtraTrees</strong><br />
          包辦 PR-AUC 前 3 名（0.8766 / 0.8762 / 0.8740）。<code>Original</code> 版 F1 達 <strong>0.8913</strong>、誤報僅 <strong>4 筆</strong>，訓練只需 12.84 秒。
        </div>
        <div class="callout info">
          <strong>ROC-AUC 的盲點（NaiveBayes）</strong><br />
          三組策略的 ROC-AUC 皆高達 <strong>0.963–0.965</strong>，但 PR-AUC 卻全低於 <strong>0.091</strong>（誤報 1,329–2,380 筆），顯示極端不平衡務必以 PR-AUC 為準。
        </div>
        <div class="callout warn">
          <strong>預設 Boosting 與閾值平移</strong><br />
          <code>LightGBM | Original</code> PR-AUC 僅 0.3523，但搭配 ADASYN 升至 <strong>0.8227</strong>；<code>LogisticRegression</code> 與 <code>AdaBoost</code> 過採樣後 Recall 逾 0.90，但 0.5 閾值導致誤報暴增。
        </div>
      </div>
    </section>

    <!-- TAB 3: Dimensionality Reduction -->
    <section id="tab-dr" class="tab-panel">
      <div class="card">
        <h2>降維實驗目標：PR-AUC 前 3 名組合</h2>
        <p class="card-desc">依 <code>results.csv</code> 實測排名自動選出前 3 名，恰巧皆為 <code>ExtraTrees</code> 分別搭配 <code>SMOTE</code>、<code>Original</code>、<code>ADASYN</code>。</p>
        <div class="grid-3" id="drTop3Cards"></div>
      </div>

      <div class="grid-2">
        <div class="figure-box">
          <img src="figures/model_comparison_prauc.png" alt="30 Model PR-AUC Heatmap" class="zoomable" />
          <div class="figure-cap"><strong>熱力圖：</strong>10 種模型 × 3 種採樣策略的 PR-AUC 總覽（點擊可放大）。</div>
        </div>
        <div class="figure-box">
          <img src="figures/pca_explained_variance.png" alt="PCA Explained Variance Ratio" class="zoomable" />
          <div class="figure-cap"><strong>PCA 變異解釋度：</strong>因 V1–V28 已是 PCA 正交特徵，標準化後需 <strong id="pca95Text">27</strong> 維才能保留 95% 變異量（PC3–PC28 平坦分布）。</div>
        </div>
      </div>

      <div class="card" style="margin-top:20px;">
        <h2>實驗 A：完整資料集降維效能（PCA &amp; UMAP vs 30D 基準）</h2>
        <p class="card-desc">PCA 僅在訓練集 <code>fit</code>；UMAP 於訓練集分層抽樣 30,000 筆（保留全部 394 筆詐欺）<code>fit</code> 後轉換全量訓練集與測試集；SMOTE / ADASYN 皆只在降維後的訓練集執行。</p>
        <div class="toolbar">
          <div class="toolbar-left" id="drMethodFilters">
            <button class="pill active" data-method="ALL" type="button">全部</button>
            <button class="pill" data-method="Baseline" type="button">Baseline (30D)</button>
            <button class="pill" data-method="PCA" type="button">PCA (2–20D)</button>
            <button class="pill" data-method="UMAP" type="button">UMAP (2, 10D)</button>
          </div>
        </div>
        <div class="table-wrap">
          <table id="fullDrTable">
            <thead>
              <tr>
                <th>方法</th>
                <th class="num">維度 k</th>
                <th>採樣策略</th>
                <th class="num">PR-AUC</th>
                <th class="num">ROC-AUC</th>
                <th class="num">F1</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">TP</th>
                <th class="num">FP</th>
                <th class="num">FN</th>
                <th class="num">降維耗時 (s)</th>
              </tr>
            </thead>
            <tbody id="fullDrBody"></tbody>
          </table>
        </div>
        <div class="figure-box" style="margin-top:16px;">
          <img src="figures/dr_pca_k_prauc.png" alt="PCA Dimension vs PR-AUC" class="zoomable" />
          <div class="figure-cap"><strong>PCA 維度敏感度：</strong>k=2 崩盤（0.021–0.097），k=10 躍升至 0.805–0.816，k=20 達 0.840–0.849，但仍低於原始 30D 基準（虛線）。</div>
        </div>
      </div>

      <div class="card">
        <h2>實驗 B：10,000 筆抽樣 2D 公平比較（PCA vs UMAP vs t-SNE）</h2>
        <p class="card-desc">因 <code>sklearn TSNE</code> 不支援 <code>.transform()</code>，改以 10,000 筆抽樣（全部 492 筆詐欺 + 隨機 9,508 筆正常；80/20 切分後測試集含 98 筆詐欺）進行同場比較。</p>
        <div class="figure-box" style="margin-bottom:16px;">
          <img src="figures/dr_2d_scatter.png" alt="2D Scatter Comparison PCA UMAP t-SNE" class="zoomable" />
          <div class="figure-cap"><strong>2D 投影視覺化：</strong>左 PCA（線性全域變異）、中 UMAP（非線性拓撲流形）、右 t-SNE（最高局部鄰域保留度 0.9333）。</div>
        </div>

        <div class="grid-2">
          <div>
            <h3>2D 幾何品質指標</h3>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>方法</th>
                    <th class="num">耗時 (s)</th>
                    <th class="num">Silhouette</th>
                    <th class="num">Trustworthiness(15)</th>
                    <th class="num">質心距比例</th>
                  </tr>
                </thead>
                <tbody id="subQualityBody"></tbody>
              </table>
            </div>
            <div class="callout warn" style="margin-top:12px;">
              <strong>關鍵統計提醒（避免視覺誤判）</strong><br />
              抽樣集將詐欺比例從 0.17% 濃縮 28 倍至 <strong>4.92%</strong>，導致詐欺極端值主導了全域協方差矩陣，使 <code>PCA(2D)</code> Silhouette 看似高達 <strong>0.8572</strong>；但在真實全量資料集上，<code>PCA(2D)</code> 的 PR-AUC 其實僅 <strong>0.0971</strong>！
            </div>
          </div>
          <div>
            <h3>抽樣集下游 Top 3 分類效能</h3>
            <div class="table-wrap" style="max-height:360px; overflow:auto;">
              <table>
                <thead>
                  <tr>
                    <th>特徵</th>
                    <th>策略</th>
                    <th class="num">PR-AUC</th>
                    <th class="num">ROC-AUC</th>
                    <th class="num">F1</th>
                    <th class="num">TP</th>
                    <th class="num">FP</th>
                  </tr>
                </thead>
                <tbody id="subModelsBody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4: Algorithm Docs -->
    <section id="tab-docs" class="tab-panel">
      <div class="docs-layout">
        <aside class="doc-nav">
          <div class="doc-nav-title">10 種演算法（按 PR-AUC 排序）</div>
          <div id="docNavList"></div>
        </aside>
        <article class="doc-viewer">
          <div class="doc-meta-bar">
            <span id="docMetaTitle">演算法說明與程式碼</span>
            <a id="docRawLink" target="_blank" rel="noopener">在 GitHub 檢視原始 Markdown ↗</a>
          </div>
          <div class="md" id="docContent"></div>
        </article>
      </div>
    </section>

    <!-- TAB 5: Deployment Guide -->
    <section id="tab-deploy" class="tab-panel">
      <div class="grid-2">
        <div class="card">
          <h2>GitHub 儲存庫與 Pages 佈署資訊</h2>
          <p class="card-desc">本網站為純靜態 HTML/CSS/JS（零外部 CDN 依賴），直接將實驗真實結果與圖表打包於 <code>/docs</code>，透過 GitHub Pages 對外發布。</p>
          <div class="table-wrap">
            <table>
              <tbody>
                <tr><th>儲存庫名稱</th><td><code>G150A011_CreditCardAnomalyDetection_20261229_AGY</code></td></tr>
                <tr><th>可見性</th><td>Public（公開）</td></tr>
                <tr><th>GitHub Repo</th><td><a id="deployRepoLink" target="_blank" rel="noopener"></a></td></tr>
                <tr><th>GitHub Pages</th><td><a id="deployPagesLink" target="_blank" rel="noopener"></a></td></tr>
                <tr><th>發佈來源</th><td>Branch: <code>main</code> ／ Folder: <code>/docs</code></td></tr>
                <tr><th>已排除項目</th><td><code>creditcard.csv</code>（約 144 MB）、<code>.venv/</code>、<code>__pycache__/</code></td></tr>
              </tbody>
            </table>
          </div>
          <div class="callout good" style="margin-top:14px;">
            所有網站數值均由 <code>build_site.py</code> 直接讀取 <code>results.csv</code>、<code>dr_results/*</code> 與 <code>algorithms/*.md</code> 自動產生，確保與實測完全一致。
          </div>
        </div>

        <div class="card">
          <h2>儲存庫目錄結構</h2>
          <pre class="cmd">G150A011_CreditCardAnomalyDetection_20261229_AGY/
├── docs/
│   ├── index.html             # 本靜態網站（單檔整合）
│   └── figures/               # EDA 與降維圖表（6 張 PNG）
├── algorithms/                # 10 份演算法原理與實測 Markdown
├── dr_results/                # EDA 與降維 CSV / JSON 數據
├── figures/                   # 實驗腳本輸出圖表
├── results.csv                # 30 組完整指標表
├── dimension_reduction.md     # 降維分析完整報告
├── run_experiments.py         # 30 組實驗主程式
├── dimension_reduction.py     # PCA / UMAP / t-SNE 實驗程式
├── build_site.py              # 靜態網站產生器
├── requirements.txt           # 相依套件清單
├── README.md                  # 專案說明
└── .gitignore                 # 排除 creditcard.csv 與 .venv/</pre>
        </div>
      </div>

      <div class="card">
        <h2>本地端完整重現步驟（Windows PowerShell）</h2>
        <p class="card-desc">請先從 Kaggle 下載 Credit Card Fraud Detection 資料集，將 <code>creditcard.csv</code> 置於專案根目錄（建議使用 64 位元 Python 3.12+）。</p>
        <pre class="cmd"># 1. 複製儲存庫並建立 64 位元虛擬環境
git clone https://github.com/muicatea/G150A011_CreditCardAnomalyDetection_20261229_AGY.git
cd G150A011_CreditCardAnomalyDetection_20261229_AGY
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. 執行 10 模型 × 3 採樣策略（支援斷點續跑，每完成一組立即存檔 results.csv）
.\.venv\Scripts\python.exe run_experiments.py

# 3. 執行 PR-AUC 前 3 名降維實驗（PCA / UMAP / t-SNE）與圖表產生
.\.venv\Scripts\python.exe dimension_reduction.py

# 4. 重新編譯靜態網站 docs/index.html
.\.venv\Scripts\python.exe build_site.py</pre>
      </div>

      <div class="card">
        <h2>GitHub Pages 啟用指令（GitHub CLI）</h2>
        <pre class="cmd">gh repo create G150A011_CreditCardAnomalyDetection_20261229_AGY --public --source=. --remote=origin --push
gh api -X POST repos/muicatea/G150A011_CreditCardAnomalyDetection_20261229_AGY/pages `
  -f "build_type=legacy" -f "source[branch]=main" -f "source[path]=/docs"</pre>
        <p class="card-desc" style="margin-top:8px;">資料集來源：Andrea Dal Pozzolo et al., ULB Machine Learning Group（Kaggle Credit Card Fraud Detection）。本專案僅用於機器學習研究與教學展示。</p>
      </div>
    </section>
  </main>

  <div class="modal" id="imgModal">
    <img id="imgModalSrc" alt="Zoomed Chart" />
  </div>

  <footer>
    G150A011 Credit Card Anomaly Detection · 數據完全來自 <code>creditcard.csv</code> 實測輸出（<code>results.csv</code> / <code>dr_results/</code>），零虛構數據。
  </footer>

  <script>
    const DATA = __PAYLOAD_JSON__;

    // Helpers
    const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
    const fmtInt = (v) => Number(v).toLocaleString("en-US");
    const esc = (s) => String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

    function downloadCsv(rows, filename) {
      if (!rows.length) return;
      const cols = Object.keys(rows[0]);
      const lines = [cols.join(",")];
      for (const r of rows) {
        lines.push(cols.map(c => {
          const val = r[c] ?? "";
          const str = String(val);
          return str.includes(",") || str.includes('"') ? `"${str.replace(/"/g, '""')}"` : str;
        }).join(","));
      }
      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }

    // Header links
    document.getElementById("btnRepoTop").href = DATA.repo_url;
    document.getElementById("deployRepoLink").href = DATA.repo_url;
    document.getElementById("deployRepoLink").textContent = DATA.repo_url;
    document.getElementById("deployPagesLink").href = DATA.pages_url;
    document.getElementById("deployPagesLink").textContent = DATA.pages_url;
    document.getElementById("btnDownloadCsvTop").addEventListener("click", () => downloadCsv(DATA.results, "results.csv"));

    // Tabs
    const tabBtns = document.querySelectorAll(".tab-btn");
    const tabPanels = document.querySelectorAll(".tab-panel");
    function activateTab(name) {
      tabBtns.forEach(b => b.classList.toggle("active", b.dataset.tab === name));
      tabPanels.forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
      history.replaceState(null, "", "#" + name);
    }
    tabBtns.forEach(btn => btn.addEventListener("click", () => activateTab(btn.dataset.tab)));
    const initHash = location.hash.replace("#", "");
    if (["overview", "models", "dr", "docs", "deploy"].includes(initHash)) {
      activateTab(initHash);
    }

    // Image modal lightbox
    const modal = document.getElementById("imgModal");
    const modalImg = document.getElementById("imgModalSrc");
    document.querySelectorAll("img.zoomable").forEach(img => {
      img.addEventListener("click", () => {
        modalImg.src = img.src;
        modal.classList.add("open");
      });
    });
    modal.addEventListener("click", () => modal.classList.remove("open"));
    document.addEventListener("keydown", e => { if (e.key === "Escape") modal.classList.remove("open"); });

    // ---------- TAB 1: Overview & EDA ----------
    const eda = DATA.eda;
    const sortedByPr = [...DATA.results].sort((a, b) => b["PR-AUC"] - a["PR-AUC"]);
    const sortedByF1 = [...DATA.results].sort((a, b) => b["F1"] - a["F1"]);
    const bestPrRow = sortedByPr[0];
    const bestF1Row = sortedByF1[0];

    document.getElementById("overviewKpis").innerHTML = [
      { cls: "accent", label: "總交易筆數", val: fmtInt(eda.total_rows), sub: `${eda.n_features} 個數值特徵 · ${eda.time.hours} 小時` },
      { cls: "danger", label: "詐欺交易筆數", val: fmtInt(eda.n_fraud), sub: `佔比 ${eda.fraud_pct}%（比例 1 : ${eda.imbalance_ratio}）` },
      { cls: "purple", label: "完成實驗組合", val: `${DATA.results.length} 組`, sub: "10 種模型 × 3 種採樣策略" },
      { cls: "success", label: "最高 PR-AUC", val: fmt(bestPrRow["PR-AUC"], 4), sub: `${bestPrRow.Model} (${bestPrRow.Strategy})` },
      { cls: "accent", label: "最高 F1 Score", val: fmt(bestF1Row["F1"], 4), sub: `${bestF1Row.Model} (${bestF1Row.Strategy}) · FP=${bestF1Row.FP}` },
    ].map(k => `
      <div class="kpi-card ${k.cls}">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-val">${k.val}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>
    `).join("");

    document.getElementById("pipelineFlow").innerHTML = [
      { no: "Step 1", title: "分層切分 (80 / 20)", desc: `訓練集 ${fmtInt(eda.train_rows)} 筆（詐欺 ${eda.train_fraud}）；測試集 ${fmtInt(eda.test_rows)} 筆（詐欺 ${eda.test_fraud}）。` },
      { no: "Step 2", title: "標準化（僅 Train fit）", desc: "StandardScaler 僅於 X_train 擬合，再轉換訓練集與測試集，避免數值洩漏。" },
      { no: "Step 3", title: "採樣策略（僅 Train）", desc: "比較 Original（不採樣）、SMOTE（約 454,902 筆）、ADASYN（約 454,908 筆）。" },
      { no: "Step 4", title: "真實測試集評估", desc: "測試集永不採樣，逐組輸出 PR-AUC、ROC-AUC、F1、P、R、混淆矩陣與耗時。" },
    ].map(s => `
      <div class="flow-step">
        <span class="step-no">${s.no}</span>
        <strong>${s.title}</strong>
        <span style="color:var(--muted)">${s.desc}</span>
      </div>
    `).join("");

    document.getElementById("top5Wrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>#</th><th>模型</th><th>策略</th>
            <th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">F1</th>
            <th class="num">TP</th><th class="num">FP</th>
          </tr>
        </thead>
        <tbody>
          ${sortedByPr.slice(0, 5).map((r, i) => `
            <tr>
              <td><span class="rank-num ${i < 3 ? 'rank-' + (i+1) : ''}">${i+1}</span></td>
              <td><strong>${esc(r.Model)}</strong></td>
              <td><span class="badge badge-${esc(r.Strategy)}">${esc(r.Strategy)}</span></td>
              <td class="num"><strong>${fmt(r["PR-AUC"], 4)}</strong></td>
              <td class="num">${fmt(r["ROC-AUC"], 4)}</td>
              <td class="num">${fmt(r.F1, 4)}</td>
              <td class="num">${r.TP}</td>
              <td class="num">${r.FP}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;

    const a = eda.amount;
    document.getElementById("amountStatsWrap").innerHTML = `
      <table>
        <thead>
          <tr><th>類別</th><th class="num">最小值</th><th class="num">中位數</th><th class="num">平均值</th><th class="num">P95</th><th class="num">最大值</th></tr>
        </thead>
        <tbody>
          <tr><td>全部交易</td><td class="num">${a.all.min}</td><td class="num">${a.all.median}</td><td class="num">${a.all.mean}</td><td class="num">${a.all.p95}</td><td class="num">${fmtInt(a.all.max)}</td></tr>
          <tr><td>正常交易 (0)</td><td class="num">${a.normal.min}</td><td class="num">${a.normal.median}</td><td class="num">${a.normal.mean}</td><td class="num">${a.normal.p95}</td><td class="num">${fmtInt(a.normal.max)}</td></tr>
          <tr><td><strong>詐欺交易 (1)</strong></td><td class="num">${a.fraud.min}</td><td class="num">${a.fraud.median}</td><td class="num">${a.fraud.mean}</td><td class="num">${a.fraud.p95}</td><td class="num">${fmtInt(a.fraud.max)}</td></tr>
        </tbody>
      </table>
    `;
    document.getElementById("edaDupNote").innerHTML = `
      <strong>資料品質檢查：</strong>缺值 <strong>${eda.missing}</strong> 筆；完全重複列 <strong>${fmtInt(eda.duplicates)}</strong> 筆（含詐欺重複 <strong>${eda.duplicate_fraud}</strong> 筆）。本實驗保留全部 ${fmtInt(eda.total_rows)} 筆原始資料，以便與文獻基準直接比較。
    `;

    // SVG Grouped Bar Chart for PR-AUC across 10 models
    (function renderPrAucChart() {
      const models = [...new Set(DATA.results.map(r => r.Model))];
      const byModel = {};
      models.forEach(m => { byModel[m] = {}; });
      DATA.results.forEach(r => { byModel[r.Model][r.Strategy] = r["PR-AUC"]; });
      models.sort((x, y) => {
        const mx = (byModel[x].Original + byModel[x].SMOTE + byModel[x].ADASYN) / 3;
        const my = (byModel[y].Original + byModel[y].SMOTE + byModel[y].ADASYN) / 3;
        return my - mx;
      });
      const W = 1040, H = 360, padL = 50, padR = 20, padT = 18, padB = 82;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const groupW = plotW / models.length;
      const barW = Math.min(20, (groupW - 18) / 3);
      const colors = { Original: "#2563eb", SMOTE: "#10b981", ADASYN: "#8b5cf6" };
      const strats = ["Original", "SMOTE", "ADASYN"];

      let grid = "";
      for (let t = 0; t <= 1.001; t += 0.2) {
        const y = padT + plotH * (1 - t);
        grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1" />`;
        grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${t.toFixed(1)}</text>`;
      }
      let bars = "";
      models.forEach((m, i) => {
        const gx = padL + i * groupW + (groupW - barW * 3 - 4) / 2;
        strats.forEach((s, j) => {
          const val = byModel[m][s];
          const bh = Math.max(1, val * plotH);
          const x = gx + j * (barW + 2);
          const y = padT + plotH - bh;
          bars += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${colors[s]}"><title>${m} | ${s}: PR-AUC = ${val.toFixed(4)}</title></rect>`;
        });
        const lx = padL + i * groupW + groupW / 2;
        bars += `<text x="${lx}" y="${padT + plotH + 18}" text-anchor="end" transform="rotate(-28 ${lx} ${padT + plotH + 18})" font-size="11.5" font-weight="600" fill="#334155">${m}</text>`;
      });
      document.getElementById("prAucBarChart").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" style="width:100%; min-width:680px; height:auto;">
          ${grid}${bars}
        </svg>`;
    })();

    // ---------- TAB 2: 30 Model Comparison ----------
    const COLS = [
      { key: "_rank", label: "#", num: false, sortable: false },
      { key: "Model", label: "演算法", num: false, sortable: true },
      { key: "Strategy", label: "採樣方式", num: false, sortable: true },
      { key: "PR-AUC", label: "PR-AUC", num: true, sortable: true, bar: "#2563eb" },
      { key: "ROC-AUC", label: "ROC-AUC", num: true, sortable: true, bar: "#0ea5e9" },
      { key: "F1", label: "F1", num: true, sortable: true, bar: "#10b981" },
      { key: "Precision", label: "Precision", num: true, sortable: true },
      { key: "Recall", label: "Recall", num: true, sortable: true },
      { key: "TP", label: "TP", num: true, sortable: true },
      { key: "FP", label: "FP", num: true, sortable: true },
      { key: "FN", label: "FN", num: true, sortable: true },
      { key: "TN", label: "TN", num: true, sortable: true },
      { key: "Train_Time_s", label: "訓練(s)", num: true, sortable: true },
      { key: "Predict_Time_s", label: "推論(s)", num: true, sortable: true },
      { key: "Total_Time_s", label: "總耗時(s)", num: true, sortable: true },
    ];

    let state = { strategy: "ALL", search: "", sortKey: "PR-AUC", sortDir: "desc" };

    function renderModelsHead() {
      document.getElementById("modelsTableHead").innerHTML = COLS.map(c => {
        if (!c.sortable) return `<th class="${c.num ? 'num' : ''}">${c.label}</th>`;
        const active = state.sortKey === c.key;
        const arrow = active ? (state.sortDir === "asc" ? " ▲" : " ▼") : " ⇅";
        return `<th class="sortable ${c.num ? 'num' : ''} ${active ? 'sort-active' : ''}" data-key="${c.key}">${c.label}<span style="font-size:10px;opacity:${active?1:.4}">${arrow}</span></th>`;
      }).join("");
      document.querySelectorAll("#modelsTableHead th.sortable").forEach(th => {
        th.addEventListener("click", () => {
          const k = th.dataset.key;
          if (state.sortKey === k) {
            state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
          } else {
            state.sortKey = k;
            state.sortDir = (k === "Model" || k === "Strategy") ? "asc" : "desc";
          }
          renderModelsTable();
        });
      });
    }

    function getFilteredSortedRows() {
      const q = state.search.trim().toLowerCase();
      let rows = DATA.results.filter(r => {
        if (state.strategy !== "ALL" && r.Strategy !== state.strategy) return false;
        if (q && !(`${r.Model} ${r.Strategy}`.toLowerCase().includes(q))) return false;
        return true;
      });
      const k = state.sortKey;
      const mult = state.sortDir === "asc" ? 1 : -1;
      rows.sort((a, b) => {
        if (typeof a[k] === "string") return a[k].localeCompare(b[k]) * mult;
        return (Number(a[k]) - Number(b[k])) * mult;
      });
      return rows;
    }

    function renderModelsTable() {
      renderModelsHead();
      const rows = getFilteredSortedRows();
      document.getElementById("filteredCount").textContent = `顯示 ${rows.length} / ${DATA.results.length} 筆`;
      const tbody = document.getElementById("modelsTableBody");
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="${COLS.length}" style="text-align:center;padding:28px;color:var(--subtle)">查無符合條件的模型組合</td></tr>`;
        return;
      }
      tbody.innerHTML = rows.map((r, i) => `
        <tr>
          <td><span class="rank-num ${state.sortKey==='PR-AUC' && state.sortDir==='desc' && state.strategy==='ALL' && !state.search && i < 3 ? 'rank-'+(i+1) : ''}">${i+1}</span></td>
          <td><strong>${esc(r.Model)}</strong></td>
          <td><span class="badge badge-${esc(r.Strategy)}">${esc(r.Strategy)}</span></td>
          <td class="num metric-cell"><strong>${fmt(r["PR-AUC"], 4)}</strong><div class="bar-bg"><div class="bar-fill" style="width:${r["PR-AUC"]*100}%;background:#2563eb"></div></div></td>
          <td class="num metric-cell">${fmt(r["ROC-AUC"], 4)}<div class="bar-bg"><div class="bar-fill" style="width:${r["ROC-AUC"]*100}%;background:#0ea5e9"></div></div></td>
          <td class="num metric-cell">${fmt(r.F1, 4)}<div class="bar-bg"><div class="bar-fill" style="width:${r.F1*100}%;background:#10b981"></div></div></td>
          <td class="num">${fmt(r.Precision, 4)}</td>
          <td class="num">${fmt(r.Recall, 4)}</td>
          <td class="num">${r.TP}</td>
          <td class="num" style="${r.FP > 500 ? 'color:var(--red);font-weight:700' : ''}">${fmtInt(r.FP)}</td>
          <td class="num">${r.FN}</td>
          <td class="num">${fmtInt(r.TN)}</td>
          <td class="num">${fmt(r.Train_Time_s, 2)}</td>
          <td class="num">${fmt(r.Predict_Time_s, 3)}</td>
          <td class="num">${fmt(r.Total_Time_s, 2)}</td>
        </tr>
      `).join("");
    }

    document.querySelectorAll("#strategyFilters .pill").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#strategyFilters .pill").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.strategy = btn.dataset.strategy;
        renderModelsTable();
      });
    });
    document.getElementById("modelSearch").addEventListener("input", e => {
      state.search = e.target.value;
      renderModelsTable();
    });
    document.getElementById("btnExportFiltered").addEventListener("click", () => {
      downloadCsv(getFilteredSortedRows(), `results_${state.strategy.toLowerCase()}.csv`);
    });
    renderModelsTable();

    // ---------- TAB 3: Dimensionality Reduction ----------
    document.getElementById("pca95Text").textContent = DATA.dr_meta.pca_variance.k_95pct;
    const top3Rows = sortedByPr.slice(0, 3);
    document.getElementById("drTop3Cards").innerHTML = top3Rows.map((r, i) => `
      <div class="top3-card rank-card-${i+1}">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="rank-num rank-${i+1}">${i+1}</span>
          <span class="badge badge-${esc(r.Strategy)}">${esc(r.Strategy)}</span>
        </div>
        <h3 style="margin:10px 0 2px;font-size:18px;">${esc(r.Model)}</h3>
        <div style="font-size:12.5px;color:var(--subtle)">訓練時間 ${fmt(r.Train_Time_s, 2)}s · TP=${r.TP} FP=${r.FP} FN=${r.FN}</div>
        <div class="top3-metrics">
          <div><small>PR-AUC</small><b>${fmt(r["PR-AUC"], 4)}</b></div>
          <div><small>ROC-AUC</small><b>${fmt(r["ROC-AUC"], 4)}</b></div>
          <div><small>F1</small><b>${fmt(r.F1, 4)}</b></div>
        </div>
      </div>
    `).join("");

    let drMethod = "ALL";
    function renderFullDr() {
      const rows = DATA.full_dr.filter(r => drMethod === "ALL" || r.Method === drMethod);
      document.getElementById("fullDrBody").innerHTML = rows.map(r => `
        <tr style="${r.Method === 'Baseline' ? 'background:#f8fafc;font-weight:600' : ''}">
          <td><span class="badge badge-${esc(r.Method)}">${esc(r.Method)}</span></td>
          <td class="num">${r.n_components}</td>
          <td><span class="badge badge-${esc(r.Strategy)}">${esc(r.Strategy)}</span></td>
          <td class="num"><strong>${fmt(r["PR-AUC"], 4)}</strong></td>
          <td class="num">${fmt(r["ROC-AUC"], 4)}</td>
          <td class="num">${fmt(r.F1, 4)}</td>
          <td class="num">${fmt(r.Precision, 4)}</td>
          <td class="num">${fmt(r.Recall, 4)}</td>
          <td class="num">${r.TP}</td>
          <td class="num">${fmtInt(r.FP)}</td>
          <td class="num">${r.FN}</td>
          <td class="num">${fmt(r.DR_Fit_Time_s, 2)}</td>
        </tr>
      `).join("");
    }
    document.querySelectorAll("#drMethodFilters .pill").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#drMethodFilters .pill").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        drMethod = btn.dataset.method;
        renderFullDr();
      });
    });
    renderFullDr();

    document.getElementById("subQualityBody").innerHTML = DATA.sub_quality.map(q => `
      <tr>
        <td><span class="badge badge-${esc(q.Method)}">${esc(q.Method)}</span></td>
        <td class="num">${fmt(q.Fit_Time_s, 3)}</td>
        <td class="num"><strong>${fmt(q.Silhouette_Class, 4)}</strong></td>
        <td class="num"><strong>${fmt(q.Trustworthiness_15, 4)}</strong></td>
        <td class="num">${fmt(q.Normalized_Centroid_Dist, 4)}</td>
      </tr>
    `).join("");

    document.getElementById("subModelsBody").innerHTML = DATA.sub_models.map(r => `
      <tr>
        <td><span class="badge badge-${esc(r.Method)}">${esc(r.Method === 'Baseline_30D' ? '30D 基準' : r.Method + ' 2D')}</span></td>
        <td><span class="badge badge-${esc(r.Strategy)}">${esc(r.Strategy)}</span></td>
        <td class="num"><strong>${fmt(r["PR-AUC"], 4)}</strong></td>
        <td class="num">${fmt(r["ROC-AUC"], 4)}</td>
        <td class="num">${fmt(r.F1, 4)}</td>
        <td class="num">${r.TP}</td>
        <td class="num">${r.FP}</td>
      </tr>
    `).join("");

    // ---------- TAB 4: Markdown Docs Renderer (Zero-CDN) ----------
    function renderInline(text) {
      let s = esc(text);
      const codes = [];
      s = s.replace(/`([^`]+)`/g, (_, c) => {
        codes.push(`<code>${c}</code>`);
        return `\x00C${codes.length - 1}\x00`;
      });
      s = s.replace(/\$([^$]+)\$/g, (_, m) => `<code>${m}</code>`);
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
      s = s.replace(/\x00C(\d+)\x00/g, (_, idx) => codes[Number(idx)]);
      return s;
    }

    function renderMarkdown(md) {
      const lines = md.replace(/\r\n/g, "\n").split("\n");
      let html = "";
      let i = 0;
      while (i < lines.length) {
        const line = lines[i];
        // Fenced code block
        if (line.trim().startsWith("```")) {
          const codeLines = [];
          i++;
          while (i < lines.length && !lines[i].trim().startsWith("```")) {
            codeLines.push(lines[i]);
            i++;
          }
          i++;
          const codeText = codeLines.join("\n");
          html += `<div class="code-block"><button class="copy-btn" type="button">複製</button><pre><code>${esc(codeText)}</code></pre></div>`;
          continue;
        }
        // Display math $$ ... $$
        if (line.trim().startsWith("$$")) {
          if (line.trim().endsWith("$$") && line.trim().length > 4) {
            html += `<div class="math-block">${esc(line.trim().slice(2, -2).trim())}</div>`;
            i++;
            continue;
          }
          const mLines = [];
          i++;
          while (i < lines.length && !lines[i].trim().startsWith("$$")) {
            mLines.push(lines[i]);
            i++;
          }
          i++;
          html += `<div class="math-block">${esc(mLines.join("\n"))}</div>`;
          continue;
        }
        // Blank
        if (!line.trim()) { i++; continue; }
        // Heading
        const hMatch = line.match(/^(#{1,3})\s+(.*)$/);
        if (hMatch) {
          const lvl = hMatch[1].length;
          html += `<h${lvl}>${renderInline(hMatch[2])}</h${lvl}>`;
          i++;
          continue;
        }
        // Blockquote
        if (line.trim().startsWith(">")) {
          const qLines = [];
          while (i < lines.length && lines[i].trim().startsWith(">")) {
            qLines.push(lines[i].trim().replace(/^>\s?/, ""));
            i++;
          }
          html += `<blockquote>${qLines.map(renderInline).join("<br>")}</blockquote>`;
          continue;
        }
        // Table
        if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]+\s*$/.test(lines[i + 1])) {
          const parseRow = row => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
          const headers = parseRow(line);
          i += 2;
          const bodyRows = [];
          while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
            bodyRows.push(parseRow(lines[i]));
            i++;
          }
          html += `<div class="table-wrap"><table><thead><tr>${headers.map(h => `<th>${renderInline(h)}</th>`).join("")}</tr></thead><tbody>${bodyRows.map(r => `<tr>${r.map(c => `<td>${renderInline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
          continue;
        }
        // Lists
        if (/^\s*[-*]\s+/.test(line)) {
          const items = [];
          while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
            items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
            i++;
          }
          html += `<ul>${items.map(it => `<li>${renderInline(it)}</li>`).join("")}</ul>`;
          continue;
        }
        if (/^\s*\d+\.\s+/.test(line)) {
          const items = [];
          while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
            items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
            i++;
          }
          html += `<ol>${items.map(it => `<li>${renderInline(it)}</li>`).join("")}</ol>`;
          continue;
        }
        // Paragraph
        const pLines = [];
        while (i < lines.length && lines[i].trim() && !lines[i].trim().startsWith("```") && !lines[i].trim().startsWith("#") && !lines[i].trim().startsWith(">") && !lines[i].trim().startsWith("$$") && !/^\s*[-*]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i])) {
          pLines.push(lines[i]);
          i++;
        }
        html += `<p>${pLines.map(renderInline).join("<br>")}</p>`;
      }
      return html;
    }

    const docNavList = document.getElementById("docNavList");
    const docContent = document.getElementById("docContent");
    const docMetaTitle = document.getElementById("docMetaTitle");
    const docRawLink = document.getElementById("docRawLink");

    function selectDoc(modelKey) {
      const d = DATA.docs.find(x => x.model === modelKey) || DATA.docs[0];
      docNavList.querySelectorAll(".doc-item").forEach(b => b.classList.toggle("active", b.dataset.model === d.model));
      docMetaTitle.innerHTML = `檔案：<code>algorithms/${esc(d.filename)}</code> · 最佳策略：<strong>${esc(d.best_strategy)}</strong> (PR-AUC ${d.best_pr_auc.toFixed(4)})`;
      docRawLink.href = d.raw_url;
      docContent.innerHTML = renderMarkdown(d.markdown);
      docContent.querySelectorAll(".copy-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const text = btn.nextElementSibling.innerText;
          navigator.clipboard.writeText(text).then(() => {
            btn.textContent = "已複製 ✓";
            setTimeout(() => btn.textContent = "複製", 1600);
          });
        });
      });
    }

    docNavList.innerHTML = DATA.docs.map(d => `
      <button class="doc-item" data-model="${esc(d.model)}" type="button">
        <span class="doc-item-name">${esc(d.model)}<span class="doc-item-zh">${esc(d.zh)}</span></span>
        <span class="doc-item-score">${d.best_pr_auc.toFixed(3)}</span>
      </button>
    `).join("");
    docNavList.querySelectorAll(".doc-item").forEach(btn => btn.addEventListener("click", () => selectDoc(btn.dataset.model)));
    selectDoc(DATA.docs[0].model);
  </script>
</body>
</html>
"""


def main() -> None:
    payload = load_payload()
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    out_path = DOCS_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"  results rows: {len(payload['results'])}")
    print(f"  full_dr rows: {len(payload['full_dr'])}")
    print(f"  sub_models rows: {len(payload['sub_models'])}")
    print(f"  algorithm docs: {len(payload['docs'])}")


if __name__ == "__main__":
    main()
