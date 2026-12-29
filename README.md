# G150A011 Credit Card Anomaly Detection

針對 Kaggle `creditcard.csv`（284,807 筆交易、492 筆詐欺，比例 0.1727%）執行 **10 種機器學習模型 × 3 種採樣策略（Original、SMOTE、ADASYN）= 30 組完整實驗**，並對 PR-AUC 前 3 名進行 **PCA、UMAP、t-SNE** 降維比較。

- **線上互動式報告網站（GitHub Pages）**：https://muicatea.github.io/G150A011_CreditCardAnomalyDetection_20261229_AGY/

## 專案結構

```text
.
├── docs/
│   ├── index.html              # 繁體中文互動式靜態網站（無外部 CDN 依賴）
│   └── figures/                # EDA 與降維視覺化圖表（6 張 PNG）
├── algorithms/                 # 10 種模型原理、程式碼與實測結果 Markdown
├── dr_results/                 # 降維與 EDA 統計結果（CSV / JSON）
├── figures/                    # 實驗腳本原始輸出圖表
├── results.csv                 # 30 組實驗完整指標（每完成一組即時寫入）
├── dimension_reduction.md      # PCA / UMAP / t-SNE 降維實驗報告
├── run_experiments.py          # 30 組模型訓練與評估腳本（防資料洩漏）
├── dimension_reduction.py      # 降維實驗與繪圖腳本
├── build_site.py               # 從真實結果自動建置 docs/index.html
├── requirements.txt            # Python 套件清單
└── .gitignore                  # 排除 creditcard.csv 與 .venv/
```

## PR-AUC 前 3 名摘要（取自 `results.csv`）

| 排名 | Model | Strategy | PR-AUC | ROC-AUC | F1 | Precision | Recall | TP | FP | FN | 訓練時間 (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | ExtraTrees | SMOTE | 0.8766 | 0.9826 | 0.8737 | 0.9022 | 0.8469 | 83 | 9 | 15 | 25.04 |
| 2 | ExtraTrees | Original | 0.8762 | 0.9577 | 0.8913 | 0.9535 | 0.8367 | 82 | 4 | 16 | 12.84 |
| 3 | ExtraTrees | ADASYN | 0.8740 | 0.9574 | 0.8783 | 0.9121 | 0.8469 | 83 | 8 | 15 | 25.99 |

## 重現方式

> 因檔案大小與授權規範，本儲存庫排除 `creditcard.csv` 與 `.venv/`。請自 Kaggle 下載 `creditcard.csv` 放置於專案根目錄後執行：

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py
.\.venv\Scripts\python.exe dimension_reduction.py
.\.venv\Scripts\python.exe build_site.py
```

## 防資料洩漏原則

1. 先進行 **80/20 分層切分**（`stratify=y, random_state=42`）。
2. `StandardScaler`、`SMOTE`、`ADASYN` 與降維轉換器（`PCA` / `UMAP`）皆**僅在訓練集上 `fit`**。
3. 測試集維持原始不平衡分佈（56,962 筆交易，98 筆詐欺）。
