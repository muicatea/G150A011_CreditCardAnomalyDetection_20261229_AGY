# XGBoost（Extreme Gradient Boosting，極限梯度提升）

## 1. 演算法原理

XGBoost 是最具代表性的工程化二階梯度提升樹演算法。它對目標函數進行**二階泰勒展開**，並直接將樹的複雜度（葉節點數 $T$ 與葉權重 L2 範數）寫進正則化項：

$$\mathcal{L}^{(t)} \approx \sum_{i=1}^N \left[g_i f_t(\mathbf{x}_i) + \frac{1}{2}h_i f_t(\mathbf{x}_i)^2\right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$

其中 $g_i$ 與 $h_i$ 分別為一階與二階梯度。本實驗採用 `tree_method="hist"`，結合直方圖加速、L2 正則化與多核心平行運算，兼具極高速度與穩健泛化能力。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：
  - 在三種採樣策略上 PR-AUC **全部超過 `0.844`**，是唯一能與 `ExtraTrees` / `RandomForest` 並駕齊驅的 Boosting 模型！
  - 訓練速度極快（6.4–10.0 秒，比 Random Forest 快 6–10 倍）。
  - 內建 L2 正則化（`reg_lambda`）與 `min_child_weight` 限制，使其在 `Original` 極端不平衡下仍未像 `HistGradientBoosting` / `LightGBM` 預設參數那樣崩盤。
- **缺點**：在 SMOTE / ADASYN 下，預設 `0.5` 閾值會讓 Precision 明顯下降（`0.9286` → `0.6000` / `0.5385`），需要重新調整閾值才能發揮高 PR-AUC 的潛力。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42

df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"]).to_numpy(dtype=np.float64)
y = df["Class"].to_numpy(dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

samplers = {
    "Original": None,
    "SMOTE": SMOTE(random_state=RANDOM_STATE),
    "ADASYN": ADASYN(random_state=RANDOM_STATE),
}

for strategy, sampler in samplers.items():
    if sampler is None:
        X_res, y_res = X_train_scaled, y_train
    else:
        X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_res, y_res)

    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_proba >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"{strategy:8s} | PR-AUC={average_precision_score(y_test, y_proba):.4f} "
        f"ROC-AUC={roc_auc_score(y_test, y_proba):.4f} "
        f"F1={f1_score(y_test, y_pred):.4f} "
        f"P={precision_score(y_test, y_pred):.4f} "
        f"R={recall_score(y_test, y_pred):.4f} "
        f"TP={tp} FP={fp} FN={fn}"
    )
```

## 4. 實際實驗結果（取自 `results.csv`）

| Strategy | PR-AUC | ROC-AUC | F1 | Precision | Recall | TP | FP | FN | TN | 訓練時間 (s) | 推論時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original | 0.8443 | 0.9611 | **0.8571** | **0.9286** | 0.7959 | 78 | **6** | 20 | 56,858 | **6.43** | 0.042 |
| SMOTE | **0.8650** | **0.9796** | 0.7059 | 0.6000 | **0.8571** | **84** | 56 | **14** | 56,808 | 10.02 | 0.046 |
| ADASYN | 0.8458 | 0.9793 | 0.6614 | 0.5385 | **0.8571** | **84** | 72 | **14** | 56,792 | 7.50 | 0.043 |

## 5. 結果分析與實務建議

- **整體表現極強且速度飛快**：`XGBoost | SMOTE` 位居全場 30 組 **PR-AUC 第 6 名（`0.8650`）**、**ROC-AUC 第 2 名（`0.9796`）**，且抓到 84 筆詐欺（超越 ExtraTrees 的 83 筆），訓練僅需 **10.02 秒**！
- **閾值效應清晰可見**：`XGBoost | Original` 在 `0.5` 閾值下 F1 高達 `0.8571`（僅 6 筆誤報），而 `XGBoost | SMOTE` 因過採樣提升正類先驗機率，在 `0.5` 下 FP 升至 56 筆（F1 降至 `0.7059`）；若將閾值依驗證集 PR 曲線提高，F1 預期可進一步反超 `Original`。
- **實務建議**：可嘗試 `scale_pos_weight`、降低 `learning_rate` 搭配早停（Early Stopping）、或對 `subsample` / `colsample_bytree` 做超參數搜尋，是極適合高吞吐線上詐欺偵測系統的引擎。
