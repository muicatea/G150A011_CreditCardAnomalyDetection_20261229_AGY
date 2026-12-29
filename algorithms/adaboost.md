# AdaBoost（Adaptive Boosting，自適應提升演算法）

## 1. 演算法原理

AdaBoost 是最經典的 **Boosting** 集成演算法，透過序列化訓練多棵弱學習器（預設為深度僅 1 的決策樹樁 Decision Stump），每一輪動態調整樣本權重：

1. 計算當前弱分類器的加權錯誤率 $\varepsilon_t$ 與話語權係數 $\alpha_t = \frac{1}{2}\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$。
2. **提高被分錯樣本的權重**、降低分對樣本的權重，迫使下一棵樹專注處理難分類的邊界樣本。
3. 最終以各弱學習器的加權投票輸出分類結果與機率。

> **版本說明**：本環境為 `scikit-learn 1.10.0`，舊版 `algorithm` 參數已移除，直接以 `AdaBoostClassifier(n_estimators=100, random_state=42)` 執行（SAMME 離散提升）。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：在原始分佈下 ROC-AUC 極高（`0.9792`），不易對單純特徵過擬合（決策樹樁極簡單）。
- **缺點**：
  - **全場訓練最慢的模型**：無法跨樹平行運算，且 100 輪加權排序在 45.5 萬筆資料上耗時高達 **235–237 秒**（近 4 分鐘）。
  - **對雜訊與過採樣極為敏感**：SMOTE 與 ADASYN 在邊界生成大量合成詐欺樣本後，AdaBoost 的指數損失會不斷放大難分樣本的權重，導致決策邊界嚴重偏移，FP 從 30 筆暴增至 **1,671（SMOTE）與 4,455（ADASYN）**。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.ensemble import AdaBoostClassifier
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

    model = AdaBoostClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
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
| Original | 0.7243 | **0.9792** | **0.7200** | **0.7059** | 0.7347 | 72 | **30** | 26 | 56,834 | **114.38** | 0.556 |
| SMOTE | **0.7937** | 0.9737 | 0.0958 | 0.0506 | 0.9082 | 89 | 1,671 | 9 | 55,193 | 237.40 | 0.550 |
| ADASYN | 0.5646 | 0.9752 | 0.0392 | 0.0200 | **0.9286** | **91** | 4,455 | **7** | 52,409 | 234.72 | 0.554 |

## 5. 結果分析與實務建議

- **SMOTE 反而提升排序能力（PR-AUC +0.069）**：`AdaBoost | SMOTE` 的 PR-AUC 從 `0.7243` 上升至 **`0.7937`**，代表整體排序品質變好；但受 1:1 平衡先驗影響，`0.5` 閾值下 F1 崩跌至 `0.0958`。
- **ADASYN 嚴重過擬合邊界樣本**：雖然 Recall 衝到全場最高的 **`0.9286`**（TP=91、僅漏抓 7 筆），但誤報暴增至 4,455 筆、PR-AUC 跌至 `0.5646`。
- **實務建議**：現代實務上多已由訓練快 20–40 倍且精度更高的 **`XGBoost` / `LightGBM` / `ExtraTrees`** 取代；若需使用 AdaBoost，務必搭配較低的 `learning_rate`、更強的閾值調整或將基學習器改為 `max_depth=2~3`。
