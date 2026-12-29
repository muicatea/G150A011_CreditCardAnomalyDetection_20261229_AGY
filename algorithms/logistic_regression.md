# Logistic Regression（邏輯迴歸）

## 1. 演算法原理

邏輯迴歸是一種經典的線性廣義線性模型（GLM），透過 Sigmoid 函數將線性組合映射到 $[0, 1]$ 機率區間，用以估計交易屬於詐欺（`Class = 1`）的條件機率：

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$

訓練過程使用最大概似估計（等同於最小化二元交叉熵損失函數），並預設加入 L2 正則化以防止權重過度膨脹：

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^N \left[y_i \log p_i + (1 - y_i)\log(1 - p_i)\right] + \frac{1}{2C}\|\mathbf{w}\|_2^2$$

## 2. 在信用卡詐欺偵測中的特性

- **優點**：訓練與推論極快（不到 1.5 秒）、可解釋性高（係數直接反映各特徵對對數勝算比的貢獻）、輸出機率在原始分佈下校準良好。
- **缺點**：決策邊界為線性超平面，難以捕捉特徵間的高階非線性交互作用。
- **不平衡資料的關鍵現象**：SMOTE / ADASYN 將訓練集強制平衡為 1:1 後，會大幅改變模型的先驗機率 $\log\frac{P(y=1)}{P(y=0)}$（平移截距 $b$）。在維持預設閾值 `0.5` 時，Recall 雖大增至 `0.9184`，但大量正常交易被誤判為詐欺（FP 暴增），導致 Precision 與 F1 崩跌。

## 3. 本實驗設定與程式碼

為防止資料洩漏，先進行分層切分（80/20），僅在訓練集上擬合 `StandardScaler` 與採樣器（`SMOTE` / `ADASYN`）。

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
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

    model = LogisticRegression(
        max_iter=1000,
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
| Original | **0.7414** | 0.9605 | **0.7168** | **0.8267** | 0.6327 | 62 | **13** | 36 | 56,851 | 0.21 | 0.002 |
| SMOTE | 0.7245 | 0.9708 | 0.1088 | 0.0578 | **0.9184** | **90** | 1,467 | **8** | 55,397 | 1.20 | 0.004 |
| ADASYN | 0.7304 | **0.9734** | 0.0366 | 0.0187 | **0.9184** | **90** | 4,731 | **8** | 52,133 | 1.22 | 0.004 |

## 5. 結果分析與實務建議

- **Original 表現最均衡**：在 `0.5` 閾值下擁有最佳 PR-AUC（`0.7414`）與 F1（`0.7168`），僅 13 筆誤報，適合作為極速基準線（Baseline）。
- **SMOTE / ADASYN 提升排序但破壞閾值**：ROC-AUC 從 `0.9605` 提升至 `0.9708` / `0.9734`，Recall 從 `0.6327` 飆升至 `0.9184`（僅漏抓 8 筆），但誤報分別暴增至 1,467 與 4,731 筆。特別是 **ADASYN** 在邊界樣本周邊大量生成合成正類，使線性決策邊界大幅向正常類偏移。
- **改進方向**：若使用過採樣，務必在驗證集上重新最佳化分類閾值（Threshold Tuning）或進行機率校準（Platt Scaling），或改用 `class_weight="balanced"` 並搭配 PR 曲線選閾值。
