# Random Forest（隨機森林）

## 1. 演算法原理

隨機森林屬於 **Bagging（Bootstrap Aggregating）** 集成學習演算法，同時訓練多棵決策樹並取其平均預測機率：

$$\hat{p}(y=1 \mid \mathbf{x}) = \frac{1}{T}\sum_{t=1}^T \hat{p}_t(y=1 \mid \mathbf{x})$$

它透過兩種隨機性來降低樹之間的相關性，進而大幅降低單棵決策樹的高變異數：
1. **樣本隨機（Bootstrap）**：每棵樹從訓練集中有放回地抽樣。
2. **特徵隨機**：每次節點分裂時，僅從隨機抽取的 $\sqrt{D}$ 個特徵中尋找最佳切分點。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：準確度與穩定性極高、對極端不平衡資料與合成噪點具有極強的耐受性、輸出連續機率排序品質優異、原生支援多核心平行運算。
- **缺點**：在 22.7 萬–45.5 萬筆資料上，每次節點仍需枚舉候選切分點，訓練耗時明顯長於 `ExtraTrees` 與現代直方圖梯度提升樹（`XGBoost` / `LightGBM` / `HistGradientBoosting`）。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.ensemble import RandomForestClassifier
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

    model = RandomForestClassifier(
        n_estimators=100,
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
| Original | **0.8734** | 0.9630 | **0.8743** | **0.9412** | 0.8163 | 80 | **5** | 18 | 56,859 | **58.30** | 0.327 |
| SMOTE | 0.8723 | **0.9685** | 0.8438 | 0.8617 | **0.8265** | **81** | 13 | **17** | 56,851 | 100.08 | 0.284 |
| ADASYN | 0.8627 | 0.9638 | 0.8168 | 0.8387 | 0.7959 | 78 | 15 | 20 | 56,849 | 103.62 | 0.239 |

## 5. 結果分析與實務建議

- **穩定強悍（Original 全場第 4 名 PR-AUC）**：相較於單棵決策樹（`0.5610`），Random Forest 在 `Original` 將 PR-AUC 大幅拉升 +0.312 至 **`0.8734`**，F1 達 `0.8743`，誤報壓低至僅 5 筆。
- **SMOTE / ADASYN 邊際效益不顯著且成本加倍**：訓練時間從 58.3 秒增至 100–104 秒，PR-AUC 卻未超過 `Original`（SMOTE 微跌至 `0.8723`，ADASYN 跌至 `0.8627`），且在 `0.5` 閾值下 FP 從 5 筆增至 13–15 筆。不過 SMOTE 的 ROC-AUC 略升（`0.9685`）且多抓 1 筆詐欺。
- **實務建議**：在 `creditcard.csv` 上 `Original` 已非常優秀，可增加 `n_estimators` 至 200–500 或考慮改用速度更快、PR-AUC 略高的 **`ExtraTrees`**。
