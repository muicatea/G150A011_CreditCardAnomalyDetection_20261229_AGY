# HistGradientBoosting（直方圖梯度提升樹）

## 1. 演算法原理

`HistGradientBoostingClassifier` 是 `scikit-learn` 內建、受 **LightGBM** 啟發的高效梯度提升決策樹（GBDT）。其核心加速機制為**特徵分箱（Histogram Binning）**：

1. 將每個連續特徵離散化為最多 `255` 個整數區間（Bins）。
2. 每棵新樹擬合前一輪對數損失函數的負梯度（殘差），在建樹時只需統計直方圖梯度和（`G`）與海森和（`H`）即可找尋分裂點，大幅降低計算與記憶體成本。
3. 透過 OpenMP 多執行緒平行處理，在數十萬筆資料上僅需數秒即可完成訓練。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：速度極快（`Original` 僅需 **0.53 秒**，比 Random Forest 快 100 倍以上！）、原生支援缺失值與大樣本資料集。
- **缺點**：在**極端不平衡的 `Original` 分佈（正類僅 394 筆）**下，預設 255 箱直方圖加上預設學習率 `0.1`、無正則化限制的分裂策略容易發生數值/梯度過擬合（早期輪數或葉節點受少數樣本主導，導致排序退化），需要過採樣或仔細調整超參數才能發揮實力。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier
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

    model = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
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
| Original | 0.5065 | 0.8069 | **0.6083** | **0.5141** | 0.7449 | 73 | **69** | 25 | 56,795 | **0.53** | 0.012 |
| SMOTE | 0.7495 | 0.9315 | 0.5904 | 0.4624 | 0.8163 | 80 | 93 | 18 | 56,771 | 5.15 | 0.188 |
| ADASYN | **0.8169** | **0.9651** | 0.5030 | 0.3578 | **0.8469** | **83** | 149 | **15** | 56,715 | 4.74 | 0.146 |

## 5. 結果分析與實務建議

- **過採樣大幅救回直方圖提升樹的排序能力**：在 `Original` 下，PR-AUC 僅 `0.5065`（ROC-AUC `0.8069`）；加入 **SMOTE** 後 PR-AUC 躍升 **+0.243** 至 `0.7495`，加入 **ADASYN** 更躍升 **+0.310** 至 **`0.8169`**（ROC-AUC 達 `0.9651`、TP=83）！
- **為什麼會有這麼大的反差？**：當訓練集極度不平衡（0.17% 正類）且無早停驗證集/L2 正則化控制時，單純直方圖 GBDT（與 `LightGBM` 預設參數類似）極容易在葉節點出現極端海森值並過擬合訓練集少數正類；過採樣讓直方圖中的正負樣本統計量更穩定。
- **改進方向**：在 `Original` 分佈上應調高 `l2_regularization`、降低 `learning_rate`（如 `0.03`）、增大 `min_samples_leaf`、設定 `early_stopping=True`（或改用 `XGBoost` 搭配 `max_delta_step=1`）。
