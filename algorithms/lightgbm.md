# LightGBM（Light Gradient Boosting Machine）

## 1. 演算法原理

LightGBM 是微軟開發的高效梯度提升框架，針對大規模資料導入三項關鍵最佳化：
1. **直方圖演算法**：將連續特徵離散化分箱，降低記憶體佔用與分裂尋找時間。
2. **Leaf-wise（葉子優先）生長策略**：不同於 XGBoost 預設的 Depth-wise（逐層生長），LightGBM 每次挑選**整體損失下降最大**的葉節點分裂，相同葉數下訓練誤差收斂更快。
3. **GOSS / EFB**：透過梯度單邊採樣與互斥特徵捆綁進一步加速。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：訓練與推論極快（2.5–6.2 秒）；搭配過採樣後效能大幅躍升（`ADASYN` 達 PR-AUC `0.8227`，`SMOTE` 達 F1 `0.7650`）。
- **缺點**：**Leaf-wise 策略加上預設無正則化（`reg_lambda=0`, `num_leaves=31`, `learning_rate=0.1`, `n_estimators=200`）在極端不平衡的 `Original` 分佈上非常容易嚴重過擬合與梯度崩壞**（僅 394 筆正類容易在深葉節點造成極端機率更新），這也是本實驗 `LightGBM | Original` 明顯落後 `XGBoost | Original` 的主因。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from lightgbm import LGBMClassifier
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

    model = LGBMClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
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
| Original | 0.3523 | 0.7752 | 0.5824 | 0.6310 | 0.5408 | 53 | **31** | 45 | 56,833 | **2.51** | 0.231 |
| SMOTE | 0.7894 | **0.9600** | **0.7650** | **0.6975** | **0.8469** | **83** | 36 | **15** | 56,828 | 6.25 | 0.322 |
| ADASYN | **0.8227** | 0.9221 | 0.7330 | 0.6585 | 0.8265 | 81 | 42 | 17 | 56,822 | 5.07 | 0.300 |

## 5. 結果分析與實務建議

- **過採樣戲劇性逆轉表現**：`Original` 在預設參數下 PR-AUC 僅 **`0.3523`**（ROC-AUC `0.7752`、漏抓 45 筆詐欺），但搭配 **SMOTE** 後 PR-AUC 飆升 **+0.437** 至 `0.7894`（F1 `0.7650`，TP=83），搭配 **ADASYN** 更飆升 **+0.470** 至 **`0.8227`**！
- **與 XGBoost 的關鍵差異對比**：`XGBoost` 預設具有 `reg_lambda=1.0` 且採 Depth-wise 生長，因此在 `Original` 上穩定得多（`0.8443` vs `0.3523`）；`LightGBM` 預設無 L2 正則化（`reg_lambda=0.0`）且採 Leaf-wise 生長，在 0.17% 正類的極端不平衡訓練集上極易對極少數正類異常樣本過擬合爆炸。
- **改進方向**：實務使用 LightGBM 處理信用卡詐欺時，**切勿直接使用預設參數**，務必加上 `learning_rate=0.01~0.03`、`reg_lambda=1~10`、`min_child_samples=50~100`、限制 `num_leaves=15`、`colsample_bytree=0.8`，並使用早停機制（`early_stopping`）監控驗證集 `average_precision`。
