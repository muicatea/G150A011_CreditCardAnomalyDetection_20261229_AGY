# Extra Trees（Extremely Randomized Trees，極端隨機樹）

## 1. 演算法原理

Extra Trees 是 Random Forest 的更高度隨機化變體，同樣屬於 Bagging 類集成樹模型，但有兩個關鍵差異：
1. **不進行 Bootstrap 抽樣**：預設使用完整訓練集建立每棵樹（`bootstrap=False`），降低偏差。
2. **完全隨機的切分閾值**：每個節點分裂時，針對隨機抽出的候選特徵，不再費時搜尋最佳切分點，而是**隨機產生切分閾值**，再從中挑出不純度下降最多的那一個。

這讓單棵樹之間更不相關（進一步壓低變異數），同時省去大量排序與枚舉成本，使訓練速度大幅快於 Random Forest。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：
  - **本實驗全場總冠軍（包辦 PR-AUC 前 3 名！）**，且對 `Original`、`SMOTE`、`ADASYN` 三種採樣策略都展現極強的穩定性。
  - 隨機切分閾值相當於天然的平滑正則化，在極端不平衡的連續特徵（如 V1–V28）上不容易過度追逐少數雜訊點。
  - 訓練速度比 Random Forest **快約 4 倍**（12.8s vs 58.3s）。
- **缺點**：可解釋性低於單棵樹；若資料中存在大量完全無關的噪音特徵，隨機切分可能會稀釋有效分裂機率。

## 3. 本實驗設定與程式碼

```python
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.ensemble import ExtraTreesClassifier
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

    model = ExtraTreesClassifier(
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

| Strategy | 總排名 (PR-AUC) | PR-AUC | ROC-AUC | F1 | Precision | Recall | TP | FP | FN | TN | 訓練時間 (s) | 推論時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SMOTE | **#1** | **0.8766** | **0.9826** | 0.8737 | 0.9022 | **0.8469** | **83** | 9 | **15** | 56,855 | 25.04 | 0.422 |
| Original | **#2** | 0.8762 | 0.9577 | **0.8913** | **0.9535** | 0.8367 | 82 | **4** | 16 | 56,860 | **12.84** | 0.381 |
| ADASYN | **#3** | 0.8740 | 0.9574 | 0.8783 | 0.9121 | **0.8469** | **83** | 8 | **15** | 56,856 | 25.99 | 0.429 |

## 5. 結果分析與實務建議

- **包辦全場 30 組 PR-AUC 前三名**：三種策略的 PR-AUC 全部穩居 `0.8740–0.8766`。
- **SMOTE vs Original 的細微權衡**：
  - `ExtraTrees | SMOTE` 拿下全場最高 **PR-AUC (`0.8766`)** 與全場最高 **ROC-AUC (`0.9826`)**，比 `Original` 多抓到 1 筆詐欺（TP=83 vs 82）。
  - `ExtraTrees | Original` 則以 **F1 (`0.8913`)** 與 **Precision (`0.9535`)** 居冠（56,864 筆正常交易僅誤報 **4 筆**！），且訓練時間只需一半（12.84 秒）。
- **實務建議**：在金融場景中若高度重視極低誤報與快速重訓，`ExtraTrees | Original` 是性價比最高的預設首選；若追求整體風險排序品質，則首選 `ExtraTrees | SMOTE` 並可進一步調整 `n_estimators` 與預測閾值。
