# Decision Tree（決策樹）

## 1. 演算法原理

決策樹（CART）透過遞迴地選擇「使子節點不純度下降最多」的特徵與切分點，將特徵空間分割成許多軸平行超矩形區域。分類任務預設使用**基尼不純度（Gini Impurity）**：

$$G(t) = 1 - \sum_{c \in \{0, 1\}} p_{t,c}^2$$

單棵未剪枝的決策樹會不斷分裂直到葉節點完全純淨（`max_depth=None`），因此能完整記憶訓練資料的複雜規則，但也容易**高度過擬合（高變異數）**。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：完全無需特徵縮放、能直接捕捉非線性交互作用、規則可視化且易於稽核（金融法規友善）。
- **缺點**：
  - 單棵未剪枝樹的**輸出機率幾乎非 0 即 1**，導致 PR 曲線呈階梯狀退化，PR-AUC 遠遜於集成樹模型。
  - 對訓練集微小變化與合成噪點極度敏感，SMOTE / ADASYN 會讓決策樹長出大量追逐合成邊界點的小分支，反而嚴重惡化泛化能力。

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
from sklearn.tree import DecisionTreeClassifier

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

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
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
| Original | **0.5610** | 0.8722 | **0.7487** | **0.7526** | 0.7449 | 73 | **24** | 25 | 56,840 | 20.44 | 0.017 |
| SMOTE | 0.3106 | **0.8918** | 0.5256 | 0.3949 | **0.7857** | **77** | 118 | **21** | 56,746 | 33.57 | 0.012 |
| ADASYN | 0.2319 | 0.8407 | 0.4527 | 0.3384 | 0.6837 | 67 | 131 | 31 | 56,733 | 37.36 | 0.011 |

## 5. 結果分析與實務建議

- **明顯的過擬合與高變異**：雖然 `Original` 達到 F1 `0.7487`，但 PR-AUC 僅 `0.5610`（遠低於集成模型 `0.87+`），原因在於單棵樹的葉節點幾乎都是硬分類（0/1），無法提供細緻的風險排序。
- **SMOTE / ADASYN 大幅惡化單棵決策樹**：加入大量合成樣本後，訓練時間增加 1.6–1.8 倍，而 PR-AUC 分別暴跌至 `0.3106`（SMOTE）與 `0.2319`（ADASYN），誤報暴增超過 5 倍（24 → 118 / 131 筆）。
- **改進方向**：必須限制樹深或葉節點最小樣本數（如 `max_depth`、`min_samples_leaf`、`ccp_alpha` 剪枝），或直接改用 **Random Forest / Extra Trees / GBDT** 透過集成大幅降低變異數。
