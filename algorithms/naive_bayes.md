# Naive Bayes（GaussianNB，高斯樸素貝氏）

## 1. 演算法原理

高斯樸素貝氏分類器基於**貝氏定理**與**條件獨立假設**（假設給定類別後各特徵彼此獨立），並假設每個連續特徵服從常態分佈：

$$P(y \mid \mathbf{x}) \propto P(y) \prod_{j=1}^D \frac{1}{\sqrt{2\pi\sigma_{y,j}^2}} \exp\left(-\frac{(x_j - \mu_{y,j})^2}{2\sigma_{y,j}^2}\right)$$

訓練僅需計算每個類別中各特徵的平均值 $\mu_{y,j}$、變異數 $\sigma_{y,j}^2$ 與類別先驗機率 $P(y)$，時間複雜度為線性 $\mathcal{O}(ND)$。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：訓練與推論速度極快（皆小於 0.25 秒）、無需複雜超參數、對少量樣本依然穩定，且在高風險詐欺特徵偏離常態時容易觸發高 Recall。
- **缺點**：
  - 高斯假設與真實交易分佈不符（如 `Amount`、`Time` 及部分 PCA 特徵存在重尾與偏態）。
  - 當測試集中存在極端異常的正常交易時，某些維度的機率密度極低，乘積效果會產生過度自信（Overconfident）的極端預測機率，導致 **Precision 與 PR-AUC 極低**，即使 ROC-AUC 看似很高（`0.96+`）。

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
from sklearn.naive_bayes import GaussianNB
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

    model = GaussianNB()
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
| Original | 0.0824 | 0.9632 | **0.1099** | **0.0588** | 0.8469 | 83 | **1,329** | 15 | 55,535 | 0.10 | 0.035 |
| SMOTE | 0.0874 | **0.9646** | 0.1055 | 0.0561 | 0.8776 | 86 | 1,446 | 12 | 55,418 | 0.23 | 0.036 |
| ADASYN | **0.0902** | 0.9644 | 0.0678 | 0.0353 | **0.8878** | **87** | 2,380 | **11** | 54,484 | 0.20 | 0.037 |

## 5. 結果分析與實務建議

- **ROC-AUC 與 PR-AUC 的經典反差**：三組實驗的 ROC-AUC 皆高達 **`0.963–0.965`**，但 PR-AUC 卻全部低於 **`0.091`**（全場 10 種模型墊底）！這正是極端不平衡資料上「**只看 ROC-AUC 會產生嚴重誤判**」的最佳教材：在 56,864 筆正常交易中產生 1,329 筆誤報時，FPR 僅 `2.3%`（ROC 曲線仍看似漂亮），但對只有 98 筆詐欺的資料而言，Precision 已跌至 `5.88%`。
- **過採樣效果有限**：SMOTE / ADASYN 僅微幅拉高 PR-AUC（`0.0824` → `0.0902`）與 Recall（`0.8469` → `0.8878`），卻讓誤報進一步飆升至 1,446–2,380 筆。
- **實務建議**：不宜單獨用於金融詐欺最終決策；若要嘗試生成式異常偵測，可考慮高斯混合模型（GMM）或先對特徵做 `PowerTransformer`（Yeo-Johnson）使其更接近常態分佈。
