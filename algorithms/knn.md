# KNN（K-Nearest Neighbors，K 近鄰演算法）

## 1. 演算法原理

KNN 屬於**非參數、惰性學習（Lazy Learning）**演算法，訓練階段幾乎不建立顯式模型，僅儲存訓練樣本；推論時對每個測試樣本 $\mathbf{x}$ 計算其與所有訓練樣本的距離（預設歐氏距離），選出最近的 $k$ 個鄰居，以多數決或鄰居比例作為類別機率：

$$P(y=1 \mid \mathbf{x}) = \frac{1}{k}\sum_{i \in \mathcal{N}_k(\mathbf{x})} \mathbb{I}(y_i = 1)$$

由於完全依賴距離計算，特徵**標準化（`StandardScaler`）**極其關鍵，否則數值範圍較大的 `Time`（0–172,792）與 `Amount`（0–25,691）會主導距離。

## 2. 在信用卡詐欺偵測中的特性

- **優點**：無需訓練時間、能自然捕捉局部非線性群聚；在 `Original` 分佈下詐欺樣本通常集中在特定局部區域，因此 Precision 與 F1 表現相當亮眼。
- **缺點**：推論複雜度高（$\mathcal{O}(N_{\text{train}} \cdot N_{\text{test}} \cdot D)$）；對高維稀疏空間（維度災難）與過採樣產生的合成噪點極度敏感。本實驗在 30 維密集資料上採用 `algorithm="brute"` 搭配多核心 BLAS 運算，避免 KD-Tree 在高維度的效能退化。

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
from sklearn.neighbors import KNeighborsClassifier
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

    model = KNeighborsClassifier(
        n_neighbors=5,
        algorithm="brute",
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
| Original | **0.8414** | 0.9437 | **0.8587** | **0.9186** | 0.8061 | 79 | **7** | 19 | 56,857 | 0.02 | **16.31** |
| SMOTE | 0.5847 | **0.9484** | 0.5831 | 0.4365 | **0.8776** | **86** | 111 | **12** | 56,753 | 0.02 | 43.01 |
| ADASYN | 0.5765 | **0.9484** | 0.5811 | 0.4343 | **0.8776** | **86** | 112 | **12** | 56,752 | 0.03 | 43.75 |

## 5. 結果分析與實務建議

- **Original 驚人地強（全場第 10 名 PR-AUC）**：在未做過採樣的情況下達到 PR-AUC `0.8414`、F1 `0.8587`（Precision `0.9186`、僅 7 筆誤報），甚至勝過預設參數下的 `HistGradientBoosting` 與 `LightGBM`，反映詐欺交易在標準化特徵空間中具有高度局部群聚性。
- **過採樣明顯傷害 KNN**：SMOTE 與 ADASYN 將訓練資料擴增至約 45.5 萬筆後，不僅推論時間拉長約 2.6 倍（16.3s → 43s+），更因合成詐欺樣本大量填滿邊界附近，造成 PR-AUC 暴跌約 **0.26**（`0.8414` → `0.5847` / `0.5765`），FP 從 7 筆激增至 111–112 筆。
- **改進方向**：實務上若要線上即時偵測，KNN 推論成本過高且難以擴展；若仍需使用，應搭配 `weights="distance"`、調整 `k` 值，並先以近似最近鄰（如 FAISS / HNSW）加速或改用樹模型集成。
