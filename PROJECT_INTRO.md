# TTMATCH 桌球下一拍預測

###### tags: `data-science` `kaggle` `time-series` `lightgbm` `transformer`

[TOC]

## 專案簡介

這是「資料科學導論」課堂 Kaggle 競賽 [TTMATCH](https://www.kaggle.com/competitions/introduction-to-data-science-competition-ttmatch) 的解法。給定一個桌球回合（rally）已發生的前幾拍，預測接下來會發生什麼。

| 預測目標 | 意義 | 類別 | 指標 | 權重 |
|---|---|---|---|---:|
| `actionId` | 下一拍球種 | 0–14 | Macro-F1 | 0.4 |
| `pointId` | 下一拍落點 | 0–9 | Macro-F1 | 0.4 |
| `serverGetPoint` | 發球方是否贏得此回合 | 機率 | AUC | 0.2 |

:::info
總分公式 `0.4 × action + 0.4 × point + 0.2 × AUC` 沿用同題 AI CUP 2026 原賽的設定，本專案的 CV 都以此計算。
:::

- **程式碼：** [`data-science.ipynb`](https://github.com/1syuju/data_science_competition/blob/main/data-science.ipynb)
- **提交檔：** [`exp_output/`](https://github.com/1syuju/data_science_competition/tree/main/exp_output)

## 資料

| 資料集 | 擊球數 | 回合數 | 比賽場數 |
|---|---:|---:|---:|
| train | 84,707 | 14,995 | 216 |
| test | 5,668 | 1,845 | 79 |

有兩個特性決定了驗證方式：

1. **train 和 test 的比賽完全不重疊**，所以交叉驗證必須依 `match` 分組，否則分數會過於樂觀。
2. **test 的回合多半很短**，已知拍數的中位數只有 2 拍，比 train 的完整回合短很多，所以評估時要讓長度分佈和 test 一致。

## 方法（v9）

```mermaid
graph LR
  A[原始擊球資料] --> B[前綴特徵]
  A --> C[擊球序列]
  B --> D[LightGBM / XGBoost / CatBoost]
  C --> E[Transformer / GRU]
  D --> F[貪婪集成]
  E --> F
  F --> G[Macro-F1 決策規則]
  G --> H[提交檔]
```

### 1. 樣本與特徵

每個回合展開成多筆「看完第 t 拍，預測第 t+1 拍」的樣本，特徵只使用第 1 到 t 拍可得的資訊。

- **擊球內容：** 最近幾拍與發球的球種、落點、旋轉、力道、持拍手、站位
- **比分情境：** 轉換成發球方視角的比分、比分差、局點、deuce
- **累積統計：** 目前為止的進攻、控球、防守次數與進攻比例
- **選手：** 下一拍擊球者的 ID

訓練時也加入 test 內部已觀測到的「第 i 拍 → 第 i+1 拍」轉移。這些資料不含任何答案，還能讓模型認識 test 的選手。

### 2. 模型

| 模型 | 特色 |
|---|---|
| LightGBM、XGBoost、CatBoost | 使用上述表格特徵，各任務分開訓練 |
| Transformer、GRU | 讀取整個序列，同時預測三個目標，只能看到當下以前的擊球 |
| `gru_pemb` | GRU 加上選手 ID 嵌入，訓練時隨機遮蔽 ID，以應付沒看過的選手 |
| `gru_mirror` | GRU 加上左右鏡像資料增強 |

### 3. 驗證

1. 依 `match` 分組做 5-fold，產生每個模型的 OOF 預測。
2. 每個回合依 test 的長度分佈抽一個前綴，重複 5 次取平均。
3. 決策規則在一半的比賽上調參，在另一半評估，兩半互換。

### 4. Macro-F1 決策規則

Macro-F1 對每個類別一視同仁，直接取機率最大的類別會忽略稀有類別，所以預測時改用：

$$\hat{y} = \arg\max_c \left[ \alpha \log p_c + w_c \right]$$

其中 $\alpha$ 是溫度，$w_c$ 是各類別的偏置，兩者都用 OOF 調整。

### 5. 集成

每個任務各自做貪婪前向選擇：從最佳的單一模型開始，每輪加入讓分數提升最多的模型，提升不足就停止。

| 任務 | 留下的模型與權重 |
|---|---|
| action | Transformer 0.42、`gru_pemb` 0.30、LightGBM 0.28 |
| point | LightGBM 0.60、`gru_pemb` 0.24、`gru_mirror` 0.16 |
| winner | CatBoost 0.38、XGBoost 0.26、LightGBM 0.20、Transformer 0.16 |

## 結果

單一模型的 CV（action 和 point 已套用決策規則）：

| 模型 | action F1 | point F1 | winner AUC | 總分 |
|---|---:|---:|---:|---:|
| Transformer | 0.3809 | 0.1849 | 0.6784 | 0.3620 |
| `gru_pemb` | 0.3801 | 0.2009 | 0.6406 | 0.3605 |
| LightGBM | 0.3687 | 0.1968 | 0.6652 | 0.3592 |
| GRU | 0.3752 | 0.1929 | 0.6561 | 0.3585 |
| XGBoost | 0.3637 | 0.1887 | 0.6831 | 0.3576 |
| CatBoost | 0.3569 | 0.1849 | 0.6855 | 0.3538 |
| `gru_mirror` | 0.3564 | 0.1861 | 0.6437 | 0.3457 |
| **集成（v9_noprog）** | **0.4011** | **0.2024** | **0.6946** | **0.3803** |

:::warning
集成分數含有挑選模型的選擇偏差，可能略為樂觀。CV 和 public leaderboard 的分數來自不同資料，不能直接比較。
:::

### 版本紀錄

| 版本 | 內容 | Public LB |
|---|---|---:|
| baseline | LightGBM，最近 3 拍與選手編號 | 0.338 |
| v3_1 | LightGBM + XGBoost 融合 | 0.34898 |
| v7_phase_tuned | 加入回合階段特徵與權重調整 | 0.34784 |
| 先前最佳 | LightGBM、最近 3 拍、選手編號、對齊 test 拍序的類別權重 | 0.35146 |
| v9_noprog | 樹模型 + 序列模型集成 | 0.38290 |
| v9_prog | 同上，winner 加入比分推移特徵 | 0.41805 |

## 比分推移特徵

同一局下一個可見回合的開局比分，會揭露這段期間雙方各得幾分。如果發球方一分都沒拿到，這個回合就一定是接發方贏，反之亦然。在 train 上，可這樣判定勝方的 2,731 個回合，推論與答案 100% 一致。

加入後 winner AUC 從 0.6946 提升到約 0.8275，總分 CV 達 0.4069。其中 test 有 262 個回合的比分資料異常，只能用不含此特徵的集成，上述 AUC 已模擬這個情況。

:::danger
這個特徵是用 test 其他回合的比分反推勝負，屬於資料結構上的漏洞，不是真正從擊球內容預測。因此另外輸出 `submission_v9_prog.csv`，是否使用需依競賽規則決定。
:::

## 如何執行

開啟 `data-science.ipynb`，執行資料讀取那一格，再執行「方法競技場」區段的所有格子。程式會自動判斷資料位置（Kaggle、Colab 或本機的 `dataset/`）。

- **輸出檔名：** 由 `VERSION` 變數控制，例如 `submission_v9_noprog.csv`
- **執行時間：** 在 RTX 4050 筆電上訓練約 1 小時
- **裝置：** 序列模型、XGBoost、CatBoost 會自動使用 GPU，LightGBM 使用 CPU
- **快取：** OOF 預測會存起來，重跑時只補沒跑過的模型

## 參考資料

- [0000workjason](https://github.com/0000workjason/aicup2026-tabletennis-prediction)（AI CUP 2026 第 3 名）：特徵、LightGBM、序列模型、決策規則
- [jabir95tsai](https://github.com/jabir95tsai/pingpong_aicup_2026)（第 22 名）：鏡像增強
- [lucas6028](https://github.com/lucas6028/AI_CUP_2026_Table_Tennis_Prediction)：XGBoost、CatBoost
