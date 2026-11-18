# TTMATCH：桌球下一拍預測

最終提交為 `submission_v31.csv`，Public LB **0.43153**，交叉驗證（CV）總分 0.4089。

本資料夾只包含重現這份提交所需的程式。本 README 依序說明：方法與流程（第 1 節）、執行方式（第 2 節）、檔案結構（第 3 節）。

---

## 1. 方法與流程

### 1.1 任務與評分

每個 test 回合只提供前幾拍（平均約 3 拍）。對每個回合要預測三項：

- **下一拍的 `actionId`**：15 類。下一拍不會是發球，所以排除發球類別 15–18。
- **下一拍的 `pointId`**：10 類。0 代表出界或回合結束。
- **`serverGetPoint`**：發球方贏得此回合的機率。

總分 = 0.4 × action Macro-F1 + 0.4 × point Macro-F1 + 0.2 × 勝方 AUC。

### 1.2 資料前處理與樣本建構

- **樣本：** 每個 train 回合的每個前綴（第 1..t 拍）都產生一筆樣本，目標是第 t+1 拍。所有特徵只使用第 1..t 拍的資訊。
- **比分視角：** `scoreSelf` 與 `scoreOther` 是擊球者視角，先轉成發球方視角。
- **基本特徵（`FEATURES`）：**
  - 最近三拍的動作、落點、旋轉、力道、正反手、站位。
  - 發球的各項屬性，以及下一拍擊球者的選手 ID。
  - 比分：分差、局點、平分。
  - 前綴內的累計統計：進攻、控制、防守次數，出界、掛網、長球次數，進攻比例。
- **落點專用特徵：**
  - 落點換算成 3×3 格子的列與欄，以及換列、換欄、直線或斜線等幾何特徵。
  - 下一拍擊球者在本回合先前的落點分布。
  - 前綴的動作與落點熵、第 2 和第 3 拍的內容、動作與落點的 n-gram 組合。
- **test 擊球擴增（`USE_TEST_AUG`）：** test 前綴內部已觀測到的「第 i 拍 → 第 i+1 拍」轉移，也加入 action 與 point 模型的訓練資料。這些轉移不包含要預測的那一拍。驗證與 early stopping 仍只用 train。
- **目標編碼：** 序列模型使用選手的目標編碼（player TE），來源是訓練折加上 test 已觀測的擊球；test 回合本身的 TE 只用其他比賽計算，避免自己的標籤洩漏到自己的特徵。

### 1.3 驗證設計

- **切分：** 以比賽（`match`）為單位做 5-fold GroupKFold。
- **early stopping：** 從訓練折內再切出 10% 的比賽，驗證折完全不參與訓練與調參。
- **評估方式模擬 test：**
  - 評估時依 test 的前綴長度分布抽樣（長度對齊）。
  - 把「下一拍擊球者沒出現在 train」的比例調成和 test 相同的 30%。
- **雜訊：** CV 總分的雜訊約 ±0.0015，小於這個幅度的差異視為不顯著。

### 1.4 模型

所有模型都產生 5-fold 的 out-of-fold（OOF）預測與 test 預測，存放在 `exp_output/oof_v31/`。

| 類型 | 模型 | 說明 |
|---|---|---|
| 樹模型 | LightGBM、XGBoost、CatBoost | 同時預測 action、point、勝方；類別權重用溫和的反頻率（指數 0.5） |
| 遮蔽選手 ID 的樹模型 | `lgbm_mask30`、`lgbm_mask60`、`xgb_mask30`、`cat_mask30` | 訓練時隱藏 30% 或 60% 選手的 ID，模擬 test 中沒看過的選手 |
| 分解式落點模型 | `pt_all_fact`、`pt_base_fact` | 把落點拆成「是否結束 × 列 × 欄」三個子模型再相乘 |
| 序列模型 | GRU、Transformer | 輸入整個前綴，多任務輸出 action、point、勝方 |
| 大型序列模型 | `transformer_big_te`、`gru_big` 等 | hidden 256、24 epochs、選手嵌入（訓練時隨機遮蔽 40%）加選手 TE |
| 鏡像擴增 | `gru_big_mirror` 等 | 左右鏡像翻轉落點做資料擴增 |
| 偏重 point 的損失 | `gru_big_point` | 損失權重 action 0.15、point 0.8、勝方 0.05 |

重要的序列模型各訓練 2–4 組 seed，取平均。

### 1.5 集成

action、point、勝方三個任務各自做**貪婪前向集成**：

1. 從 OOF 分數最好的單一模型開始。
2. 每一步在權重格點上挑一個能讓 OOF 分數進步最多的模型加入。
3. 進步小於 5e-4 時停止。

v31 的配方：

| 任務 | 選入的模型與權重 |
|---|---|
| action | `transformer_big_te` 0.51、`lgbm_mask30` 0.219、`gru_big_mirror_note` 0.1、`lgbm_mask60` 0.09、`lgbm` 0.081 |
| point | `gru_big_mirror` 0.324、`pt_all_fact` 0.194、`transformer_big_te` 0.162、`gru_big_point` 0.13、`gru_pemb_d40` 0.1、`pt_base_fact` 0.09 |
| 勝方 | `lgbm` 0.3、`cat_mask30` 0.294、`xgb_mask30` 0.21、`transformer_wide_te` 0.196 |

### 1.6 Macro-F1 決策規則

Macro-F1 不適合直接取最大機率（argmax）。預測改用 argmax(α · log p + w_c)：

- α 與各類別偏移 w_c 在 OOF 上調整，目標是最大化 Macro-F1。
- 評估時用一半資料調參、另一半評分，避免過度樂觀。
- point 的偏移改成依比賽做 bootstrap 抽樣、調整 10 次後取平均，以降低變異。

### 1.7 勝方後驗與落點修正（v12）

資料中有兩個結構：

- 回合最後一拍的 `pointId` 都是 0。
- 回合總拍數的奇偶決定勝方：偶數拍時發球方贏，奇數拍時接發方贏。

本方法利用 test 中**同一局下一個看得到的回合**的比分。

1. **勝方後驗：**
   - 設從本回合到下一個可見回合之間共 n 分，其中本回合發球者拿到 k 分。看不到的回合各以 0.5 的機率計算。
   - 後驗勝負比 = 模型勝負比 × k / (n − k)。
   - 再和含比分推移特徵的 LightGBM 做排名混合（0.7 : 0.3）。
   - 勝方 AUC 從 0.699 提升到 0.811。
2. **落點修正：** 如果下一拍就是最後一拍，勝方由拍數的奇偶決定。因此依勝方證據重新調整 P(`pointId` = 0)，其餘類別等比例正規化，再套用 1.6 節的決策規則。修正強度用 CV 挑選，結果為 0.5。
3. **CV 模擬：** train 依 test 的回合間隔分布，抽樣出「下一個看得到的回合」，讓 train 與 test 的資訊涵蓋率一致（train 0.694、test 0.714）。

> **注意：** 這一步用到 test 其他回合的比分，屬於利用 test 的資料結構，但沒有使用任何標籤。

### 1.8 最終結果

| | action F1 | point F1 | 勝方 AUC | 總分 |
|---|---:|---:|---:|---:|
| CV（5-fold，長度對齊） | 0.3975 | 0.2194 | 0.8107 | 0.4089 |
| Public LB | | | | **0.43153** |

---

## 2. 執行方式

### 2.1 環境

- **測試環境：** Python 3.14.3、Windows 11、NVIDIA RTX 4050 Laptop GPU（CUDA 12.8）。各套件版本見 `requirements.txt`。
- **安裝：**

  ```bash
  pip install -r requirements.txt
  ```

  torch 請依自己的 CUDA 版本安裝，例如 `pip install torch --index-url https://download.pytorch.org/whl/cu128`。沒有 CatBoost 時，程式會自動用 pip 安裝。
- **GPU：** 序列模型、XGBoost、CatBoost 偵測到 GPU 時會自動使用；沒有 GPU 也能執行，但會慢很多。

### 2.2 資料放置

把競賽的三個檔案放到 `dataset/` 資料夾：

```
TTMATCH/
└── dataset/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

在 Kaggle 上執行時，會自動讀取 `/kaggle/input/...` 的資料，不需要搬移。

### 2.3 執行

以下兩種方式結果相同，擇一即可。

**方式 A：Jupyter**

開啟 `data-science.ipynb`，從第一格依序執行到最後一格。

**方式 B：命令列（不需要 Jupyter）**

在 `TTMATCH/` 資料夾下執行：

```bash
python scripts/run_notebook.py --copy submission_v31.csv
```

執行器會依序執行資料讀取格與 `# v11` 之後的所有程式格，並把結果複製到 `exp_output/submission_v31.csv`。

### 2.4 輸出與執行時間

- **提交檔：** `exp_output/submission_v31.csv`，欄位為 `rally_uid, actionId, pointId, serverGetPoint`。
- **模型快取：** `exp_output/oof_v31/`，每個模型一個 `.npz`，內含 OOF 與 test 預測。已存在的模型會直接讀取，不會重新訓練。所以執行中斷後重跑，會從中斷的地方接著做。
- **執行時間：** 在 RTX 4050 上從頭執行約 9–10 小時：
  - 33 個模型的訓練約 8.5 小時，主要是序列模型。
  - 集成與決策規則約 1 小時。
  - 有快取時重跑約 1 小時。
- **重現性：** GPU 運算有非決定性，從頭重新訓練時，提交檔可能有極少數預測和原本的 `submission_v31.csv` 不同。

---

## 3. 檔案結構

```
TTMATCH/
├── README.md               本說明
├── data-science.ipynb      完整程式（最終提交 v31）
├── requirements.txt        套件版本
└── scripts/
    └── run_notebook.py     命令列執行器
```
