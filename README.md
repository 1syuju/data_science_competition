# TTMATCH 桌球下一拍預測

Kaggle 課堂競賽 [Introduction to Data Science Competition — TTMATCH](https://www.kaggle.com/competitions/introduction-to-data-science-competition-ttmatch) 的解法。給定桌球回合（rally）已發生的前幾拍，預測下一拍的球種、落點，以及發球方是否贏得這一分。

| 目標 | 內容 | 指標 | 權重 |
|---|---|---|---:|
| `actionId` | 下一拍球種（0–14） | Macro-F1 | 0.4 |
| `pointId` | 下一拍落點（0–9） | Macro-F1 | 0.4 |
| `serverGetPoint` | 發球方得分機率 | AUC | 0.2 |

總分 = 0.4 × action + 0.4 × point + 0.2 × AUC，沿用同題 AI CUP 2026 原賽的設定。

**目前最佳：** `exp_output/submission_v42.csv`，**Public LB 0.43157**（CV 0.4151），和 v31（0.43153）幾乎相同。v38（CV 0.4160）的 LB 只有 0.42449，原因是落點的同場特徵模擬不一致；v42 只在 action 用同場特徵，CV 多 0.0062，但 LB 只多 0.00004。

**⁕⁕ 最終 private 提交：** `exp_output/submission_v31.csv`（Public LB 0.43153，CV 0.4089）。選擇理由：
- 所有特徵在 train 與 test 的算法完全相同，沒有需要模擬 test 條件的特徵。
- v22 → v29 → v31 的 CV 與 LB 同方向上升，CV 對這類改進可信。
- v42 只比它高 0.00004，遠小於雜訊；而 v42 的 action 同場特徵是模擬出來的，CV 增益沒有反映在 LB 上，private 上的風險較高。

如果可以選兩個最終提交，第二個選 v42（LB 0.43157，point 與 v31 相同，只改 action）。v51／v53 的 LB 較低，原因是 point 配方被換掉。⁕⁕ 候選：`submission_v54.csv`（v31 配方＋action 決策規則 bagging，point 與 v31 相同），LB 不低於 v31 就移動 ⁕⁕。

> **注意：** v12 之後的版本用到 test 資料的結構，包括用其他回合的比分反推勝方、用 test 已觀測的擊球訓練，詳見[資料洩漏與規則](#資料洩漏與規則)。提交前請先確認競賽規則。

## 目錄

- [資料集分析](#資料集分析)
- [方法](#方法)
- [結果](#結果)
- [如何執行](#如何執行)
- [專案結構](#專案結構)
- [資料洩漏與規則](#資料洩漏與規則)
- [參考資料](#參考資料)

## 資料集分析

### 規模

| 資料集 | 擊球數 | 回合數 | 比賽場數 | 選手數 |
|---|---:|---:|---:|---:|
| train | 84,707 | 14,995 | 216 | 166 |
| test | 5,668 | 1,845 | 79 | 71 |

每一列是一拍，欄位包括比賽與局數、比分、擊球者與對手、球種（`actionId`）、落點（`pointId`）、旋轉、力道、持拍手與站位。

### train 和 test 的差異

| 項目 | train | test |
|---|---|---|
| 每回合的拍數 | 完整回合，平均 5.65 拍、中位數 5 拍 | 只給前綴，平均 3.07 拍、中位數 2 拍 |
| 前綴長度分佈 | — | 1 拍 27.5%、2 拍 25.7%、3 拍 16.7%、4 拍 10.1% |
| 比賽 | 216 場 | 79 場，和 train 完全不重疊 |
| 選手 | 166 人 | 71 人，其中 31 人沒出現在 train；30% 的回合下一拍擊球者是新選手 |
| 每局的回合 | 連續 | 只抽一部分，可見回合之間通常隔 2 到 3 分 |

這些差異決定了驗證方式：交叉驗證必須依 `match` 分組，並依 test 的前綴長度抽樣、把未知選手比例調成 30%。

### 目標的分佈

扣除發球（第 1 拍）後，下一拍的類別很不平均：

- **球種：** 最多的是 1（22.1%）、10（16.1%）、13（11.3%），最少的 8、14 不到 1%。發球類（15–18）只出現在第 1 拍，所以預測時只有 0–14。
- **落點：** 9（23.1%）、0（21.9%）、8（17.8%）最多，1 和 3 都不到 1%。

Macro-F1 對每個類別一視同仁，直接取最大機率會忽略稀有類別，所以需要調整決策規則（見[方法](#方法)）。

### 關鍵的資料結構

這幾點是後期分數大幅提升的來源：

1. **`pointId = 0` 代表這一拍結束回合。** train 每個回合的最後一拍都是 0，非最後一拍只有 270 拍是 0。
2. **回合總拍數的奇偶決定勝方。** 偶數拍時發球方贏（8,240 比 8），奇數拍時接發方贏（6,741 比 6）。所以「下一拍落點是不是 0」和「誰贏這一分」幾乎是同一件事。
3. **比分會洩漏勝負。** 同一局下一個看得到的回合，它的開局比分揭露了中間雙方各得幾分。如果其中一方完全沒得分，這一分的勝方就確定了。test 約 14% 的回合可以這樣確定勝方，71% 的回合可以得到部分資訊。
4. **發球方勝率是 55.0%。** 發球每 2 分輪替，10 平之後每分輪替，這個規則在 train 上 99.3% 成立。
5. **test 有 15 場「比賽」是打亂的。** 這些比賽（佔 test 回合的 14.2%）混合了多場真實比賽的回合，`rally_id` 和 `numberGame` 都被重新編號，比分推移無法使用。

## 方法

```mermaid
graph LR
  A[原始擊球資料] --> B[前綴特徵]
  A --> C[擊球序列]
  T[test 已觀測的擊球] -.-> B
  T -.-> C
  B --> D[LightGBM / XGBoost / CatBoost]
  C --> E[Transformer / GRU]
  D --> F[貪婪集成]
  E --> F
  S[test 比分推移] --> G[貝氏勝方後驗]
  F --> G
  G --> H[落點修正]
  F --> H
  H --> I[Macro-F1 決策規則]
  G --> J[提交檔]
  I --> J
```

### 1. 樣本與特徵

每個回合展開成多筆「看完第 t 拍，預測第 t+1 拍」的樣本，特徵只使用第 1 到 t 拍的資訊。

- **擊球內容：** 最近 3 拍與發球的球種、落點、旋轉、力道、持拍手、站位
- **比分情境：** 轉成發球方視角的比分、比分差、局點、deuce
- **累積統計：** 目前為止的進攻、控球、防守次數與比例
- **選手：** 下一拍擊球者的 ID
- **落點專用：** 3×3 格子幾何、擊球者習慣、前綴的熵與 n-gram

### 2. 模型

| 類型 | 模型 |
|---|---|
| 樹模型 | LightGBM、XGBoost、CatBoost，各任務分開訓練；另有訓練時隱藏部分選手 ID 的版本 |
| 序列模型 | 因果 Transformer、GRU，同時預測三個目標；變體包括選手嵌入、左右鏡像增強、較大的版本（hidden 256、24 epochs） |
| 落點專用 | 分解式 LightGBM：P(結束) × P(列) × P(欄) |

### 3. 驗證

1. 依 `match` 分組做 5-fold，產生每個模型的 OOF 預測；early stopping 從訓練 fold 另切 10% 的比賽。
2. 每個回合依 test 的前綴長度分佈抽一個前綴，重複 5 次取平均，並把未知選手比例調成 30%。
3. 決策規則在一半的比賽上調參，在另一半評估，兩半互換。

用比分推移可確定勝方的 258 個 test 回合驗證過：「勝方奇偶與 t+1 吻合」的比例在 test 是 0.678 ± 0.029，在 CV 是 0.680，所以 CV 的抽樣方式能代表 test。

### 4. Macro-F1 決策規則

預測改用

$$\hat{y} = \arg\max_c \left[ \alpha \log p_c + w_c \right]$$

$\alpha$ 是溫度，$w_c$ 是各類別的偏置，都用 OOF 調整。落點的偏置雜訊較大，所以依比賽 bootstrap 調 10 次再取平均。

### 5. 集成

每個任務各自做貪婪前向選擇：從最佳的單一模型開始，每輪加入讓 CV 提升最多的模型，提升不足就停止。

### 6. 比分推移與落點修正

**勝方後驗：** 到同一局下一個看得到的回合之前共 n 分、發球方拿了 k 分。假設沒看到的回合勝率是 0.5，則

$$\text{odds}(\text{發球方贏}) = \text{odds}(\text{模型預測}) \times \frac{k}{n-k}$$

k = 0 或 k = n 時勝負完全確定。最後再和一個含比分特徵的 LightGBM 做排名混合（0.7 : 0.3）。

**落點修正：** 如果下一拍是最後一拍，勝方就由 t+1 的奇偶決定。所以依勝方證據重新加權 P(`pointId` = 0)，其餘類別等比例正規化，再交給決策規則。

### 7. 用 test 已觀測的擊球訓練

test 前綴內部「第 i 拍 → 第 i+1 拍」的轉移不含答案，但能讓模型認識 test 的選手。這些轉移加入每個 fold 的訓練資料，但不放進驗證集；序列模型裡 test 回合的勝負標籤會被遮掉。test 內部的轉移下一拍永遠不是最後一拍，所以落點模型只拿它們訓練列與欄的子模型。

## 結果

v11 之後的 CV 用同一套算法，可以直接比較。完整的逐版紀錄、負面結果與分析見 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)。

| 版本 | 主要改動 | action | point | AUC | CV | Public LB |
|---|---|---:|---:|---:|---:|---:|
| v3 | LightGBM 單模型 | — | — | — | 0.3530* | 0.35146 |
| v11 | 樹模型 + 序列模型集成（無洩漏） | 0.3830 | 0.2010 | 0.6969 | 0.3730 | 0.36220 |
| v12 | 比分推移的勝方後驗與落點修正 | 0.3830 | 0.2072 | 0.8098 | 0.3980 | 0.39405 |
| v13 | 用 test 擊球訓練 | 0.3919 | 0.2119 | 0.8111 | 0.4037 | — |
| v19 | 落點模型也用 test 擊球、決策規則 bagging | 0.3924 | 0.2132 | 0.8111 | 0.4045 | — |
| v20 | 加入較大的 Transformer | 0.3943 | 0.2132 | 0.8111 | 0.4052 | 0.42134 |
| v21 | 加入較大的 GRU | 0.3943 | 0.2155 | 0.8111 | 0.4061 | — |
| v22 | NN 選手目標編碼也用 test 擊球 | 0.3953 | 0.2173 | 0.8098 | 0.4070 | 0.42335 |
| v29 | 大模型加左右鏡像擴增（point 集成更多元） | 0.3944 | 0.2211 | 0.8107 | 0.4083 | 0.42510 |
| **v31** ⁕⁕ | NN 損失偏重 point 的 GRU、鏡像 GRU（無 TE）加入集成 | **0.3975** | **0.2194** | **0.8107** | **0.4089** | **0.43153** |
| v37 | 落點模型加「下一拍擊球者在同場其他回合的落點分布」特徵（train 以 test 條件模擬） | 0.3975 | 0.2235 | 0.8107 | 0.4105 | 待提交 |
| v38 | 新增 action 樹模型：同場選手動作分布＋落點特徵 | 0.4113 | 0.2235 | 0.8107 | 0.4160 | 0.42449 |
| v41 | action 樹模型加同場動作分布（落點不用同場特徵） | 0.4073 | 0.2194 | 0.8107 | 0.4128 | 待提交 |
| **v42** | v41＋同場 action 模型多一組 seed | **0.4130** | 0.2194 | 0.8107 | **0.4151** | **0.43157** |
| v45 | v31 候選池＋`gru_big_point` 兩組 seed，平均配方（低變異） | 0.3946 | 0.2179 | 0.8112 | 0.4073 | 0.42837 |
| v51 | v44＋action 決策規則 bagging ×20（不需模擬特徵） | 0.4004 | 0.2203 | 0.8107 | 0.4104 | 0.42208 |
| v53 | action 同場特徵＋分組分布＋決策規則 bagging | 0.4182 | 0.2207 | 0.8107 | 0.4177 | 0.42476 |
| **v54** | v31 配方不變，只加 action 決策規則 bagging ×20（point 與 v31 相同） | **0.3994** | 0.2194 | 0.8107 | **0.4097** | 待提交 |

\* v3 的 CV 算法不同，僅供參考。

**觀察：**

- 兩次大躍進是 v12（比分推移，LB +0.032）和 v13（test 擊球）。
- v12 到 v20，CV 只多 0.007，LB 卻多 0.027。CV 的驗證選手都出現在 train，看不到「認識 test 選手」的效果，這部分只反映在 LB。
- v13 之後各版的 CV 差距約 0.001，接近雜訊（point F1 的 CV 雜訊約 ±0.003），需要 LB 才能分辨。

**沒有效果的嘗試**（細節見 EXPERIMENT_REPORT 第 5-5 節）：第二層 LogisticRegression 集成、依發球輪替計算勝率、勝方資訊傳給 action、比賽強弱特徵、虛擬標籤、救回打亂的比賽。

## 如何執行

### 環境

本機實測環境：Windows 11、Python 3.14、RTX 4050 Laptop（6 GB）。

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install numpy pandas scikit-learn lightgbm xgboost catboost
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

`torch` 請依 [PyTorch 官方說明](https://pytorch.org/get-started/locally/)選擇對應的 CUDA 版本。沒有 GPU 也能跑，但序列模型會慢很多。

### 資料

把 `train.csv`、`test.csv`、`sample_submission.csv` 放在 `dataset/`。在 Kaggle 或 Colab 上，notebook 會自動找掛載的資料。

### 執行方式

**方式一：命令列（建議）**

```bash
.venv/Scripts/python.exe scripts/run_notebook.py --run-dir exp_output/run_v20 --copy submission_v20.csv
```

`scripts/run_notebook.py` 不需要 Jupyter，會依序執行 notebook 的資料讀取格，以及「# v11」標題之後的所有格子，自動跳過 Colab 專用的格子和早期實驗。輸出寫到 `--run-dir`，不會覆蓋 `exp_output/` 裡既有的提交檔；`--copy` 會把指定的提交檔複製到 `exp_output/`。

**方式二：Jupyter 或 Colab**

開啟 `data-science.ipynb`，依序執行資料讀取格（含 `WORK_DIR`），以及「# v11」之後的所有格子。最前面兩格是 Colab 專用（`kagglehub` 下載資料、掛載雲端硬碟），在本機請跳過。

### 執行時間與快取

在 RTX 4050 筆電上，從頭訓練所有模型約需 3 到 4 小時，其中序列模型佔大部分。各模型的 OOF 預測快取在 `exp_output/oof_<VERSION>/`，已存在的模型重跑時會略過；集成結果也會快取成 `blends.npz`。修改模型後，請刪除對應的 `.npz` 或換版本號。

設定環境變數 `TTMATCH_OOF_DIR` 可以指定讀取其他版本的快取，例如只改後處理時，沿用上一版的模型：

```bash
TTMATCH_OOF_DIR=exp_output/oof_v16 .venv/Scripts/python.exe scripts/run_notebook.py --run-dir exp_output/run_test
```

### 主要設定

都在「設定、特徵工程」格與「v12」格的開頭：

| 設定 | 說明 |
|---|---|
| `VERSION` | 版本號，決定輸出檔名與快取資料夾 |
| `USE_TEST_AUG` | 用 test 已觀測的擊球訓練 |
| `TREE_PROG_WEIGHT` | 勝方排名混合中，含比分特徵的 LightGBM 所佔比重 |
| `POINT_ADJ_STRENGTH` | 落點修正強度（0 = 不修正） |
| `TUNE_V12` | 用 CV 自動調上面兩個參數 |
| `BAG_POINT_DECISION` | 落點決策規則的 bootstrap 次數（0 = 不用） |

## 專案結構

```text
.
├── data-science.ipynb      # 所有實驗；目前的流程在「# v11」之後
├── scripts/
│   └── run_notebook.py     # 不用 Jupyter 執行 notebook
├── dataset/                # train.csv、test.csv、sample_submission.csv
├── exp_output/             # 各版本的提交檔（OOF 快取與執行紀錄不進版控）
├── EXPERIMENT_REPORT.md    # 逐版的實驗紀錄與分析
└── README.md
```

## 資料洩漏與規則

以下作法用到 test 資料的結構，屬於資料洩漏或半監督，是否允許需依競賽規則決定：

| 作法 | 版本 | 內容 |
|---|---|---|
| 比分推移 | v9_prog、v12 之後 | 用同一局其他回合的比分反推勝方；打這一分時不可能知道 |
| test 擊球訓練 | v9、v13 之後 | 用 test 前綴內部已觀測的擊球訓練；不含答案，但模型因此看過 test 選手 |
| test 前綴長度分佈 | v3 之後 | 用於 CV 抽樣與決策規則調整；不含標籤 |

v11 是完全不用比分推移和 test 擊球的版本（Public LB 0.36220）。

## 參考資料

序列模型與決策規則的基礎流程參考並改寫自以下公開專案，著作權屬原作者：

- [0000workjason](https://github.com/0000workjason/aicup2026-tabletennis-prediction)（AI CUP 2026 第 3 名）：特徵、LightGBM、序列模型、決策規則
- [jabir95tsai](https://github.com/jabir95tsai/pingpong_aicup_2026)（第 22 名）：鏡像增強
- [lucas6028](https://github.com/lucas6028/AI_CUP_2026_Table_Tennis_Prediction)：XGBoost、CatBoost
