# TTMATCH 桌球下一拍預測

Kaggle 課堂競賽 [Introduction to Data Science Competition — TTMATCH](https://www.kaggle.com/competitions/introduction-to-data-science-competition-ttmatch) 的解法。給定桌球回合已發生的前幾拍，預測下一拍的球種、落點，以及發球方是否贏得此回合。

| 目標 | 內容 | 指標 | 權重 |
|---|---|---|---:|
| `actionId` | 下一拍球種（0–14） | Macro-F1 | 0.4 |
| `pointId` | 下一拍落點（0–9） | Macro-F1 | 0.4 |
| `serverGetPoint` | 發球方得分機率 | AUC | 0.2 |

總分公式沿用同題 AI CUP 2026 原賽的設定。方法的完整說明見 [PROJECT_INTRO.md](PROJECT_INTRO.md)。

## 目前結果

v9 是樹模型（LightGBM、XGBoost、CatBoost）和序列模型（Transformer、GRU）的集成。CV 依 `match` 分組，並對齊 test 的前綴長度分佈。

| 提交檔 | action F1 | point F1 | winner AUC | CV 總分 | Public LB |
|---|---:|---:|---:|---:|---:|
| `submission_v9_noprog.csv` | 0.4011 | 0.2024 | 0.6946 | 0.3803 | 0.38290 |
| `submission_v9_prog.csv` | 0.4011 | 0.2024 | 0.8275 | 0.4069 | 0.41805 |

先前最佳的 Public LB 是 0.35146。集成的 CV 含挑選模型的選擇偏差，可能略為樂觀。

> **注意：** `prog` 版用 test 其他回合的比分反推勝負，提交前請先確認競賽規則是否允許。

## 專案結構

```text
.
├── data-science.ipynb    # 所有實驗，v9 在「方法競技場」區段
├── dataset/              # train.csv、test.csv、sample_submission.csv
├── exp_output/           # 各版本的提交檔
└── PROJECT_INTRO.md      # 專案介紹（HackMD 格式）
```

## 執行方式

### 安裝套件

建議使用獨立的虛擬環境：

```bash
pip install numpy pandas scikit-learn lightgbm xgboost catboost torch
```

要用 GPU 訓練時，請依 [PyTorch 官方說明](https://pytorch.org/get-started/locally/) 安裝對應 CUDA 版本的 `torch`。

### 執行 v9

1. 開啟 `data-science.ipynb`。
2. 執行含 `WORK_DIR` 的資料讀取格。程式會自動判斷資料在 Kaggle、Colab 或本機的 `dataset/`。
3. 執行「方法競技場」區段的所有格子。

在 RTX 4050 筆電上訓練約需 1 小時。序列模型、XGBoost 和 CatBoost 會在有 GPU 時自動使用 GPU，LightGBM 使用 CPU。

notebook 最前面兩格是 Colab 專用的設定，在 Kaggle 或本機請跳過。

### 輸出

| 環境 | 提交檔 | OOF 快取 |
|---|---|---|
| Kaggle | `/kaggle/working/` | `/kaggle/working/oof_v9/` |
| Colab、本機 | `exp_output/` | `exp_output/oof_v9/` |

OOF 快取約 47 MB，已存在的模型重跑時會略過。修改模型後，請刪除對應的 `.npz` 檔或改版本號，否則會沿用舊結果。快取不需要提交到 Git。

## 版本規則

每次實驗使用新的版本號，輸出檔和 commit 訊息都標上同一個版本號：

- **輸出檔：** 修改 notebook 裡的 `VERSION` 變數，例如 `VERSION = 'v10'` 會輸出 `submission_v10_noprog.csv`。
- **commit 訊息：** `Kaggle Notebook | data_science | version 10`

## 參考資料

v9 的方法參考並改寫自以下公開專案，著作權屬原作者：

- [0000workjason](https://github.com/0000workjason/aicup2026-tabletennis-prediction)（AI CUP 2026 第 3 名）：特徵、LightGBM、序列模型、決策規則
- [jabir95tsai](https://github.com/jabir95tsai/pingpong_aicup_2026)（第 22 名）：鏡像增強
- [lucas6028](https://github.com/lucas6028/AI_CUP_2026_Table_Tennis_Prediction)：XGBoost、CatBoost
