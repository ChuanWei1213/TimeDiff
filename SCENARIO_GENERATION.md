# 三情境首個 21 日 TimeDiff 前測

`scenario_generation.py` 只建立預測條件、生成路徑及品質診斷，不執行 RL。
本輪確認的範圍為三個事件各自的第一個名義 21 日窗口；後續窗口尚未實作。

## 新生成器

舊的 2019 選模 checkpoint 不適用。此次入口要求 seed=0、train_end=2017-12-31、
val_end=2018-12-31，以及只用 2005–2017 擬合的特徵 scaler。
訓練使用全 2018 驗證窗口評分，保留條件 MSE 最低的 checkpoint。

從專案根目錄執行，以下各輸出目錄須使用新的名稱：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /opt/anaconda3/envs/armd/bin/python \
  dow10_cond_experiment.py train \
  --data datasets/dow10/prices_2004.csv \
  --out outputs/dow10/conditional/scenario_pilot/run_new/train \
  --target-start 2005-01-01 --train-end 2017-12-31 --val-end 2018-12-31 \
  --scaler-start 2005-01-01 --ar-steps 500 --steps 10000 \
  --eval-every 250 --val-batches 100000 --batch-size 32 --channels 64 \
  --lambda-condition 0.1 --seed 0 --device cuda:0 --no-progress
```

## 條件計畫與生成

只預覽條件不載入模型：

```bash
/opt/anaconda3/envs/armd/bin/python scenario_generation.py plan \
  --out outputs/dow10/conditional/scenario_pilot/run_new/plan
```

生成 E0／E1 六組與 H 歷史條件對照：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /opt/anaconda3/envs/armd/bin/python \
  scenario_generation.py generate \
  --checkpoint outputs/dow10/conditional/scenario_pilot/run_new/train/model.pt \
  --out outputs/dow10/conditional/scenario_pilot/run_new/generation \
  --forecast-seed 0 --generation-seed 0 --device cuda:0 --batch-size 128
```

- 報酬／波動條件依固定名義窗口計算；時間誤差只調整策略期間及更新日。
- 全部預測於名義事件前 21 交易日收盤後發布；誤差下限只用已知行情。
- 訓練／驗證／測試背景的完整歷史及參考未來限制於 2005–2017／2018／2019。
- 需求量 800／200／200，每池預先固定五倍候選、每背景最多保留 20 條。
- 生成門檻為相對當次單一預測的 R 與 sigma 各 20%；不以分析師誤差區間篩選。
- H 的 R 與 sigma 從訓練歷史同一窗口聯合抽樣，並獨立抽背景。
- 生成不足保留 `generation_failed_insufficient_paths`，不追加、不放寬、不重抽預測。
- 所有候選都保存；完全相同的 close 路徑不重複保留。
- 僅有 HLC，Open 不在原資料／生成模型內。High／Low 裁切率單獨報告。
- 不設未指定的相關性、裁切率或多樣性拒絕門檻。
- seed=0 僅為開發；固定種子不保證跨版本／裝置／batch size 位元重現。

## 稽核及報告

```bash
/opt/anaconda3/envs/armd/bin/python scripts/audit_scenario_generation.py \
  outputs/dow10/conditional/scenario_pilot/run_new/generation
/opt/anaconda3/envs/armd/bin/python scripts/report_scenario_generation.py \
  outputs/dow10/conditional/scenario_pilot/run_new/generation
```

報告入口針對本次 seed=0、包含 H 的三情境設定；保留總數與不足紀錄由 manifest 計算。
正式實驗的種子、更多窗口或不同資料需求應另行擴充，不能把本輪前測當成正式結果。

`paths.npz` 包含保留的 close/high/low、anchor，以及按 `history_index` 索引的
63 日歷史。C 與 D 應共用相同檔案。`target`、`realized`、事件及條件標籤均是
稽核欄位，不能放入 RL observation。部分保留不代表資料池成功，消費端須檢查狀態。

`candidates.npz/csv` 保存所有原始候選及篩選原因；`summary.json` 保存命中率、
保留率、品質檢查及時間；`manifest.json` 保存原始條件設定、權重及來源雜湊。

本次結果：`outputs/dow10/conditional/scenario_pilot/run_20261114/REPORT.md`。

已版本化的 λ=0.1／0.2／0.5／1.0 模型、品質結果及原始資料索引，見
[情境實驗紀錄](experiments/scenario_pilot_20261117/README.md)。

## 比較條件損失權重

從專案根目錄執行。以下指令沿用既有的 λ=0.1 基準，分批訓練與生成其餘三組。

```bash
/opt/anaconda3/envs/armd/bin/python scripts/run_condition_loss_ablation.py \
  --baseline outputs/dow10/conditional/scenario_pilot/run_20261114 \
  --out outputs/dow10/conditional/scenario_pilot/ablation_new \
  --weights 0.1 0.2 0.5 1.0 --deterministic
```

- 省略 `--weights` 時會比較基準、0.2 和 0.5。每個權重須為相異的有限正數。基準權重從 manifest 讀取，列入比較但不重訓。
- 預設使用 GPU 0 和 1。單卡可設定 `CUDA_VISIBLE_DEVICES=0`。每張卡同時執行一組。
- 若要在相同硬體及軟體環境比對兩次訓練，兩次都加上 `--deterministic`。只固定種子時，GPU 計算仍可能產生不同的 checkpoint 及路徑。
- 每組的 `generation/audit.json` 檢查資料與篩選規則，配額是否達標另見 `generation/generation_summary.csv`。舊版預測檔若含已停用的時序欄位，僅在時序未改變條件日期時允許略過這 13 欄，其餘欄位逐格比對。
- `scripts/analyze_condition_loss_ablation.py` 的圖表與研究文字專供原始 0.1、0.2、0.5 實驗。自訂組合請使用各組實際生成的統計表。

## E1、E2 與容忍度實驗的路徑

本機共用目錄預設為 `/mnt/sda/$USER/timediff_finrl`。若沒有該使用者的資料碟目錄，
預設改用 `~/timediff_finrl`。可用環境變數 `TIMEDIFF_FINRL_ROOT` 指定其他位置。
以下指令從 TimeDiff 根目錄執行，只建立容忍度計畫，不訓練模型。

```bash
/opt/anaconda3/envs/finrl_exp/bin/python scenario_tolerance.py plan
```

計畫使用專案內的 `datasets/dow10/prices_2004.csv` 和
`experiments/scenario_pilot_20261117/runs/lambda_0p5/train/model.pt`。
輸出預設在共用目錄下的 `e1_tolerance/generation`。實際生成控制組前，需先備妥
`e1_analysts/generation/f0` 的 E0 路徑供逐項比對。E1、E2 使用 `scenario_generation.py`
時，請用 `--out` 分別指向 `e1_analysts/generation/f<N>` 和
`e2_wrong_direction/generation/f<N>`，並讓 `--forecast-seed` 等於該目錄的編號 0 到 4。
E2 另需指定 `--settings E2 --no-historical-control`。
