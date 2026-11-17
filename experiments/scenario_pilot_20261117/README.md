# TimeDiff 情境生成紀錄（2026-11-14～2026-11-17）

三個事件各自的首 21 日情境生成，以及 condition-loss 權重比較。後續 PPO 使用 λ=0.5；λ=1.0 僅新增生成品質比較，未替換既有 PPO 的資料。

| 項目 | 實際設定 |
|---|---|
| 資料 | Dow 10 HLC；2005–2017 訓練／scaler、2018 選模、2019 合成背景診斷 |
| 模型 | 63 日歷史 → 21 日未來；固定 AR，停用 future mixup |
| 訓練 | seed=0；AR 500 步、diffusion 10,000 步；2018 條件 MSE 最低 checkpoint |
| 權重 | λ=0.1、0.2、0.5、1.0，各自獨立訓練；保留四份 `model.pt` |
| 生成 | 相同預測／背景／生成種子；每條件 4,000／1,000／1,000 候選 |
| 保留需求 | train／2018／2019 各 800／200／200；每背景最多 20 條 |
| 門檻 | 每條路徑相對單一預測目標的報酬、波動各 ±20%；不足時保留失敗 |
| 實驗定位 | 條件使用事後事件實現值；屬情境機制實驗，無真實預測能力宣稱 |

## 本次資料

- `runs/lambda_*/train/`：四個實際 checkpoint、選模 metadata、訓練曲線及條件樣本。
- `runs/lambda_*/generation/`：預測、整體與逐條件品質摘要、完整生成 manifest、稽核結果。
- `comparisons/lambda_0p1_0p2_0p5/`：原三版本的完整比較表與報告。
- `comparisons/lambda_0p1_0p5_1p0/`：新增 λ=1.0 後的 E0 散布圖、對照表、實際啟動／繪圖腳本。
- `external_artifacts.json`：原始位置、逐檔 SHA-256 與已複製檔案清單。
- `validation/pytest.txt`：本次提交前的測試結果。

E0 train 的聯合命中率（各 4,000 候選）：

| 情境 | λ=0.1 | λ=0.5 | λ=1.0 |
|---|---:|---:|---:|
| 2020 急跌 | 75.55% | 86.55% | 2.88% |
| 2020 反彈 | 51.00% | 37.60% | 30.90% |
| 2022 熊市 | 18.45% | 41.38% | 52.15% |

λ=0.1 熊市只保留 738／800；λ=1.0 急跌僅保留 115／800（2018／2019 背景為 1／200、2／200）。權重增加未對所有情境產生一致改善。篩選後全數符合條件不代表篩選前全數命中。

## 重現入口

訓練／生成入口及完整參數見 [SCENARIO_GENERATION.md](../../SCENARIO_GENERATION.md)。將 `--lambda-condition` 設為欲重現的權重，使用新的輸出目錄；各 run 的 `train/metadata.json` 保留實際執行設定。

```bash
/opt/anaconda3/envs/finrl_exp/bin/python -m pytest \
  tests/test_scenario_generation.py tests/test_condition_loss_analysis.py \
  tests/test_joint_conditions.py tests/test_spx.py -q
```

訓練使用既有 `armd` 環境（torch 2.0.1+cu117）與 RTX 2080；CPU 測試使用 `finrl_exp`。原始 `candidates.npz`、`paths.npz` 等生成陣列保留於 manifest 指定的本機路徑，逐檔雜湊位於各 generation manifest。此目錄的 launcher 是實際執行快照，內含當時固定路徑。

PPO 與最新研究報告位於另一個 Git 專案：`/home/cwei1213/FinRL_Exp/experiments/timediff_scenario_20261117`。兩個專案分別提交，研究識別與來源以 manifest 的內容雜湊連結。
