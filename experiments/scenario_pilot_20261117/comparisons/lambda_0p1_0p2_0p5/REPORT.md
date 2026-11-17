# TimeDiff condition loss 權重比較：0.1、0.2、0.5

依唯一選模依據 **2018 真實驗證窗口的條件 MSE**，本輪最低的是 **λ=0.5**（0.055506）。以下同時比較全部候選與保留後的品質，生成測試結果不反向用來挑 checkpoint。

本輪只重訓 λ=0.2、0.5，λ=0.1 使用既有 seed=0 checkpoint 與候選。每版本皆為三情境首個 21 日、E0／E1 六組加 H 對照，最多 42,000 條候選；沒有 RL 訓練或交易回測。

這是已檢視過 2019 合成測試與事件條件結果之後的探索性消融；2019 不再被宣稱是本輪從未看過的獨立證據。事件標籤由事後實現值建立，不能據此證明真實預測能力。

## 主要判讀

- **λ=0.5 完成所有配額，但未全面改善每個情境。** 保留 8,400 條、完成 21/21 池；2018 背景反彈 E0 的命中率仍由 λ=0.1 的 46.8% 降為 35.0%。
- **λ=0.2 的反彈退步主要是波動低估。** 2018 背景反彈 E0 波動 MAE 由 11.19 增為 14.51 個百分點，偏差為 -14.51 個百分點；波動單獨命中率 14.7%、聯合命中率 12.3%，因此未湊滿配額。
- **λ=0.5 的急跌波動與 High 品質較差。** 2018 背景急跌 E0 波動 MAE 由 4.54 增為 9.43 個百分點；生成波動平均低於目標 9.42 個百分點。High 修正比例由 3.64% 升至 10.55%。
- **同背景路徑更接近，尚不能宣稱塌縮。** λ=0.5 急跌 E0／E1 去均值距離分別縮小 14.8%／16.7%；E0 再去除各資產波動尺度後，距離縮小 7.0%，每日組合報酬的配對相關中位數由 0.125 升為 0.275。這些結果顯示相似度增加，未檢出完全重複不代表多樣性已足夠。
- **使用建議：** 按 2018 條件 MSE，λ=0.5 是這三版中後續前測的優先候選；仍保留 λ=0.1 作為高波動偏差與多樣性對照。λ=0.2 沒有一致優勢，不建議直接取代原預設。正式實驗前仍需鎖定設定及獨立種子；本輪不把事件條件命中率當作已證明 RL 交易改善。

## 條件命中與配額

| 權重 λ | 候選 | 保留／8,400 | 完成資料池／21 | 篩選前聯合命中率 | 篩選前 High 修正比例 | 篩選前 Low 修正比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 42,000 | 8,086 | 16 | 45.39% | 12.74% | 13.35% |
| 0.2 | 42,000 | 8,036 | 15 | 43.22% | 14.12% | 13.58% |
| 0.5 | 42,000 | 8,400 | 21 | 54.17% | 15.52% | 12.84% |

聯合命中率分母為全部候選，要求每條路徑的報酬及波動都在當次單一預測 ±20% 相對範圍內；保留數另受配額、合法價格、每背景 20 條與去重限制。三版本候選背景、單一預測、候選序號、生成種子及 batch size 逐條一致。總表是固定的六事件條件＋一個 H 條件混合，不是自然市場頻率。

![命中率比較](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/joint_hit_rates.png)

| 條件 | λ=0.1 訓練／驗證／測試 | λ=0.2 訓練／驗證／測試 | λ=0.5 訓練／驗證／測試 |
|---|---:|---:|---:|
| 2020 急跌 E0 | 800／200／200 | 800／200／200 | 800／200／200 |
| 2020 急跌 E1 | 800／200／200 | 800／200／200 | 800／200／200 |
| 2020 反彈 E0 | 800／200／200 | 701／123／112 | 800／200／200 |
| 2020 反彈 E1 | 800／200／200 | 800／163／155 | 800／200／200 |
| 2022 熊市 E0 | 738／200／200 | 800／200／200 | 800／200／200 |
| 2022 熊市 E1 | 759／200／200 | 800／200／200 | 800／200／200 |
| H 歷史條件 | 635／177／177 | 782／200／200 | 800／200／200 |

每組需求仍為 800／200／200。未達配額者保留 `generation_failed_insufficient_paths`；未追加候選、改預測或放寬門檻。

## 選模與可比性

| λ | 最佳步數 | 2018 條件 MSE | 重訓 wall time（秒） | 生成 wall time（秒） |
|---:|---:|---:|---:|---:|
| 0.1 | 2,000 | 0.125064 | 原輪未計時 | 71.1 |
| 0.2 | 3,000 | 0.097097 | 247.1 | 72.1 |
| 0.5 | 5,500 | 0.055506 | 250.3 | 71.9 |

2005–2017 訓練與擬合 scaler，2018 共 231 個真實窗口評分，2019 未參與 checkpoint 選取。各版本均為 AR 預訓練 500 步並固定、diffusion 10,000 步、每 250 步評估、相同初始 seed=0。兩個新模型的實際初始參數雜湊一致；兩者訓練後 AR 參數均與原 λ=0.1 checkpoint 完全一致。

本輪 λ 是 `diffusion_loss + λ × (return_condition_loss + volatility_condition_loss)` 的權重。條件誤差以訓練標籤 scaler 標準化。2018 條件 MSE 不含 λ 倍數，可跨版本比較；不同 λ 的訓練總 loss 不直接當成同尺度分數。兩張相同型號 GPU 同時執行，計時只供成本參考。

![學習曲線](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/validation_learning_curves.png)

## 篩選前的偏差、修正與多樣性

以下為 2018 背景候選。報酬／波動 MAE 單位為百分點；High／Low 修正比例以全部股票×日×該欄位值為分母；形狀距離為同背景同條件、去除每條路徑各資產時間平均後，使用共同訓練尺度的 close RMSE。距離越小表示路徑較接近，本身不是品質改善分數。

| 條件 | λ | 報酬 MAE（pp） | 波動 MAE（pp） | High 修正 | Low 修正 | 平均資產相關 | 形狀距離中位數／配對數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2020 急跌 E0 | 0.1 | 2.401 | 4.540 | 3.64% | 9.13% | 0.830 | 3.370／832 |
| 2020 急跌 E0 | 0.2 | 1.870 | 6.150 | 6.86% | 10.81% | 0.823 | 3.219／832 |
| 2020 急跌 E0 | 0.5 | 1.491 | 9.430 | 10.55% | 10.02% | 0.813 | 2.871／832 |
| 2020 急跌 E1 | 0.1 | 2.118 | 4.618 | 3.39% | 9.38% | 0.826 | 3.332／833 |
| 2020 急跌 E1 | 0.2 | 1.766 | 5.667 | 6.38% | 11.05% | 0.822 | 3.188／833 |
| 2020 急跌 E1 | 0.5 | 1.591 | 9.379 | 9.78% | 10.39% | 0.808 | 2.777／833 |
| 2020 反彈 E0 | 0.1 | 2.784 | 11.189 | 16.50% | 7.60% | 0.733 | 2.638／832 |
| 2020 反彈 E0 | 0.2 | 3.267 | 14.511 | 16.72% | 5.53% | 0.704 | 2.405／832 |
| 2020 反彈 E0 | 0.5 | 3.997 | 10.563 | 20.02% | 4.75% | 0.739 | 2.467／832 |
| 2020 反彈 E1 | 0.1 | 2.688 | 9.839 | 17.09% | 8.29% | 0.697 | 2.462／832 |
| 2020 反彈 E1 | 0.2 | 2.936 | 12.589 | 17.74% | 6.35% | 0.669 | 2.264／832 |
| 2020 反彈 E1 | 0.5 | 3.357 | 8.418 | 20.11% | 5.46% | 0.711 | 2.328／832 |
| 2022 熊市 E0 | 0.1 | 1.738 | 2.543 | 15.71% | 20.41% | 0.217 | 1.482／832 |
| 2022 熊市 E0 | 0.2 | 1.418 | 1.979 | 16.50% | 21.50% | 0.195 | 1.466／832 |
| 2022 熊市 E0 | 0.5 | 0.877 | 1.923 | 15.74% | 20.43% | 0.192 | 1.447／832 |
| 2022 熊市 E1 | 0.1 | 1.751 | 2.325 | 15.73% | 20.23% | 0.226 | 1.490／832 |
| 2022 熊市 E1 | 0.2 | 1.402 | 1.841 | 16.51% | 21.30% | 0.204 | 1.472／832 |
| 2022 熊市 E1 | 0.5 | 0.888 | 1.817 | 15.71% | 20.15% | 0.204 | 1.448／832 |
| H 歷史條件 | 0.1 | 1.766 | 2.169 | 20.74% | 18.97% | 0.206 | 4.151／1 |
| H 歷史條件 | 0.2 | 1.336 | 2.364 | 21.35% | 19.35% | 0.208 | 4.235／1 |
| H 歷史條件 | 0.5 | 0.950 | 2.144 | 20.44% | 18.76% | 0.205 | 3.596／1 |

![修正及路徑形狀比較](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/repair_and_shape_diversity.png)

路徑形狀配對在全部候選間使用完全相同的背景與候選索引，故不受保留集合改變影響。原去均值距離仍受波動幅度影響，另以 `unitvar_centered_close_rmse_median` 將每條路徑各資產標準化至單位波動，並檢查組合逐日報酬配對相關，以區分幅度下降與時序形狀收斂。H 還要求相同歷史條件 ID，通常只有極少重複配對，不據此下多樣性結論。零完全重複亦不等於已證明充分多樣性。

跨資產相關矩陣另與固定事件首 21 日矩陣描述比較；H 與產生其 R／σ 標籤的歷史未來比較。E1 預測與真實事件的 R／σ 不同，相關差距不是嚴格的正確答案。報告不因未指定的相關或裁切閾值淘汰路徑。

## 保留後品質與篩選效應

保留後路徑必然通過同一 ±20% 門檻；不能用保留後 100% 命中宣稱生成器完美。保留集合在各 λ 不同，完整篩選前／後的 MAE、偏差、裁切、相關矩陣誤差、重複與路徑距離均在 `quality_metrics.csv`。H 的保留目標分布會因篩選而變，表中另保留其目標報酬／波動均值。

原始模型只有 Close／High／Low，沒有 Open。合法化修正後的 HLC 通過檢查，不代表原始生成 High／Low 已自然合法，也不等同完整 OHLC 品質。

## 散布圖

每列為同一個情境，每欄依序 λ=0.1、0.2、0.5。每點皆為原始候選；星號是固定預測目標，虛線矩形為各軸相對目標 ±20%。同一情境跨 λ 共用座標範圍。

### 訓練 · E0

![train E0](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_train_E0.png)

### 訓練 · E1

![train E1](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_train_E1.png)

### 驗證（2018 背景） · E0

![validation E0](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_validation_E0.png)

### 驗證（2018 背景） · E1

![validation E1](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_validation_E1.png)

### 測試（2019 背景） · E0

![test E0](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_test_E0.png)

### 測試（2019 背景） · E1

![test E1](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/scatter_test_E1.png)

## 可重現資料

- [完整前後篩選品質表](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/quality_metrics.csv)。
- [相同候選的路徑形狀配對](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/shape_pairs.csv)。
- [模型與計時](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/models.csv)。
- [配對與來源稽核](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/comparison/comparison_audit.json)。
- λ=0.1：[checkpoint](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/run_20261114/train/model.pt)；[生成資料](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/run_20261114/generation)。
- λ=0.2：[checkpoint](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/lambda_0p2/train/model.pt)；[生成資料](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/lambda_0p2/generation)。
- λ=0.5：[checkpoint](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/lambda_0p5/train/model.pt)；[生成資料](/home/cwei1213/TimeDiff/outputs/dow10/conditional/scenario_pilot/loss_ablation_20261115/lambda_0p5/generation)。

本輪僅有一個開發種子、三個事件窗口；重疊背景與同條件路徑互相依賴。數值差異只作描述，不提供把候選當獨立市場事件的顯著性宣稱，也不代表 RL 表現或真實預測能力。

## 執行核對

本輪 42 項測試通過（既有 37 項＋新增分析計算 5 項）。三版本共 126,000 條候選均重新檢查條件統計與命中率，各版本資料契約稽核通過；全部候選價格合法化後無無效價格，各批次無完全重複 close 路徑。已目視檢查命中率圖、2018 背景 E0 散布圖及修正／多樣性圖。
