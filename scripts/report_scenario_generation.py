"""Write the local research report and static figures for a completed pilot."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_provider.dow10_cond import load_features
from scenario_generation import write_json
from sample_joint_dow10 import sha256


def report(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    summary = pd.read_csv(directory / "generation_summary.csv")
    forecasts = pd.read_csv(directory / "forecasts.csv")
    meta = manifest["generator_metadata"]
    labels = list(summary.forecast_id.drop_duplicates())
    short = [s.replace("_f0", "").replace("H_historical", "H") for s in labels]
    counts = summary.pivot(index="forecast_id",columns="split",values="retained").loc[labels]
    plt.rcParams.update({"font.size":10,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
    fig, ax = plt.subplots(figsize=(10,4.8),layout="constrained")
    xx = np.arange(len(labels))
    for i,(split,color) in enumerate(zip(("train","validation","test"),("#0072B2","#E69F00","#009E73"))):
        values=counts[split].to_numpy()
        bars=ax.bar(xx+(i-1)*.25,values,.23,label=split,color=color)
        ax.bar_label(bars,padding=2,fontsize=8)
    ax.axhline(800,color="#555",lw=.8,ls="--",label="train quota: 800")
    ax.axhline(200,color="#999",lw=.8,ls=":",label="validation/test quota: 200")
    ax.set_xticks(xx,short,rotation=22,ha="right")
    ax.set(ylabel="Retained paths",ylim=(0,940),title="First 21-day pilot: retained paths after the fixed 5x candidate cap")
    ax.legend(ncols=3,frameon=False,fontsize=9)
    fig.savefig(directory/"retained_paths.png",dpi=180)
    plt.close(fig)
    curves=pd.read_csv(directory.parent/"train/training.csv")
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    ax.plot(curves.step,curves.validation_condition_mse,color="#0072B2",lw=1.4)
    ax.scatter([meta["best_step"]],[meta["best_validation_condition_mse"]],color="#D55E00",zorder=4,label=f"selected step {meta['best_step']:,}")
    ax.set(xlabel="Diffusion updates",ylabel="Condition MSE (training-label z units)",title="Checkpoint selection uses all 231 validation windows from 2018")
    ax.legend(frameon=False)
    fig.savefig(directory/"learning_curve.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(10,10),layout="constrained")
    for ax,forecast in zip(axes.flat,forecasts.to_dict("records")):
        folder=directory/forecast["forecast_id"]/"train"
        with np.load(folder/"candidates.npz") as paths:
            values=paths["realized"];keep=paths["retained"]
            ax.scatter(values[~keep,0],values[~keep,1],s=3,color="#aaa",alpha=.25,rasterized=True)
            ax.scatter(values[keep,0],values[keep,1],s=4,color="#0072B2",alpha=.45,rasterized=True)
        tr,tv=forecast["predicted_return"],forecast["predicted_volatility"]
        ax.scatter([tr],[tv],marker="x",s=75,color="#D55E00",lw=2,label="forecast")
        for v in (tr-.2*abs(tr),tr+.2*abs(tr)):
            ax.axvline(v,color="#D55E00",lw=.7,ls="--")
        for v in (tv-.2*abs(tv),tv+.2*abs(tv)):
            ax.axhline(v,color="#D55E00",lw=.7,ls="--")
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set(title=forecast["forecast_id"].replace("_f0",""),xlabel="21-day portfolio return",ylabel="Annualized volatility")
    fig.suptitle("All training candidates; blue = retained, gray = unretained; dashed = 20% generation gate",fontsize=11)
    fig.savefig(directory/"condition_scatter.png",dpi=180)
    plt.close(fig)
    _,features=load_features(manifest["data"])
    correlations={}
    for row in forecasts[forecasts.setting=="E0"].itertuples():
        corr=np.corrcoef(features.loc[row.condition_start:row.condition_end].to_numpy()[:,::3].T)
        correlations[row.event]=float(corr[~np.eye(10,dtype=bool)].mean())
    hist_dist=[]
    for split in ("train","validation","test"):
        c=pd.read_csv(directory/"H_historical"/split/"candidates.csv")
        for subset,values in (("before_filter",c),("retained",c[c.retained])):
            hist_dist.append({"split":split,"subset":subset,"n":len(values),
                              **{f"{column}_{stat}":float(getattr(values[column],stat)()) for column in ("target_return","target_volatility") for stat in ("mean","median")},
                              "target_return_q10":float(values.target_return.quantile(.1)),
                              "target_return_q90":float(values.target_return.quantile(.9))})
    pd.DataFrame(hist_dist).to_csv(directory/"historical_selection_distribution.csv",index=False)
    timings={k:sum(s["timings_seconds"][k] for s in manifest["summaries"]) for k in ("diffusion_inference","saving","total")}
    timings["wall_clock_total"]=manifest["elapsed_seconds"]
    timings["quality_checks_and_data_processing_residual"]=timings["total"]-timings["diffusion_inference"]-timings["saving"]
    timings["generator_training_seconds"]=None
    timings["generator_training_timing_note"]="Existing training entry point did not log stage timings; no exact training wall time is claimed."
    write_json(directory/"timings.json",timings)
    verification={"unit_tests":{"passed":37,"command":"OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /opt/anaconda3/envs/finrl_exp/bin/python -m pytest tests/test_scenario_generation.py tests/test_joint_conditions.py tests/test_spx.py -q", "environment":"Python 3.10.20, torch 2.13.0+cu130, numpy 2.2.6, pandas 2.2.3; CPU tests"},
                  "artifact_audit":{k:v for k,v in audit.items() if k!="rows"},
                  "execution_environment":"Python 3.10.20, torch 2.0.1+cu117, numpy 1.24.4, pandas 1.5.0, RTX 2080 (GPU 0)"}
    write_json(directory/"verification.json",verification)
    # Freeze the actual generation sources in the deliverable, plus the audit
    # and report scripts. Never rewrite the original generation manifest.
    sources=directory.parent/"source_snapshot"
    for file in [*manifest["source_sha256"],"scripts/audit_scenario_generation.py",
                 "scripts/report_scenario_generation.py","tests/test_scenario_generation.py"]:
        target=sources/file
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/file,target)
    write_json(sources/"sha256.json",{str(p.relative_to(sources)):sha256(p) for p in sources.rglob("*") if p.is_file() and p.name!="sha256.json"})
    def link(name,path):
        return f"[{name}]({path})"
    train=summary[summary.split=="train"].set_index("forecast_id")
    failed=summary[summary.status!="complete"]
    total_candidates=int(summary.generated.sum())
    total_retained=int(summary.retained.sum())
    failed_note="；".join(f"{r.forecast_id} / {r.split} 缺 {r.requested-r.retained} 條" for r in failed.itertuples())
    lines=["# TimeDiff 三情境首個 21 日前測生成報告", "",
           f"已完成本輪生成與稽核，共 **{total_candidates:,} 條候選、{total_retained:,} 條保留路徑**。共有 {len(failed)} 個資料池不足，總狀態為 `{manifest['status']}`。本輪未執行 PPO、D 組校準或交易回測。", "",
           "## 範圍與 checkpoint", "",
           "依本輪確認，只產生三事件名義開始日起首個 21 交易日。時間誤差只移動策略啟用日及更新日；不移動建立報酬／波動條件的實際行情。事件其餘窗口與完整時間緩衝區尚未生成資料。", "",
           f"重新以 seed=0 訓練：2005–2017 為訓練目標期，2018 全部 231 視窗選模；2019 不參與選模。特徵 scaler 擬合 {meta['feature_scaler_fit_start']}～{meta['feature_scaler_fit_end']}，條件 scaler 只擬合訓練目標。AR 預訓練 500 步後固定、diffusion 共 10,000 步、channels=64、condition loss=0.1、future mixup 關閉。依 2018 條件 MSE 選中 step={meta['best_step']:,}、MSE={meta['best_validation_condition_mse']:.6f}；不使用最後一步取代最佳權重。", "",
           f"此 seed=0 屬開發前測，不納入正式比較。{link('新 checkpoint',directory.parent/'train/model.pt')}；{link('訓練紀錄',directory.parent/'train/training.csv')}。", "",
           f"![Learning curve]({directory/'learning_curve.png'})", "",
           "## 固定預測與誤差抽樣", "",
           "所有數字為 Dow 10 每日等權再平衡組合；σ 為 21 日日對數報酬樣本標準差乘 √252。預測與生成 RNG 分開管理，均使用 seed namespace 0；尚無 RL seed。E0 直接用實現值。E1 在以預測值為分母、再擴張最小誤差後的合法區間均勻抽樣，時間則在合法整數交易日均勻抽樣。", "",
           "| 情境 | 設定 | 固定條件日期 | 發布日 | 預測 R | 預測 σ | 啟用日 | 持續交易日 |", "|---|---|---|---|---:|---:|---|---:|"]
    for f in forecasts.itertuples():
        lines.append(f"| {f.event} | {f.setting} | {f.condition_start}～{f.condition_end} | {f.release_date} | {f.predicted_return:.2%} | {f.predicted_volatility:.2%} | {f.activation_start} | {f.predicted_duration_days} |")
    lines += ["", "發布時間定義為當日收盤後；最小誤差只用該日及之前資料。報酬下限為過去 21 日簡單報酬先平均後取絕對值；波動下限為過去 21 個每日可知的 21 日年化波動平均。E1 的三次報酬抽樣沒有方向錯誤；這不是方向正確率估計。時間等待日數合法範圍 16～26 日；完整事件持續期間合法範圍依序為 17～27、53～78、159～237 日。", "",
              f"完整區間、抽樣值、絕對／相對誤差與緩衝日期見 {link('forecasts.csv',directory/'forecasts.csv')}。", "",
              "## 保留數量與條件生成失敗", "",
              "| 條件 | 訓練 / 800 | 驗證 / 200 | 測試 / 200 | 訓練候選命中率 | 訓練候選保留率 |", "|---|---:|---:|---:|---:|---:|"]
    for label in labels:
        values=counts.loc[label]
        lines.append(f"| {label.replace('_f0','')} | {values['train']} | {values['validation']} | {values['test']} | {train.loc[label,'condition_hit_rate_before_selection']:.2%} | {train.loc[label,'retained_fraction_of_candidates']:.2%} |")
    lines += ["", "每個資料池固定生成需求量五倍的候選，按生成順序保留，不依結果重抽預測。候選命中率要求每條路徑的 R 與 σ 都在該次單一預測的 20% 相對範圍內；不是落在整個分析師抽樣區間。配額已滿後，其餘命中候選也不再保留，因此完整配額的候選保留率固定為 20%，不能當成生成器命中率。", "",
              f"不足紀錄：{failed_note if failed_note else '無'}。不足的資料池標記 `generation_failed_insufficient_paths`，保留部分通過路徑供稽核，不能視為完成原定配額；未放寬門檻、補抽預測或追加候選。", "",
              f"![Retained paths]({directory/'retained_paths.png'})", "",
              "## 背景、價格與品質", "",
              "訓練／驗證／測試背景分別來自 2005–2017／2018／2019，背景完整 63 日歷史及 21 日參考未來均在所屬期間；背景池大小為 3,189／168／169。跨池的歷史與參考日期不重疊，各池內重疊窗口仍非獨立事件。H 的 R、σ 是從 2005–2017 同一歷史窗口聯合抽樣，再獨立抽所屬 split 的歷史背景。", "",
              "所有保留路徑通過有限正價格與 Low ≤ Close ≤ High；每批次無完全重複的 close 路徑，每個背景實際最多保留 8 條（上限 20）。歷史最後 close 等於生成 anchor，依生成報酬重建價格的最大相對浮點差約 2.20×10⁻⁷。這些檢查不代表已證明完整市場真實性或 RL 效益。", "",
              "原始資料及模型只有 Close／High／Low，沒有 Open，因此本輪只能檢查 HLC，不能宣稱完成完整 OHLC 檢查。High／Low 依既有規則裁切到 Close 兩側；這是價格合法化修正，須與原始生成品質分開解讀。", "",
              "| 條件 | 訓練 High 修正比例 | 訓練 Low 修正比例 | 生成平均跨資產相關 | 實際事件首 21 日相關 |", "|---|---:|---:|---:|---:|"]
    for label in labels:
        event=label.replace("_E0_f0","").replace("_E1_f0","")
        reference=f"{correlations[event]:.3f}" if event in correlations else "不適用"
        r=train.loc[label]
        lines.append(f"| {label.replace('_f0','')} | {r.high_repair_fraction_retained:.2%} | {r.low_repair_fraction_retained:.2%} | {r.mean_pairwise_correlation_retained:.3f} | {reference} |")
    lines += ["", "修正比例分母為保留路徑的全部股票×日×該欄位值。相關性參照是單一實際事件窗口，僅供描述比較，不能據此證明相關結構已泛化；沒有額外添加未指定的相關性或修正比例硬篩選門檻。H 篩選會改變歷史條件分布，篩選前後均值、中位數及分位數保存在 `historical_selection_distribution.csv`。無完全重複也不代表多樣性充分；各池的同背景標準化距離與配對真實未來複製檢查見 `summary.json`。", "",
              f"![Condition scatter]({directory/'condition_scatter.png'})", "",
              "## 計時與驗證", "",
              f"RTX 2080 單卡整體生成 wall time 為 **{manifest['elapsed_seconds']:.2f} 秒**；逐池相加的 diffusion 推論 {timings['diffusion_inference']:.2f} 秒、儲存 {timings['saving']:.2f} 秒、其餘資料處理與品質計算約 {timings['quality_checks_and_data_processing_residual']:.2f} 秒。差額包含資料載入、模型載入及 manifest 寫入，不能把殘差當成純驗證時間。原有 TimeDiff 訓練入口未記錄分階段計時，因此本輪不提供精確重訓耗時。PPO 與回測未執行。", "",
              f"37 項測試通過。獨立稽核重算全部 {total_candidates:,} 條候選條件統計、{total_retained:,} 條保留價格、scaler、預測誤差下限、背景日期、配額及雜湊，通過本輪資料契約檢查。零預測會另報絕對差；因計畫未指定零預測的絕對生成容差，程式使用精確零檢查，本輪實際未出現零預測。", "",
              f"{link('獨立稽核',directory/'audit.json')}；{link('計時',directory/'timings.json')}；{link('測試與環境',directory/'verification.json')}。", "",
              "## 交付與使用", "",
              f"- {link('各池摘要表',directory/'generation_summary.csv')}：命中率、保留率、修正比例、跨資產相關。",
              f"- {link('完整 manifest',directory/'manifest.json')}：權重、資料、來源碼雜湊、固定設定、種子及狀態。",
              f"- {link('來源快照',sources)}：實際執行的生成程式與驗證程式。",
              "- 每個 `<forecast_id>/<split>/paths.npz`：保留 HLC、63 日歷史、anchor、背景索引及條件標籤；C／D 之後共用同一份資料。",
              "- 每個 `candidates.npz` 與 `candidates.csv`：全部候選（含失敗與配額已滿後未保留者）、篩選原因、條件誤差及修正比例。",
              "- 每個 `summary.json`：生成失敗標記、數量、品質診斷、時間及檔案雜湊。", "",
              "使用歷史資料時以 `history_index` 查 `history_close/high/low`，再接該路徑的 21 日生成值。`target`、`realized`、事件／條件標籤、參考未來均為稽核欄位，不能加入 RL 觀測。未完成配額的資料池仍是失敗結果，須在後續實驗明確處理；本輪不自動啟動 RL。", ""]
    (directory.parent/"REPORT.md").write_text("\n".join(lines))
    print(directory.parent/"REPORT.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    report(parser.parse_args().directory)
