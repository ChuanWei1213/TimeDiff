"""Paired, pre/post-filter generation-quality comparison for lambda=.1/.2/.5."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_provider.dow10_cond import load_features
from sample_joint_dow10 import sha256
from scenario_generation import write_json

WEIGHTS=(.1,.2,.5)
SPLITS=("train","validation","test")
SPLIT_LABELS={"train":"訓練","validation":"驗證（2018 背景）","test":"測試（2019 背景）"}
EVENTS={"crash_2020":"2020 急跌","rebound_2020":"2020 反彈","bear_2022":"2022 熊市"}
COLORS={.1:"#0072B2",.2:"#E69F00",.5:"#009E73"}


def short(fid):
    if fid=="H_historical":
        return "H 歷史條件"
    event,setting,_=fid.rsplit("_",2)
    return f"{EVENTS[event]} {setting}"


def safe_mean(x):
    x=np.asarray(x)
    good=np.isfinite(x)
    return float(x[good].mean()) if good.any() else np.nan


def correlation_matrices(close):
    centered=close-close.mean(axis=1,keepdims=True)
    denom=np.sqrt(np.square(centered).sum(axis=1,keepdims=True))
    scaled=np.divide(centered,denom,out=np.full_like(centered,np.nan),where=denom>0)
    return np.einsum("nta,ntb->nab",scaled,scaled)


def independent_statistics(close):
    daily_gross=np.exp(close).mean(axis=2)
    daily_log=np.log(daily_gross)
    return np.column_stack([daily_gross.prod(axis=1)-1,daily_log.std(axis=1,ddof=1)*np.sqrt(252)]),daily_log


def pair_metrics(close,daily_log,background,source,indices,scale,historical):
    groups=defaultdict(list)
    for i in indices:
        key=(int(background[i]),int(source[i])) if historical else (int(background[i]),)
        groups[key].append(int(i))
    a,b=[],[]
    for ids in groups.values():
        a.extend(ids[:-1]);b.extend(ids[1:])
    if not a:
        return {"shape_pairs":0,"centered_close_rmse_median":np.nan,"unitvar_centered_close_rmse_median":np.nan,"close_rmse_median":np.nan,"pair_portfolio_correlation_median":np.nan},pd.DataFrame()
    a,b=np.array(a),np.array(b)
    normalized=close/scale
    centered=normalized-normalized.mean(axis=1,keepdims=True)
    rmse=np.sqrt(np.square(normalized[a]-normalized[b]).mean(axis=(1,2)))
    shape_rmse=np.sqrt(np.square(centered[a]-centered[b]).mean(axis=(1,2)))
    # Remove each path/asset's volatility as well as its drift. This separates
    # changes in temporal pattern from distance reductions caused by lower vol.
    path_scale=np.sqrt(np.square(centered).mean(axis=1,keepdims=True))
    unit=np.divide(centered,path_scale,out=np.full_like(centered,np.nan),where=path_scale>0)
    unit_rmse=np.sqrt(np.square(unit[a]-unit[b]).mean(axis=(1,2)))
    plog=daily_log-daily_log.mean(axis=1,keepdims=True)
    denominator=np.sqrt(np.square(plog[a]).sum(axis=1)*np.square(plog[b]).sum(axis=1))
    corr=np.divide((plog[a]*plog[b]).sum(axis=1),denominator,out=np.full(len(a),np.nan),where=denominator>0)
    pairs=pd.DataFrame({"candidate_a":a,"candidate_b":b,"background_id":background[a],"condition_source_id":source[a],"close_rmse":rmse,"centered_close_rmse":shape_rmse,"unitvar_centered_close_rmse":unit_rmse,"portfolio_correlation":corr})
    return {"shape_pairs":len(a),"centered_close_rmse_median":float(np.median(shape_rmse)),"unitvar_centered_close_rmse_median":float(np.nanmedian(unit_rmse)),"close_rmse_median":float(np.median(rmse)),"pair_portfolio_correlation_median":float(np.nanmedian(corr))},pairs


def collect(root,baseline):
    locations={.1:baseline,.2:root/"lambda_0p2",.5:root/"lambda_0p5"}
    baseline_manifest=json.loads((baseline/"generation/manifest.json").read_text())
    prices,features=load_features(baseline_manifest["data"])
    true_raw=features.to_numpy(dtype=np.float64)
    forecasts=pd.read_csv(baseline/"generation/forecasts.csv").set_index("forecast_id")
    reference_matrices={}
    for fid,row in forecasts.iterrows():
        r=features.loc[row.condition_start:row.condition_end].to_numpy()[:,::3]
        reference_matrices[fid]=correlation_matrices(r[None])[0]
    all_metrics,pair_tables,alignment,cohorts,model_rows=[],[],[],{},[]
    mask=~np.eye(10,dtype=bool)
    for weight,location in locations.items():
        generation=location/"generation"
        m=json.loads((generation/"manifest.json").read_text())
        assert m["generator_metadata"]["args"]["lambda_condition"]==weight
        assert sha256(m["checkpoint"])==m["checkpoint_sha256"]
        assert m["data_sha256"]==baseline_manifest["data_sha256"]
        for field in ("batch_size","forecast_seed","generation_seed","generation_relative_tolerance","candidate_multiplier","splits"):
            assert m[field]==baseline_manifest[field],field
        for filename in ("forecasts.csv","train_background_pool.csv","validation_background_pool.csv","test_background_pool.csv"):
            assert sha256(generation/filename)==sha256(baseline/"generation"/filename)
        meta=m["generator_metadata"]
        for field in ("feature_scaler","condition_scaler","split_windows"):
            assert meta[field]==baseline_manifest["generator_metadata"][field]
        train_config=meta["training_config"]
        for field,expected in baseline_manifest["generator_metadata"]["training_config"].items():
            if field not in ("out","lambda_condition"):
                if field=="data":
                    assert (ROOT/str(train_config[field])).resolve()==(ROOT/str(expected)).resolve(),field
                else:
                    assert str(train_config[field])==str(expected),field
        timing=json.loads((location/"training_timing.json").read_text()) if weight!=.1 else {}
        model_rows.append({"weight":weight,"best_step":meta["best_step"],"validation_condition_mse":meta["best_validation_condition_mse"],"checkpoint_sha256":m["checkpoint_sha256"],"training_wall_seconds":timing.get("wall_seconds",np.nan),"training_validation_seconds":timing.get("validation_seconds",np.nan),"generation_wall_seconds":m["elapsed_seconds"],"generation_status":m["status"]})
        scale=np.asarray(meta["feature_scaler"]["scale"])[::3]
        condition_scale=np.asarray(meta["condition_scaler"]["scale"])
        for summary in m["summaries"]:
            fid,split=summary["forecast_id"],summary["split"]
            folder=generation/fid/split
            for name in ("candidates.npz","candidates.csv","paths.npz"):
                assert sha256(folder/name)==summary["artifacts_sha256"][name]
            table=pd.read_csv(folder/"candidates.csv")
            with np.load(folder/"candidates.npz") as saved:
                raw=saved["raw_features"].copy()
                targets=saved["target"].copy()
                realized=saved["realized"].copy()
                keep=saved["retained"].copy()
                background=saved["background_id"].copy()
                source=saved["condition_source_id"].copy()
            if weight!=.1:
                with np.load(baseline/"generation"/fid/split/"candidates.npz") as expected:
                    for name,actual in (("background_id",background),("target",targets),("condition_source_id",source)):
                        np.testing.assert_array_equal(actual,expected[name])
            close=raw[...,::3].astype(np.float64)
            actual,daily_log=independent_statistics(close)
            np.testing.assert_allclose(actual,realized,rtol=2e-12,atol=2e-13)
            hit=(np.abs(actual-targets)<=.2*np.abs(targets)).all(axis=1)
            np.testing.assert_array_equal(hit,table.condition_hit)
            matrix=correlation_matrices(close)
            if fid=="H_historical":
                ref=np.stack([true_raw[s:s+21,::3] for s in source])
                reference=correlation_matrices(ref)
            else:
                reference=np.repeat(reference_matrices[fid][None],len(raw),axis=0)
            matrix_rmse=np.sqrt(np.square(matrix-reference)[:,mask].mean(axis=1))
            error=actual-targets
            relative=np.divide(np.abs(error),np.abs(targets),out=np.full_like(error,np.nan),where=targets!=0)
            np.testing.assert_array_equal(keep,table.retained)
            alignment.append({"weight":weight,"forecast_id":fid,"split":split,"candidates":len(raw),"paired_inputs_verified":True})
            cohorts[(weight,fid,split)]={"actual":actual,"target":targets,"keep":keep,"hit":hit,"background":background,"source":source}
            for stage,indices in (("all",np.arange(len(raw))),("retained",np.flatnonzero(keep))):
                assert len(indices)>0, f"No paths in {weight}/{fid}/{split}/{stage}"
                row={"weight":weight,"forecast_id":fid,"split":split,"stage":stage,
                     "n":len(indices),"requested":summary["requested"],"candidate_count":len(raw),"retained_count":int(keep.sum()),
                     "quota_complete":bool(keep.sum()==summary["requested"]),
                     "joint_hit_rate":float(hit[indices].mean()),
                     "return_hit_rate":float((relative[indices,0]<=.2).mean()),"volatility_hit_rate":float((relative[indices,1]<=.2).mean()),
                     "return_mae":float(np.abs(error[indices,0]).mean()),"volatility_mae":float(np.abs(error[indices,1]).mean()),
                     "return_bias":float(error[indices,0].mean()),"volatility_bias":float(error[indices,1].mean()),
                     "return_median_relative_error":float(np.nanmedian(relative[indices,0])),
                     "volatility_median_relative_error":float(np.nanmedian(relative[indices,1])),
                     "return_p90_relative_error":float(np.nanquantile(relative[indices,0],.9)),
                     "volatility_p90_relative_error":float(np.nanquantile(relative[indices,1],.9)),
                     "condition_mse_z":float(np.square(error[indices]/condition_scale).mean()),
                     "target_return_mean":float(targets[indices,0].mean()),"target_volatility_mean":float(targets[indices,1].mean()),
                     "generated_return_mean":float(actual[indices,0].mean()),"generated_volatility_mean":float(actual[indices,1].mean()),
                     "return_direction_wrong_rate":float((actual[indices,0]*targets[indices,0]<0).mean()),
                     "high_repair_fraction":float((raw[indices,:,1::3]<0).mean()),
                     "low_repair_fraction":float((raw[indices,:,2::3]>0).mean()),
                     "high_repair_mean_price_fraction":float((-np.expm1(np.minimum(raw[indices,:,1::3].astype(np.float64),0))).mean()),
                     "low_repair_mean_price_fraction":float(np.expm1(np.maximum(raw[indices,:,2::3].astype(np.float64),0)).mean()),
                     "mean_asset_correlation":safe_mean(matrix[indices][:,mask]),
                     "reference_asset_correlation":safe_mean(reference[indices][:,mask]),
                     "correlation_matrix_rmse":safe_mean(matrix_rmse[indices]),
                     "max_daily_abs_log_return_p99":float(np.quantile(np.abs(close[indices]).max(axis=(1,2)),.99)),
                     "invalid_price_count":int((~table.prices_valid.iloc[indices]).sum()),
                     "duplicate_close_fraction":1-len({hashlib.sha256(x.tobytes()).hexdigest() for x in close[indices]})/len(indices),
                     "n_backgrounds":len(np.unique(background[indices]))}
                diversity,pairs=pair_metrics(close,daily_log,background,source,indices,scale,fid=="H_historical")
                row.update(diversity)
                if len(pairs):
                    pairs.insert(0,"stage",stage);pairs.insert(0,"split",split);pairs.insert(0,"forecast_id",fid);pairs.insert(0,"weight",weight)
                    pair_tables.append(pairs)
                all_metrics.append(row)
    new_inits=[json.loads((locations[w]/"initialization.json").read_text()) for w in (.2,.5)]
    assert new_inits[0]==new_inits[1],"The two new models did not start from identical parameters"
    # The 'all' shape pairs use exactly the same candidate IDs at all weights.
    pairs=pd.concat(pair_tables,ignore_index=True)
    for (fid,split),group in pairs[pairs.stage=="all"].groupby(["forecast_id","split"]):
        reference=group[group.weight==.1][["candidate_a","candidate_b","background_id","condition_source_id"]].reset_index(drop=True)
        for w in (.2,.5):
            actual=group[group.weight==w][reference.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual,reference)
    return pd.DataFrame(all_metrics),pairs,pd.DataFrame(model_rows),cohorts,forecasts,locations,alignment,new_inits[0]


def plot_comparison(out,metrics,models,cohorts,forecasts,locations):
    font=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
    fig,ax=plt.subplots(figsize=(10,4.4),layout="constrained")
    for w in WEIGHTS:
        curve=pd.read_csv(locations[w]/"train/training.csv")
        ax.plot(curve.step,curve.validation_condition_mse,color=COLORS[w],label=f"λ={w}",lw=1.4)
        m=models[models.weight==w].iloc[0]
        ax.scatter([m.best_step],[m.validation_condition_mse],color=COLORS[w],s=45,zorder=4)
    ax.set(xlabel="Diffusion 更新步數",ylabel="2018 條件 MSE（訓練條件 z 單位）",title="同一個 2018 選模指標；圓點為各自最佳 checkpoint")
    ax.legend(frameon=False,ncols=3)
    fig.savefig(out/"validation_learning_curves.png",dpi=180)
    plt.close(fig)
    all_rows=metrics[metrics.stage=="all"]
    ids=list(forecasts.index)+["H_historical"]
    fig,axes=plt.subplots(1,3,figsize=(14,6.2),layout="constrained")
    for ax,split in zip(axes,SPLITS):
        matrix=all_rows[all_rows.split==split].pivot(index="forecast_id",columns="weight",values="joint_hit_rate").loc[ids,list(WEIGHTS)]
        image=ax.imshow(matrix.to_numpy(),vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set_xticks(range(3),[f"λ={w}" for w in WEIGHTS])
        ax.set_yticks(range(len(ids)),[short(fid) for fid in ids])
        ax.set_title(SPLIT_LABELS[split])
        for i in range(len(ids)):
            for j in range(3):
                v=matrix.iloc[i,j]
                ax.text(j,i,f"{v:.1%}",ha="center",va="center",color="white" if v>.57 else "black",fontsize=10)
    fig.colorbar(image,ax=axes,shrink=.75,label="篩選前報酬與波動聯合命中率")
    fig.savefig(out/"joint_hit_rates.png",dpi=180)
    plt.close(fig)
    for split in SPLITS:
        for setting in ("E0","E1"):
            fig,axes=plt.subplots(3,3,figsize=(16,12.4))
            for row,event in enumerate(EVENTS):
                fid=f"{event}_{setting}_f0"
                groups=[cohorts[(w,fid,split)] for w in WEIGHTS]
                target=groups[0]["target"][0]
                lo,hi=target-.2*np.abs(target),target+.2*np.abs(target)
                together=np.concatenate([g["actual"] for g in groups]+[lo[None],hi[None]])
                low,high=together.min(axis=0),together.max(axis=0)
                margin=np.maximum(high-low,.001)*.06
                for col,w in enumerate(WEIGHTS):
                    ax=axes[row,col];g=groups[col]
                    for sel,color,size,alpha in ((~g["hit"],"#94A3B8",5,.25),(g["hit"] & ~g["keep"],"#009E73",5,.3),(g["keep"],"#0072B2",7,.55)):
                        ax.scatter(g["actual"][sel,0],g["actual"][sel,1],s=size,color=color,alpha=alpha,linewidths=0,rasterized=True)
                    ax.add_patch(Rectangle(lo,*(hi-lo),fill=False,edgecolor="#D55E00",linestyle="--",lw=1.2,zorder=4))
                    ax.scatter(*target,marker="*",s=120,color="#D55E00",edgecolors="#7C2D12",linewidths=.4,zorder=5)
                    hit=g["hit"].mean()
                    ax.set(xlim=(low[0]-margin[0],high[0]+margin[0]),ylim=(max(0,low[1]-margin[1]),high[1]+margin[1]),
                           xlabel="21 日報酬率",ylabel="年化波動率",title=f"{EVENTS[event]} {setting} · λ={w}\n命中 {hit:.1%}；保留 {g['keep'].sum():,}")
                    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                    ax.grid(alpha=.1,lw=.5)
            fig.suptitle(f"{SPLIT_LABELS[split]}｜同一背景與預測目標的 loss 權重比較",fontsize=15,y=.995)
            handles=[Line2D([],[],ls="none",marker="o",color="#0072B2",label="保留"),Line2D([],[],ls="none",marker="o",color="#009E73",label="命中未保留"),Line2D([],[],ls="none",marker="o",color="#94A3B8",label="未命中"),Line2D([],[],ls="--",color="#D55E00",marker="*",label="目標／各軸允許 ±20%")]
            fig.legend(handles=handles,loc="lower center",ncols=4,frameon=False)
            fig.subplots_adjust(left=.065,right=.99,top=.93,bottom=.08,hspace=.38,wspace=.28)
            fig.savefig(out/f"scatter_{split}_{setting}.png",dpi=155)
            plt.close(fig)
    # Compare quality BEFORE selection so different retained subsets cannot
    # masquerade as a causal improvement in the generator's path shapes.
    val=all_rows[(all_rows.split=="validation") & (all_rows.forecast_id!="H_historical")]
    fig,axes=plt.subplots(1,3,figsize=(16,5.6),layout="constrained")
    panels=[("high_repair_fraction","High 修正比例",True),("low_repair_fraction","Low 修正比例",True),("centered_close_rmse_median","同背景、同條件路徑形狀距離",False)]
    event_ids=list(forecasts.index)
    xx=np.arange(len(event_ids))
    for ax,(metric,title,ispercent) in zip(axes,panels):
        matrix=val.pivot(index="forecast_id",columns="weight",values=metric).loc[event_ids]
        for j,w in enumerate(WEIGHTS):
            ax.bar(xx+(j-1)*.25,matrix[w],width=.23,color=COLORS[w],label=f"λ={w}")
        ax.set_xticks(xx,[short(fid) for fid in event_ids],rotation=38,ha="right",fontsize=9)
        ax.set_title(title)
        if ispercent:ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False,ncols=3,fontsize=8)
    fig.suptitle("2018 背景、篩選前：修正比例越低越好；距離縮小需留意多樣性取捨",fontsize=13)
    fig.savefig(out/"repair_and_shape_diversity.png",dpi=180)
    plt.close(fig)


def write_report(out,metrics,pairs,models,cohorts,forecasts,locations):
    pre=metrics[metrics.stage=="all"].copy()
    kept=metrics[metrics.stage=="retained"].copy()
    aggregate=[]
    for (w,split),group in pre.groupby(["weight","split"]):
        n=group.n.sum()
        aggregate.append({"weight":w,"split":split,"candidates":int(n),"retained":int(group.retained_count.sum()),
                          "quota":int(group.requested.sum()),"complete_pools":int(group.quota_complete.sum()),"total_pools":len(group),
                          "joint_hit_rate":float(np.average(group.joint_hit_rate,weights=group.n)),
                          "high_repair_fraction":float(np.average(group.high_repair_fraction,weights=group.n)),
                          "low_repair_fraction":float(np.average(group.low_repair_fraction,weights=group.n)),
                          "return_mae":float(np.average(group.return_mae,weights=group.n)),
                          "volatility_mae":float(np.average(group.volatility_mae,weights=group.n))})
    aggregate=pd.DataFrame(aggregate)
    aggregate.to_csv(out/"aggregate_by_split.csv",index=False)
    # Identical path counts per condition make this fixed-mixture aggregate
    # comparable, but the report retains all event-specific rows below.
    global_rows=[]
    for w,g in pre.groupby("weight"):
        global_rows.append({"weight":w,"candidates":int(g.n.sum()),"retained":int(g.retained_count.sum()),"complete_pools":int(g.quota_complete.sum()),
                            "joint_hit_rate":float(np.average(g.joint_hit_rate,weights=g.n)),
                            "high_repair_fraction":float(np.average(g.high_repair_fraction,weights=g.n)),
                            "low_repair_fraction":float(np.average(g.low_repair_fraction,weights=g.n))})
    total=pd.DataFrame(global_rows).set_index("weight")
    total.to_csv(out/"overall_summary.csv")
    best=models.loc[models.validation_condition_mse.idxmin()]
    validation=pre[pre.split=="validation"].set_index(["forecast_id","weight"])
    lookup=lambda fid,w:validation.loc[(fid,w)]
    crash0,crash5=lookup("crash_2020_E0_f0",.1),lookup("crash_2020_E0_f0",.5)
    rebound0,rebound2,rebound5=(lookup("rebound_2020_E0_f0",w) for w in WEIGHTS)
    crash1old,crash1new=lookup("crash_2020_E1_f0",.1),lookup("crash_2020_E1_f0",.5)
    shape_drop0=1-crash5.centered_close_rmse_median/crash0.centered_close_rmse_median
    shape_drop1=1-crash1new.centered_close_rmse_median/crash1old.centered_close_rmse_median
    unit_drop0=1-crash5.unitvar_centered_close_rmse_median/crash0.unitvar_centered_close_rmse_median
    findings=[
        f"**λ=0.5 完成所有配額，但未全面改善每個情境。** 保留 {int(total.loc[.5,'retained']):,} 條、完成 {int(total.loc[.5,'complete_pools'])}/21 池；2018 背景反彈 E0 的命中率仍由 λ=0.1 的 {rebound0.joint_hit_rate:.1%} 降為 {rebound5.joint_hit_rate:.1%}。",
        f"**λ=0.2 的反彈退步主要是波動低估。** 2018 背景反彈 E0 波動 MAE 由 {100*rebound0.volatility_mae:.2f} 增為 {100*rebound2.volatility_mae:.2f} 個百分點，偏差為 {100*rebound2.volatility_bias:+.2f} 個百分點；波動單獨命中率 {rebound2.volatility_hit_rate:.1%}、聯合命中率 {rebound2.joint_hit_rate:.1%}，因此未湊滿配額。",
        f"**λ=0.5 的急跌波動與 High 品質較差。** 2018 背景急跌 E0 波動 MAE 由 {100*crash0.volatility_mae:.2f} 增為 {100*crash5.volatility_mae:.2f} 個百分點；生成波動平均低於目標 {abs(100*crash5.volatility_bias):.2f} 個百分點。High 修正比例由 {crash0.high_repair_fraction:.2%} 升至 {crash5.high_repair_fraction:.2%}。",
        f"**同背景路徑更接近，尚不能宣稱塌縮。** λ=0.5 急跌 E0／E1 去均值距離分別縮小 {shape_drop0:.1%}／{shape_drop1:.1%}；E0 再去除各資產波動尺度後，距離縮小 {unit_drop0:.1%}，每日組合報酬的配對相關中位數由 {crash0.pair_portfolio_correlation_median:.3f} 升為 {crash5.pair_portfolio_correlation_median:.3f}。這些結果顯示相似度增加，未檢出完全重複不代表多樣性已足夠。",
        f"**使用建議：** 按 2018 條件 MSE，λ={best.weight:g} 是這三版中後續前測的優先候選；仍保留 λ=0.1 作為高波動偏差與多樣性對照。λ=0.2 沒有一致優勢，不建議直接取代原預設。正式實驗前仍需鎖定設定及獨立種子；本輪不把事件條件命中率當作已證明 RL 交易改善。",
    ]
    write_json(out/"findings.json",{"findings":findings,"basis":"2018-background rows except overall quota; exploratory single-seed comparison", "best_lambda_by_2018_mse":float(best.weight)})
    lines=["# TimeDiff condition loss 權重比較：0.1、0.2、0.5","",
           f"依唯一選模依據 **2018 真實驗證窗口的條件 MSE**，本輪最低的是 **λ={best.weight:g}**（{best.validation_condition_mse:.6f}）。以下同時比較全部候選與保留後的品質，生成測試結果不反向用來挑 checkpoint。","",
           "本輪只重訓 λ=0.2、0.5，λ=0.1 使用既有 seed=0 checkpoint 與候選。每版本皆為三情境首個 21 日、E0／E1 六組加 H 對照，最多 42,000 條候選；沒有 RL 訓練或交易回測。","",
           "這是已檢視過 2019 合成測試與事件條件結果之後的探索性消融；2019 不再被宣稱是本輪從未看過的獨立證據。事件標籤由事後實現值建立，不能據此證明真實預測能力。","",
           "## 主要判讀","",*['- '+f for f in findings],"",
           "## 條件命中與配額","",
           "| 權重 λ | 候選 | 保留／8,400 | 完成資料池／21 | 篩選前聯合命中率 | 篩選前 High 修正比例 | 篩選前 Low 修正比例 |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for w,row in total.iterrows():
        lines.append(f"| {w:g} | {int(row.candidates):,} | {int(row.retained):,} | {int(row.complete_pools)} | {row.joint_hit_rate:.2%} | {row.high_repair_fraction:.2%} | {row.low_repair_fraction:.2%} |")
    lines += ["","聯合命中率分母為全部候選，要求每條路徑的報酬及波動都在當次單一預測 ±20% 相對範圍內；保留數另受配額、合法價格、每背景 20 條與去重限制。三版本候選背景、單一預測、候選序號、生成種子及 batch size 逐條一致。總表是固定的六事件條件＋一個 H 條件混合，不是自然市場頻率。","",
              f"![命中率比較]({out/'joint_hit_rates.png'})","",
              "| 條件 | λ=0.1 訓練／驗證／測試 | λ=0.2 訓練／驗證／測試 | λ=0.5 訓練／驗證／測試 |","|---|---:|---:|---:|"]
    for fid in list(forecasts.index)+["H_historical"]:
        cells=[]
        for w in WEIGHTS:
            g=pre[(pre.weight==w)&(pre.forecast_id==fid)].set_index("split")
            cells.append("／".join(str(int(g.loc[s,"retained_count"])) for s in SPLITS))
        lines.append(f"| {short(fid)} | "+" | ".join(cells)+" |")
    lines += ["","每組需求仍為 800／200／200。未達配額者保留 `generation_failed_insufficient_paths`；未追加候選、改預測或放寬門檻。","",
              "## 選模與可比性","","| λ | 最佳步數 | 2018 條件 MSE | 重訓 wall time（秒） | 生成 wall time（秒） |","|---:|---:|---:|---:|---:|"]
    for r in models.itertuples():
        seconds=f"{r.training_wall_seconds:.1f}" if np.isfinite(r.training_wall_seconds) else "原輪未計時"
        lines.append(f"| {r.weight:g} | {r.best_step:,} | {r.validation_condition_mse:.6f} | {seconds} | {r.generation_wall_seconds:.1f} |")
    lines += ["","2005–2017 訓練與擬合 scaler，2018 共 231 個真實窗口評分，2019 未參與 checkpoint 選取。各版本均為 AR 預訓練 500 步並固定、diffusion 10,000 步、每 250 步評估、相同初始 seed=0。兩個新模型的實際初始參數雜湊一致；兩者訓練後 AR 參數均與原 λ=0.1 checkpoint 完全一致。","",
              "本輪 λ 是 `diffusion_loss + λ × (return_condition_loss + volatility_condition_loss)` 的權重。條件誤差以訓練標籤 scaler 標準化。2018 條件 MSE 不含 λ 倍數，可跨版本比較；不同 λ 的訓練總 loss 不直接當成同尺度分數。兩張相同型號 GPU 同時執行，計時只供成本參考。","",
              f"![學習曲線]({out/'validation_learning_curves.png'})","",
              "## 篩選前的偏差、修正與多樣性","",
              "以下為 2018 背景候選。報酬／波動 MAE 單位為百分點；High／Low 修正比例以全部股票×日×該欄位值為分母；形狀距離為同背景同條件、去除每條路徑各資產時間平均後，使用共同訓練尺度的 close RMSE。距離越小表示路徑較接近，本身不是品質改善分數。","",
              "| 條件 | λ | 報酬 MAE（pp） | 波動 MAE（pp） | High 修正 | Low 修正 | 平均資產相關 | 形狀距離中位數／配對數 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    val=pre[pre.split=="validation"]
    for fid in list(forecasts.index)+["H_historical"]:
        for w in WEIGHTS:
            r=val[(val.forecast_id==fid)&(val.weight==w)].iloc[0]
            shape=f"{r.centered_close_rmse_median:.3f}／{int(r.shape_pairs)}" if np.isfinite(r.centered_close_rmse_median) else f"不足／{int(r.shape_pairs)}"
            lines.append(f"| {short(fid)} | {w:g} | {100*r.return_mae:.3f} | {100*r.volatility_mae:.3f} | {r.high_repair_fraction:.2%} | {r.low_repair_fraction:.2%} | {r.mean_asset_correlation:.3f} | {shape} |")
    lines += ["",f"![修正及路徑形狀比較]({out/'repair_and_shape_diversity.png'})","",
              "路徑形狀配對在全部候選間使用完全相同的背景與候選索引，故不受保留集合改變影響。原去均值距離仍受波動幅度影響，另以 `unitvar_centered_close_rmse_median` 將每條路徑各資產標準化至單位波動，並檢查組合逐日報酬配對相關，以區分幅度下降與時序形狀收斂。H 還要求相同歷史條件 ID，通常只有極少重複配對，不據此下多樣性結論。零完全重複亦不等於已證明充分多樣性。","",
              "跨資產相關矩陣另與固定事件首 21 日矩陣描述比較；H 與產生其 R／σ 標籤的歷史未來比較。E1 預測與真實事件的 R／σ 不同，相關差距不是嚴格的正確答案。報告不因未指定的相關或裁切閾值淘汰路徑。","",
              "## 保留後品質與篩選效應","",
              "保留後路徑必然通過同一 ±20% 門檻；不能用保留後 100% 命中宣稱生成器完美。保留集合在各 λ 不同，完整篩選前／後的 MAE、偏差、裁切、相關矩陣誤差、重複與路徑距離均在 `quality_metrics.csv`。H 的保留目標分布會因篩選而變，表中另保留其目標報酬／波動均值。","",
              "原始模型只有 Close／High／Low，沒有 Open。合法化修正後的 HLC 通過檢查，不代表原始生成 High／Low 已自然合法，也不等同完整 OHLC 品質。","",
              "## 散布圖","","每列為同一個情境，每欄依序 λ=0.1、0.2、0.5。每點皆為原始候選；星號是固定預測目標，虛線矩形為各軸相對目標 ±20%。同一情境跨 λ 共用座標範圍。",""]
    for split in SPLITS:
        for setting in ("E0","E1"):
            lines += [f"### {SPLIT_LABELS[split]} · {setting}","",f"![{split} {setting}]({out/f'scatter_{split}_{setting}.png'})",""]
    lines += ["## 可重現資料","",f"- [完整前後篩選品質表]({out/'quality_metrics.csv'})。",f"- [相同候選的路徑形狀配對]({out/'shape_pairs.csv'})。",f"- [模型與計時]({out/'models.csv'})。",f"- [配對與來源稽核]({out/'comparison_audit.json'})。"]
    for w,path in locations.items():
        lines.append(f"- λ={w:g}：[checkpoint]({path/'train/model.pt'})；[生成資料]({path/'generation'})。")
    lines += ["","本輪僅有一個開發種子、三個事件窗口；重疊背景與同條件路徑互相依賴。數值差異只作描述，不提供把候選當獨立市場事件的顯著性宣稱，也不代表 RL 表現或真實預測能力。",""]
    (out/"REPORT.md").write_text("\n".join(lines))
    return total,aggregate,float(best.weight)


def run(root,baseline,refresh=False):
    root,baseline=Path(root).resolve(),Path(baseline).resolve()
    out=root/"comparison"
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()) and not refresh:
        raise FileExistsError(f"Refusing to overwrite nonempty comparison: {out}")
    metrics,pairs,models,cohorts,forecasts,locations,alignment,initial=collect(root,baseline)
    metrics.to_csv(out/"quality_metrics.csv",index=False)
    pairs.to_csv(out/"shape_pairs.csv",index=False)
    models.to_csv(out/"models.csv",index=False)
    plot_comparison(out,metrics,models,cohorts,forecasts,locations)
    total,aggregate,best=write_report(out,metrics,pairs,models,cohorts,forecasts,locations)
    audit={"status":"passed","models":3,"cohorts":len(alignment),"candidates":int(metrics[metrics.stage=="all"].n.sum()),
           "initialization_of_new_models":initial,"best_lambda_by_2018_condition_mse":best,
           "checks":["data/scalers/splits identical","original training config changed only output and lambda","frozen AR identical to baseline (worker checks)",
                     "all forecast/background files byte-identical","every candidate background/target/source index identical",
                     "all candidate statistics independently recalculated","saved hit flags independently recalculated",
                     "shape comparisons use the exact same candidate pairs before filtering","source candidate/checkpoint hashes verified"],
           "alignment":alignment,"selection_caveat":"exploratory after inspected baseline diagnostics; checkpoint selection uses only 2018 true conditions",
           "source_files_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/"scripts/run_condition_loss_ablation.py",ROOT/"scripts/audit_scenario_generation.py"]}}
    write_json(out/"comparison_audit.json",audit)
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    write_json(out/"files.sha256.json",{p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name!="files.sha256.json"})
    print(models.to_string(index=False))
    print(total.to_string())
    print(out/"REPORT.md")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--refresh",action="store_true",help="Update this task's existing comparison outputs in place")
    args=p.parse_args()
    run(args.root,args.baseline,args.refresh)
