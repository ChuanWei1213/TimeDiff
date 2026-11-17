"""Plot every saved candidate against its own generation target and gate.

Produces static research figures plus an inline explorer. The explorer embeds
losslessly compressed float64 coordinates, without sampling or rounding.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sample_joint_dow10 import sha256

SPLITS = ("train", "validation", "test")
SPLIT_LABELS = {"train": "訓練", "validation": "驗證", "test": "測試"}
EVENT_LABELS = {"crash_2020": "2020 急跌", "rebound_2020": "2020 反彈", "bear_2022": "2022 熊市"}
COLORS = {"miss": "#94A3B8", "unused": "#009E73", "kept": "#0072B2", "target": "#D55E00"}


def label(forecast_id):
    if forecast_id == "H_historical":
        return "H 歷史條件對照"
    event, setting, _seed = forecast_id.rsplit("_", 2)
    return f"{EVENT_LABELS[event]} · {setting}"


def bounds(target, tolerance):
    target = np.asarray(target, dtype=np.float64)
    lower, upper = target - tolerance*np.abs(target), target + tolerance*np.abs(target)
    lower = np.maximum(lower, [np.nextafter(-1., 0.), 0.])
    return lower, upper


def domain(values, targets, tolerance):
    low, high = bounds(targets, tolerance)
    points = np.concatenate([np.reshape(values, (-1, 2)), np.reshape(low, (-1, 2)), np.reshape(high, (-1, 2))])
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = np.maximum(hi-lo, .001)*.07
    return [[float(lo[0]-margin[0]), float(hi[0]+margin[0])],
            [float(max(0, lo[1]-margin[1])), float(hi[1]+margin[1])]]


def load_data(directory):
    manifest = json.loads((directory/"manifest.json").read_text())
    tolerance = manifest["generation_relative_tolerance"]
    assert 0 < tolerance < 1
    forecasts = pd.read_csv(directory/"forecasts.csv")
    forecast_ids = forecasts.forecast_id.tolist()
    cohorts = {}
    for summary in manifest["summaries"]:
        forecast_id, split = summary["forecast_id"], summary["split"]
        folder = directory/forecast_id/split
        for name in ("candidates.csv", "candidates.npz"):
            assert sha256(folder/name) == summary["artifacts_sha256"][name]
        table = pd.read_csv(folder/"candidates.csv")
        with np.load(folder/"candidates.npz", allow_pickle=False) as saved:
            values, targets = saved["realized"].copy(), saved["target"].copy()
            keep = saved["retained"].copy()
            source = saved["condition_source_id"].copy()
        assert np.isfinite(values).all() and np.isfinite(targets).all()
        assert np.array_equal(table.candidate_id, np.arange(len(table)))
        np.testing.assert_allclose(values, table[["generated_return", "generated_volatility"]], rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(keep, table.retained)
        hit = table.condition_hit.to_numpy(dtype=bool)
        recomputed = (np.abs(values-targets) <= tolerance*np.abs(targets)).all(axis=1)
        np.testing.assert_array_equal(hit, recomputed)
        eligible = hit & table.prices_valid.to_numpy(dtype=bool)
        status = np.where(keep, 2, np.where(eligible, 1, 0)).astype(np.uint8)
        assert len(values) == summary["generated"] and keep.sum() == summary["retained"]
        if forecast_id != "H_historical":
            np.testing.assert_array_equal(targets, np.repeat(targets[:1], len(targets), axis=0))
        else:
            for s in np.unique(source):
                group = targets[source == s]
                np.testing.assert_array_equal(group, np.repeat(group[:1], len(group), axis=0))
        cohorts[(forecast_id, split)] = dict(values=values, targets=targets, keep=keep,
                                             status=status, source=source, requested=summary["requested"])
    domains = {}
    for event in EVENT_LABELS:
        groups = [cohorts[(fid,split)] for fid in forecast_ids if fid.startswith(event+"_") for split in SPLITS]
        domains[event] = domain(np.concatenate([g["values"] for g in groups]),
                                np.concatenate([g["targets"][:1] for g in groups]), tolerance)
    return manifest, forecast_ids, cohorts, domains


def legend():
    return [Line2D([], [], linestyle="none", marker="o", markersize=5, color=COLORS["kept"], label="保留路徑"),
            Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="none", color=COLORS["unused"], label="命中但未保留"),
            Line2D([], [], linestyle="none", marker="o", markersize=5, color=COLORS["miss"], label="未命中／價格不合法"),
            Line2D([], [], linestyle="none", marker="*", markersize=10, color=COLORS["target"], label="預測目標"),
            Patch(facecolor=COLORS["target"], edgecolor=COLORS["target"], alpha=.18, linestyle="--", label="生成允許範圍（各軸 ±20%）")]


def draw_panel(ax, group, target, tolerance, limits, title, with_bounds=True):
    values, status = group["values"], group["status"]
    for code, key, marker, alpha in ((0,"miss","o",.24), (1,"unused","o",.35), (2,"kept","o",.65)):
        selected = status == code
        if code == 1:
            ax.scatter(values[selected,0], values[selected,1], s=8, facecolors="none", edgecolors=COLORS[key], linewidths=.4, alpha=alpha, rasterized=True)
        else:
            ax.scatter(values[selected,0], values[selected,1], s=8 if code == 2 else 6,
                       color=COLORS[key], alpha=alpha, marker=marker, linewidths=0, rasterized=True)
    low, high = bounds(target,tolerance)
    ax.add_patch(Rectangle(low, *(high-low), facecolor=COLORS["target"], alpha=.075, zorder=0))
    ax.add_patch(Rectangle(low, *(high-low), fill=False, edgecolor=COLORS["target"], linestyle="--", linewidth=1.35, zorder=4))
    ax.scatter(*target, marker="*", s=185, color=COLORS["target"], edgecolors="#7C2D12", linewidths=.5, zorder=5)
    ax.set(xlim=limits[0], ylim=limits[1], xlabel="21 日組合報酬率", ylabel="年化波動率", title=title)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=.12, linewidth=.5)
    ax.set_axisbelow(True)
    target_text = f"目標 R={target[0]:.2%}，σ={target[1]:.2%}"
    if with_bounds:
        target_text += f"\nR [{low[0]:.2%}, {high[0]:.2%}]\nσ [{low[1]:.2%}, {high[1]:.2%}]"
    ax.text(.025, .98, target_text, transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=3))


def save_static(out, ids, cohorts, domains, tolerance):
    figure_records = []
    for fid in ids:
        event = fid.rsplit("_",2)[0]
        fig, axes = plt.subplots(1, 3, figsize=(17,5.3))
        for ax, split in zip(axes, SPLITS):
            group = cohorts[(fid,split)]
            draw_panel(ax, group, group["targets"][0], tolerance, domains[event],
                       f"{SPLIT_LABELS[split]}：保留 {group['keep'].sum():,}/{group['requested']:,}；候選 {len(group['values']):,}")
        fig.suptitle(f"{label(fid)}｜報酬與波動率", fontsize=16, y=.99)
        fig.legend(handles=legend(), loc="lower center", ncol=5, frameon=False, fontsize=9)
        fig.subplots_adjust(left=.065,right=.985,bottom=.19,top=.84,wspace=.28)
        name=f"{fid}.png"
        fig.savefig(out/name,dpi=170)
        plt.close(fig)
        figure_records.append({"file":name,"forecast_id":fid,"splits":list(SPLITS)})
    for split in SPLITS:
        fig,axes=plt.subplots(3,2,figsize=(12.5,13.7))
        for ax,fid in zip(axes.flat, ids):
            group=cohorts[(fid,split)]
            event=fid.rsplit("_",2)[0]
            draw_panel(ax,group,group["targets"][0],tolerance,domains[event],
                       f"{label(fid)}｜保留 {group['keep'].sum():,}/{group['requested']:,}")
        fig.suptitle(f"{SPLIT_LABELS[split]}資料｜每點為一條 21 日候選路徑",fontsize=16,y=.995)
        fig.legend(handles=legend(),loc="lower center",ncol=3,frameon=False,fontsize=10)
        fig.subplots_adjust(left=.08,right=.985,bottom=.095,top=.95,hspace=.35,wspace=.28)
        name=f"overview_{split}.png"
        fig.savefig(out/name,dpi=160)
        plt.close(fig)
        figure_records.append({"file":name,"split":split,"forecast_ids":ids})
    # H has a different R/sigma target for each empirical source window.
    # This overview shows all generated and target points, not a false shared gate.
    if ("H_historical","train") in cohorts:
        fig,axes=plt.subplots(1,3,figsize=(17,5.6))
        for ax,split in zip(axes,SPLITS):
            g=cohorts[("H_historical",split)]
            ax.scatter(g["targets"][:,0],g["targets"][:,1],marker="x",s=7,color=COLORS["target"],alpha=.2,label="逐條歷史目標")
            for code,key in ((0,"miss"),(1,"unused"),(2,"kept")):
                sel=g["status"]==code
                ax.scatter(g["values"][sel,0],g["values"][sel,1],s=8,color=COLORS[key],alpha=.4 if code==2 else .15,linewidths=0)
            ax.set(xlabel="21 日組合報酬率",ylabel="年化波動率",title=f"{SPLIT_LABELS[split]}：{len(g['values']):,} 候選，{g['keep'].sum():,} 保留")
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(alpha=.12,linewidth=.5)
        fig.suptitle("H 歷史條件對照｜橘叉為各條路徑的目標，沒有共用的單一誤差框",fontsize=15,y=.98)
        fig.text(.5,.035,"每個歷史條件的目標與 ±20% 誤差框可在互動圖中逐一切換。",ha="center",fontsize=11)
        fig.subplots_adjust(left=.065,right=.985,bottom=.17,top=.84,wspace=.28)
        fig.savefig(out/"H_historical_overview.png",dpi=170)
        plt.close(fig)
        figure_records.append({"file":"H_historical_overview.png","forecast_id":"H_historical","splits":list(SPLITS)})
    return figure_records


def inline_bundle(out, ids, cohorts, domains, tolerance):
    blocks=[]
    size=0
    def add(array,kind):
        nonlocal size
        array=np.asarray(array)
        if kind=="f64":
            a=np.ascontiguousarray(array,dtype="<f8").ravel()
            blob=a.view(np.uint8).reshape(-1,8).T.copy().tobytes()
        elif kind=="i32":
            blob=np.asarray(array,dtype="<i4").tobytes()
        else:
            blob=np.asarray(array,dtype="uint8").tobytes()
        descriptor={"offset":size,"count":int(array.size),"kind":kind}
        blocks.append(blob)
        size+=len(blob)
        return descriptor
    metadata={"tolerance":tolerance,"ids":ids.copy(),"labels":{fid:label(fid) for fid in ids},
              "splits":SPLIT_LABELS,"domains":{},"cohorts":{},"total_candidates":sum(len(g["values"]) for g in cohorts.values())}
    if ("H_historical","train") in cohorts:
        metadata["ids"].append("H_historical")
        metadata["labels"]["H_historical"]=label("H_historical")
    for fid in metadata["ids"]:
        if fid!="H_historical":
            metadata["domains"][fid]=domains[fid.rsplit("_",2)[0]]
        for split in SPLITS:
            g=cohorts[(fid,split)]
            record={"n":len(g["values"]),"requested":g["requested"],
                    "values":add(g["values"],"f64"),"status":add(g["status"],"u8")}
            if fid=="H_historical":
                record["targets"]=add(g["targets"],"f64")
                record["source"]=add(g["source"],"i32")
            else:
                record["target"]=g["targets"][0].tolist()
            metadata["cohorts"][f"{fid}/{split}"]=record
    raw=b"".join(blocks)
    compressed=gzip.compress(raw,compresslevel=9,mtime=0)
    assert gzip.decompress(compressed)==raw
    payload=base64.b64encode(compressed).decode("ascii")
    template=(ROOT/"scripts/templates/scenario-scatter.html").read_text()
    html=template.replace("__SCATTER_METADATA__",json.dumps(metadata,ensure_ascii=False,separators=(",",":"))).replace("__SCATTER_PAYLOAD__",payload)
    assert "__SCATTER_" not in html
    assert len(html.encode()) < 1_000_000, f"Inline fragment too large: {len(html.encode())} bytes"
    (out/"return-volatility-scatter.html").write_text(html)
    # Verify every embedded block by decoding its lossless byte representation.
    for key,record in metadata["cohorts"].items():
        fid,split=key.split("/")
        g=cohorts[(fid,split)]
        for field,expected in (("values",g["values"]),("status",g["status"]),("targets",g["targets"]),("source",g["source"])):
            if field not in record:
                continue
            d=record[field]
            width={"f64":8,"i32":4,"u8":1}[d["kind"]]
            b=raw[d["offset"]:d["offset"]+d["count"]*width]
            if d["kind"]=="f64":
                restored=np.frombuffer(np.frombuffer(b,dtype=np.uint8).reshape(8,-1).T.copy().tobytes(),dtype="<f8")
            else:
                restored=np.frombuffer(b,dtype="<i4" if d["kind"]=="i32" else "uint8")
            np.testing.assert_array_equal(restored,expected.ravel())
    return {"file":"return-volatility-scatter.html","bytes":len(html.encode()),"coordinate_encoding":"lossless gzip, byte-shuffled float64; no sampling or rounding",
            "candidate_count":metadata["total_candidates"],"cohort_count":len(cohorts)}


def run(directory,out):
    directory,out=Path(directory).resolve(),Path(out).resolve()
    manifest,ids,cohorts,domains=load_data(directory)
    tolerance=manifest["generation_relative_tolerance"]
    assert np.allclose(bounds([-.1,.2],.2),[[-.12,.16],[-.08,.24]])
    font=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
    out.mkdir(parents=True,exist_ok=False)
    records=save_static(out,ids,cohorts,domains,tolerance)
    interactive=inline_bundle(out,ids,cohorts,domains,tolerance)
    bounds_rows=[]
    counts=[]
    for (fid,split),g in cohorts.items():
        counts.append({"forecast_id":fid,"split":split,"candidate_count":len(g["values"]),"retained":int((g["status"]==2).sum()),"hit_not_retained":int((g["status"]==1).sum()),"miss_or_invalid":int((g["status"]==0).sum())})
        sources=np.unique(g["source"]) if fid=="H_historical" else [-1]
        for source in sources:
            selected=(g["source"]==source) if fid=="H_historical" else np.ones(len(g["values"]),dtype=bool)
            target=g["targets"][selected][0]
            low,high=bounds(target,tolerance)
            bounds_rows.append({"forecast_id":fid,"split":split,"condition_source_id":int(source),"target_return":target[0],"target_volatility":target[1],"return_lower":low[0],"return_upper":high[0],"volatility_lower":low[1],"volatility_upper":high[1],"n_candidates":int(selected.sum()),"n_retained":int((g["keep"] & selected).sum())})
    pd.DataFrame(bounds_rows).to_csv(out/"target_bounds.csv",index=False)
    pd.DataFrame(counts).to_csv(out/"plotted_counts.csv",index=False)
    lines=["# 各條件的報酬—波動率散布圖","","每個點是一條合成的 21 日 Dow 10 等權組合路徑。所有 42,000 條候選都繪出，未重新生成、抽樣或刪除失敗路徑。","",
           "- 橘色星號：當次預測目標。","- 橘色虛線矩形：生成路徑的 R 與 σ 各允許相對目標 ±20%；不是分析師預測抽樣區間，也不是信賴區間。",
           "- 藍色實心點：保留路徑。","- 綠色空心點：命中但未保留（本輪因配額已滿）。","- 灰點：未命中或價格不合法。","",
           "各軸都用百分比。報酬為 21 日累積簡單報酬，波動為市場日對數報酬的樣本標準差乘 √252。同一事件的 E0／E1 與三個 split 共用座標範圍，方便比較。","",
           "## 逐情境圖（每張含訓練、驗證、測試）",""]
    for fid in ids:
        lines += [f"### {label(fid)}","",f"![{label(fid)}]({out/f'{fid}.png'})",""]
    lines += ["## H 歷史條件對照","","H 的每個歷史條件有各自的目標與誤差框，沒有共同的單一預測目標。總覽橘叉顯示逐條目標；互動圖可依 split 與歷史條件 ID 選取任一條件，檢視其星號、誤差框及全部對應候選。","",f"![H 歷史條件總覽]({out/'H_historical_overview.png'})","",
              "## 其他檔案","",f"- [全部條件的互動散布圖]({out/'return-volatility-scatter.html'})。",
              f"- [逐條件目標與允許端點]({out/'target_bounds.csv'})。",f"- [繪圖點數核對表]({out/'plotted_counts.csv'})。","",
              "互動圖完整保存原始 float64 統計值，採無損壓縮，不降低精度。候選 ID 可回查原始 candidates.csv。資料條件與原始生成門檻均未修改。",""]
    (out/"README.md").write_text("\n".join(lines))
    shutil.copy2(Path(__file__),out/"plot_scenario_scatter.py")
    shutil.copy2(ROOT/"scripts/templates/scenario-scatter.html",out/"scenario-scatter-template.html")
    checks={"status":"passed","source_manifest_sha256":sha256(directory/"manifest.json"),"candidate_count":sum(c["candidate_count"] for c in counts),"retained_count":sum(c["retained"] for c in counts),"cohorts":counts,"tolerance":tolerance,"plots":records,"interactive":interactive,
            "checks":["source candidate hashes unchanged","all original candidates included","per-path targets and saved hit flags agree","negative-return bounds correctly ordered","all target/tolerance overlays inside domains","inline coordinates decode exactly to original float64"]}
    (out/"plot_audit.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"out":str(out),"png_count":len(records),"candidates":checks["candidate_count"],"retained":checks["retained_count"],"interactive_bytes":interactive["bytes"]},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.directory,args.out)
