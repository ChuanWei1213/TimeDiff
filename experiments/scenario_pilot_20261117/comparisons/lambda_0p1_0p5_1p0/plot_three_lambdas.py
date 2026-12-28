"""Three matched versions; show all candidates and selected paths on shared axes."""
from pathlib import Path
import json,hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiment_paths import EXPERIMENT_ROOT, ROOT as PROJECT_ROOT

P = EXPERIMENT_ROOT / 'lambda_extension_20261116'
ROOT = PROJECT_ROOT / 'outputs/dow10/conditional/scenario_pilot'
sources={.1:ROOT/'run_20261114/generation',.5:ROOT/'loss_ablation_20261115/lambda_0p5/generation',1.0:P/'lambda_1p0/generation'}
events=['crash_2020','rebound_2020','bear_2022']
names=['2020 急跌 E0','2020 反彈 E0','2022 熊市 E0']
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
 'font.size':11,'axes.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,
 'grid.color':'#e2e8f0','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
data={};inputs={};rows=[]
for lam,src in sources.items():
 manifest=json.loads((src/'manifest.json').read_text())
 assert manifest['generator_metadata']['training_config']['lambda_condition']==lam
 assert manifest['generation_relative_tolerance']==.2
 for ev in events:
  for split in ['train','validation','test']:
   p=src/(ev+'_E0_f0')/split/'candidates.csv';d=pd.read_csv(p)
   assert len(d)==(4000 if split=='train' else 1000)
   assert d.target_return.nunique()==1 and d.target_volatility.nunique()==1
   target=d[['target_return','target_volatility']].iloc[0].to_numpy()
   hits=(np.abs(d.generated_return-target[0])<=.2*abs(target[0]))&(np.abs(d.generated_volatility-target[1])<=.2*abs(target[1]))
   assert np.array_equal(hits,d.condition_hit)
   assert d.loc[d.retained,['condition_hit','prices_valid']].all().all()
   data[(lam,ev,split)]=d
   inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
   rows.append({'lambda':lam,'event':ev,'split':split,'candidates':len(d),'hits':int(hits.sum()),
    'hit_rate':float(hits.mean()),'retained':int(d.retained.sum()),
    'target_return':target[0],'target_volatility':target[1],
    'retained_mean_return':float(d.loc[d.retained,'generated_return'].mean()) if d.retained.any() else None,
    'retained_mean_volatility':float(d.loc[d.retained,'generated_volatility'].mean()) if d.retained.any() else None})

for split in ['train','validation','test']:
 fig,axes=plt.subplots(3,3,figsize=(18.5,12.8),sharex='row',sharey='row')
 needed=800 if split=='train' else 200
 for row,(ev,name) in enumerate(zip(events,names)):
  baseline=data[(.1,ev,split)]
  tr,tv=baseline.target_return.iloc[0]*100,baseline.target_volatility.iloc[0]*100
  for col,lam in enumerate(sources):
   ax=axes[row,col];d=data[(lam,ev,split)];z=d[d.retained]
   for column in ['candidate_id','background_id','target_return','target_volatility']:
    assert np.array_equal(baseline[column].to_numpy(),d[column].to_numpy()),(ev,split,lam,column)
   ax.add_patch(Rectangle((tr-.2*abs(tr),tv*.8),.4*abs(tr),tv*.4,
    facecolor='#fff2ce',edgecolor='#c26d17',alpha=.50,lw=1.8,zorder=1,label='兩軸各 ±20% 容許範圍'))
   ax.scatter(d.generated_return*100,d.generated_volatility*100,s=8,color='#94a3b8',alpha=.25,zorder=2,rasterized=True,label=f'全部候選（{len(d):,}）')
   ax.scatter(z.generated_return*100,z.generated_volatility*100,s=9,color='#147d92',alpha=.48,zorder=3,rasterized=True,label='保留路徑')
   ax.scatter([tr],[tv],marker='*',s=200,color='#b91c1c',edgecolors='white',linewidths=.7,zorder=4,label='相同 E0 目標')
   ax.set_title(f'λ={lam:.1f}｜{name}\n篩選前命中 {d.condition_hit.mean():.2%}｜保留 {len(z):,}/{needed}',pad=9)
   ax.set_xlabel('21 日市場報酬（%）');ax.set_ylabel('年化波動率（%）')
   ax.grid(alpha=.7);ax.set_axisbelow(True);ax.tick_params(labelleft=True,labelbottom=True)
  x=np.concatenate([*[data[(lam,ev,split)].generated_return.to_numpy()*100 for lam in sources],np.array([tr-.2*abs(tr),tr+.2*abs(tr)])])
  y=np.concatenate([*[data[(lam,ev,split)].generated_volatility.to_numpy()*100 for lam in sources],np.array([tv*.8,tv*1.2])])
  dx=np.ptp(x)*.05;dy=np.ptp(y)*.06
  for ax in axes[row]:ax.set_xlim(x.min()-dx,x.max()+dx);ax.set_ylim(max(0,y.min()-dy),y.max()+dy)
 fig.suptitle('TimeDiff 生成散布圖：λ=0.1／0.5／1.0',fontsize=19,y=1.01)
 fig.text(.5,.975,f'三個 E0・{split}；每列共用座標、背景、目標與 ±20% 條件門檻',ha='center',fontsize=12)
 handles,labels=axes[0,0].get_legend_handles_labels();order=[1,2,0,3]
 fig.legend([handles[i] for i in order],[labels[i] for i in order],loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.012),fontsize=12)
 fig.tight_layout(rect=[0,.025,1,.965],h_pad=2,w_pad=2)
 fig.savefig(P/f'lambda_0p1_0p5_1p0_E0_{split}.png',dpi=180,bbox_inches='tight')
 # Training comparison is also available by scenario at a larger readable size.
 if split=='train':
  for row,ev in enumerate(events):
   renderer=fig.canvas.get_renderer()
   bounds=[ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()) for ax in axes[row]]
   from matplotlib.transforms import Bbox
   fig.savefig(P/f'{ev}_lambda_comparison.png',dpi=180,bbox_inches=Bbox.union(bounds).expanded(1.025,1.08))
 plt.close(fig)

table=pd.DataFrame(rows);table.to_csv(P/'comparison.csv',index=False)
(P/'sources.sha256.json').write_text(json.dumps(inputs,indent=2)+'\n')
print(table[table.split.eq('train')].to_string(index=False))
(P/'comparison_audit.json').write_text(json.dumps({'status':'passed','versions':[.1,.5,1.0],
 'scenarios':events,'splits':['train','validation','test'],'matched_candidates_backgrounds_targets':True,
 'candidate_rows_checked':int(table.candidates.sum()),'all_retained_pass_joint_gate':True,
 'axis_limits':'each scenario row uses all candidate values from all three models; no cropped outliers',
 'report_edited':False},indent=2)+'\n')
