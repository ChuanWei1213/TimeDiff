"""Run the frozen ablation worker at lambda=1.0, then make a local comparison."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,os,subprocess,sys,traceback
from datetime import datetime,timezone

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[3]
sys.path.insert(0, str(ROOT))
from experiment_paths import EXPERIMENT_ROOT

HERE = EXPERIMENT_ROOT / 'lambda_extension_20261116'
BASE=ROOT/'outputs/dow10/conditional/scenario_pilot/run_20261114'
OUT=HERE/'lambda_1p0'
from scripts.run_condition_loss_ablation import worker

def save(value):
    tmp=HERE/'pipeline_status.tmp'
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(HERE/'pipeline_status.json')

if __name__=='__main__':
    if OUT.exists():
        raise FileExistsError(f'Existing run at {OUT}')
    HERE.mkdir(parents=True, exist_ok=True)
    start=datetime.now(timezone.utc).isoformat()
    state={'status':'training','started_utc':start,'weight':1.0,
           'baseline':str(BASE),'out':str(OUT),'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
           'comparison':'three E0 train conditions; lambda 0.1 / 0.5 / 1.0',
           'checkpoint_selection':'lowest 2018 condition MSE; 10000 updates; no event-based checkpoint selection',
           'generation':'unchanged worker regenerates the 21 original E0/E1/H split tasks; comparison uses three E0 only'}
    save(state)
    try:
        meta=json.loads((BASE/'generation/manifest.json').read_text())
        for name,digest in meta['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        worker(SimpleNamespace(out=OUT,baseline=BASE,weight=1.0))
        state.update(status='plotting',execution=json.loads((OUT/'execution.json').read_text()))
        save(state)
        # Retain the extra launcher alongside the worker's existing source snapshot.
        (OUT/'source_snapshot/run_lambda_1p0.py').write_bytes(Path(__file__).read_bytes())
        subprocess.run([os.environ.get('PLOT_PYTHON', '/opt/anaconda3/envs/finrl_exp/bin/python'),str(SCRIPT_DIR/'plot_three_lambdas.py')],check=True,cwd=ROOT)
        state.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat())
        save(state)
        print(json.dumps(state,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        save(state)
        raise
