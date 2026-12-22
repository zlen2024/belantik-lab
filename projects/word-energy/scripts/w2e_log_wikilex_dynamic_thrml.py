import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mlflow
from word_energy.tracking import RunContract,log_contract,tracking_uri
DIR=ROOT/'experiments/w2e/wikilex_dynamic_v1'
r=json.loads((DIR/'standalone.json').read_text());m=json.loads((ROOT/'experiments/w2e/wikilex_v1/manifest.json').read_text())
mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
with mlflow.start_run(run_name='w2e_wikilex_dynamic_negative_thrml_fixture') as run:
    log_contract(mlflow,RunContract(execution_tier='thrml_simulator',device_class='cpu_gpu_simulator',model_family='word2energy_independent_900_dynamic_negative',energy_convention='E=-h*s, thermodynamic integration of unary log Z',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1; eight Gauss-Legendre nodes over t in [0,1]',sampler_schedule='one independent block, 32 warm-up, 1024 samples per node and 8 chains',seed=29043,data_hash=m['stage_sha256'],data_split='fixed bank-money diagnostic post hoc',graph_summary='900 unary fields, degree0, ideal Z1 stride-five lattice',limitations='one-pair CPU simulator, quadrature error excluded, hardware unverified',chain_count=8,burn_in=32,sample_count=1024),{'checkpoint_sha256':r['sha256'],'source_training_run':(DIR/'mlflow_run.txt').read_text()})
    mlflow.log_metrics({k:r['thrml'][k] for k in ('exact_score','sampled_score','chain_se')})
    mlflow.log_artifact(str(DIR/'standalone.json'));mlflow.log_artifact(str(DIR/'graph.json'))
    (DIR/'thrml_mlflow_run.txt').write_text(run.info.run_id);print(run.info.run_id)

