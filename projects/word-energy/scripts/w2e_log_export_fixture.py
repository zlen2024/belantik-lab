"""Log the exported small known-answer fixture to the local experiment ledger."""
import json
from pathlib import Path
import sys
import mlflow
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
package=ROOT/"models/word2energy-v1"
fixture=package/"fixture_14spin.json"
stats_path=package/"fixture_thrml_result.json"
stats=json.loads(stats_path.read_text())
mlflow.set_tracking_uri(tracking_uri())
mlflow.set_experiment("word-energy-w2e")
with mlflow.start_run(run_name="w2e_v1_z1_export_fixture") as run:
    log_contract(mlflow,RunContract(execution_tier="thrml_simulator",device_class="cpu_gpu_simulator",
        model_family="word2energy_selector_128",energy_convention="E=-sum(b*s)-sum(J*s*s)",
        variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
        sampler_schedule="two-colour block Gibbs, random initial states",seed=1804,
        data_hash=sha256_file(fixture),data_split="fixed exported bank/money first-block fixture",
        graph_summary="14 spins, 18 edges, max degree 6",limitations="local simulated fixture only",
        chain_count=32,burn_in=128,sample_count=2048),
        {"fixture_sha256":sha256_file(fixture),"checkpoint_sha256":json.loads((package/"config.json").read_text())["checkpoint_sha256"]})
    mlflow.log_metrics({"spin_rmse":stats["spin_rmse"],"edge_rmse":stats["edge_rmse"]})
    for p in (fixture,stats_path,package/"run_fixture_thrml.py"):
        mlflow.log_artifact(str(p))
    print(run.info.run_id)
