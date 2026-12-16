import wandb
import pandas as pd

api = wandb.Api()
project = "airlab_uw/cami_extension/"
out = "/home/hisham246/uwaterloo/cami/wandb_runs"

baseline_runs = ["boqkgix8", "92ddq2uq", "zx7tsrmg"]
cami_runs     = ["mjl8yd5v", "5q40a2j4", "kn1c8m8g"]
splits        = [100, 50, 25]

for split, b_id, c_id in zip(splits, baseline_runs, cami_runs):
    for name, run_id in (("maniflow_policy", b_id), ("maniflow_cami_v2", c_id)):
        run = api.run(project + run_id)
        df = pd.DataFrame(list(run.scan_history()))
        path = f"{out}/{name}_robomimic_square_{split}.csv"
        df.to_csv(path, index=False)
        # sanity check: which dataset the run actually trained on
        ds = [c for c in df.columns if c.startswith("Rollout/Success_Rate/")]
        print(path, run.name, ds[:1])