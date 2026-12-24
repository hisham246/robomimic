import os
import re
from collections import Counter

import wandb
import pandas as pd

api = wandb.Api()
project = "airlab_uw/cami_extension/"
out = "/home/aist/hisham/cami/wandb_logs/maniflow_cami_v3"
os.makedirs(out, exist_ok=True)

# baseline_runs = ["boqkgix8", "92ddq2uq", "zx7tsrmg"]
# cami_runs     = ["mjl8yd5v", "5q40a2j4", "kn1c8m8g"]
# splits        = [100, 50, 25]

# for split, b_id, c_id in zip(splits, baseline_runs, cami_runs):
#     for name, run_id in (("maniflow_policy", b_id), ("maniflow_cami_v2", c_id)):
#         run = api.run(project + run_id)
#         df = pd.DataFrame(list(run.scan_history()))
#         path = f"{out}/{name}_robomimic_square_{split}.csv"
#         df.to_csv(path, index=False)
#         # sanity check: which dataset the run actually trained on
#         ds = [c for c in df.columns if c.startswith("Rollout/Success_Rate/")]
#         print(path, run.name, ds[:1])


# cami_v3_runs = ["7bynawz8", "m8rikogo", "w0cjd7gu", "luf4lrml",
#                 "u239de02", "bttpblv3", "deujybcx", "63a04pd0",
#                 "k0rjf8a1", "cem06gt0", "3rf7zelv", "ek1ru7ar",
#                 "zthraq8r", "7hq5cy7i"]

cami_v3_runs = ["hlua9z6q"]
def get_config_name(run):
    """Return the config file name (without .json) from the launch command, or None."""
    args = (run.metadata or {}).get("args", [])
    for i, arg in enumerate(args):
        if arg.startswith("--config="):
            value = arg.split("=", 1)[1]
        elif arg == "--config" and i + 1 < len(args):
            value = args[i + 1]
        else:
            continue
        return os.path.splitext(os.path.basename(value))[0]
    return None


runs = [api.run(project + run_id) for run_id in cami_v3_runs]
names = [get_config_name(run) for run in runs]
counts = Counter(names)

for run, name in zip(runs, names):
    if name is None:
        print(f"WARNING: no --config-name found for {run.id} ({run.name})")
        name = run.id
    elif counts[name] > 1:
        name = f"{name}_{run.id}"  # avoid overwriting runs that share a config

    df = pd.DataFrame(list(run.scan_history()))
    path = f"{out}/{name}.csv"
    df.to_csv(path, index=False)
    print(run.id, "->", path)