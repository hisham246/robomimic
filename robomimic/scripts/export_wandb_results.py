import wandb
import pandas as pd

# Initialize the W&B API
api = wandb.Api()

# Retrieve the specific run (/<project>/<run_id>)
run = api.run("airlab_uw/force2act-cami/yylyblbm")

# Scan the run history
history_list = [row for row in run.scan_history()]

# Convert to a Pandas DataFrame
history_df = pd.DataFrame(history_list)

# Save to a CSV file
history_df.to_csv("/home/hisham246/uwaterloo/cami/wandb_runs/maniflow_cami_v2_force2act_push_box.csv", index=False)
