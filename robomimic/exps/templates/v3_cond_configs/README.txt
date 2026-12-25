Conditional force objective, Square 25% data, no object pose, 2000 epochs, seeds 1-3.
All arms = CaMI-F (force-only key, 2-input encoder) plus:
  camiC   cond_query (query = obs + action chunk) + action-matched negatives (neg_action_kernel 1.0)  <- main proposal
  camiR   regression baseline: predict future force/contact from (obs, actions), weight 0.01; contrastive weight 0
  camiCu  cond_query with uniform negatives (neg_action_kernel 0): ablation of the action-matched weighting
Compare with base / camiF / camiv2 from v3_next_configs (same split, seeds, epochs).
Order: run_smoke.sh, then run_seed1.sh (camiC, camiR, camiCu), seed2, seed3.
Paths are AIST's; laptop: sed -i 's#/home/aist/hisham#/home/hisham246/uwaterloo#' seed*/*.json *.json
