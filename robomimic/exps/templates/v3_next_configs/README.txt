V3 next experiments (no object pose, 2000 epochs, 50 rollouts every 50 epochs).
Arms: base = ManiFlow (v3 code, CaMI off); camiv2 = CaMI v2; camiF = CaMI v2 with force-only action key (key_drop_actions).
Exp 1 square25_noobj: 25% data (square_image_84_with_force_25_percent.hdf5), seeds 1-3.
Exp 2 square100_wrist_noobj: full data, wrist camera only (agentview_image removed), seeds 1-2.
Run order: run_seed1.sh first (6 runs), then decide; run_seed2.sh (6), run_seed3.sh (3, 25% only).
Paths are the AIST machine's; for the laptop: sed -i 's#/home/aist/hisham#/home/hisham246/uwaterloo#' seed*/*.json
