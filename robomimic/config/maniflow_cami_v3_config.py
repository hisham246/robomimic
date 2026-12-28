"""
Config for ManiFlow + CaMI v3 (robomimic/algo/maniflow_cami_v3.py).
Inherits everything from the v2 config; every v3 option defaults to OFF (= v2 behaviour).
"""

from robomimic.config.maniflow_cami_v2_config import ManiFlowCaMIV2Config


class ManiFlowCaMIV3Config(ManiFlowCaMIV2Config):
        ALGO_NAME = "maniflow_cami_v3"

        def algo_config(self):
                super(ManiFlowCaMIV3Config, self).algo_config()
                v = self.algo.cami.v3

                # ---- copycat controls (run on the baseline arm too: cami.enabled = False)
                v.proprio_history = "full"            # "full" (v2) | "current": past frames get the current proprio
                v.proprio_dropout = 0.0               # per-sample prob. of zeroing proprio in all frames (train only)
                v.proprio_keys = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")

                # ---- action branch
                v.key_drop_actions = False            # True: key sees only [|f|, contact] (needs key_inputs="actions_force")
                v.cond_query = False                  # conditional force objective: query = [obs, emb(action chunk)], key = force
                v.neg_action_kernel = 0.0             # >0: action-matched negatives, tau_a = value * median action distance
                v.force_reg_weight = 0.0              # >0: regression baseline, predict future force/contact from (obs, actions)
                v.hard_k = 10                         # diagnostics: retrieval among the k most action-similar negatives
                v.key_drop_mode = "remove"            # "remove": 2-input key encoder | "zero": 9-input, actions zeroed (first V3 runs)

                # ---- physics branch
                v.wrench_mode = "norm"                # "norm" (v2) | "rectified_force": 6-ch [relu(f), relu(-f)] |
                                                # "rectified": 12-ch with torque;
                                                # pair with lcp.num_contacts = 6 or 12. Leave lcp.force_dim = 1
                                                # (v2 checks it; v3 rebuilds the impulse head itself)
                v.torque_scale = 1.0                  # torque / torque_scale (force uses lcp.force_scale); "rectified" only
                v.energy_reduce = "mean"              # "mean": E = mean_i lam_i phi_i (same as v2 when p = 1) | "sum"
                v.cweight_source = "force"            # contact-weight activity from |f| / force_scale | "wrench" (Neil's)

                # ---- direct path to the policy
                v.phi_tokens = False                  # extra DiT-X conditioning token from stop-grad phi_hat

                # ---- conditioning layout + diagnostics
                v.cond_split = "none"                 # "none": one token (port default) | "modality": one token per
                                                # group (rgb / proprio / other low-dim, e.g. object), cond_len = #groups
                v.cond_diag_every = 0                 # every N train steps (and every validation batch) log, per token:
                                                # v3_attn_* (attention mass), v3_share_* (attention x value norm),
                                                # v3_swap_* (relative velocity change when the token is swapped
                                                # with another sample's). 0 = off. Works for cond_split="none" too
                                                # (swap test only, on the group slices of the single token).

                # ---- contact-weighted flow / consistency loss
                v.contact_weight = 0.0                # gamma; 0 = off
                v.normalize_weights = True            # keep the loss scale fixed under gradient clipping
