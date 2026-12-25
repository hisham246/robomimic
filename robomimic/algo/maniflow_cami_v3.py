"""
ManiFlow + CaMI v3: v2 plus the regularisation / conditioning options from Neil's notes.

Subclasses ManiFlowCaMIV2 (robomimic/algo/maniflow_cami_v2.py) WITHOUT modifying it and registers
"maniflow_cami_v3". Every new option defaults to OFF, so a v3 run with the defaults is a v2 run.
With algo.cami.enabled = False the same code path gives a regularised plain-ManiFlow control:
run every option on BOTH arms, otherwise a gain cannot be attributed to CaMI.

--------------------------------------------------------------------------
Options (algo.cami.v3.*)
--------------------------------------------------------------------------
proprio_history   "full"     both obs frames carry their own proprioception                 (v2)
                  "current"  frames before the current one get a copy of the CURRENT frame's
                             proprioception, so q_t - q_{t-1} is always 0 and the copycat shortcut
                             (Wen et al. 2020) is removed. Applied in training AND at inference.
proprio_dropout   p          per sample, replace proprioception in all frames with zeros with
                             probability p (training only). 0 = off.
proprio_keys      low-dim obs keys treated as proprioception by the two options above.

key_drop_actions  bool       action-branch key sees [|f|, contact] only, so L_act cannot be solved by
                             matching the actions the flow loss already predicts. Needs
                             action.key_inputs = "actions_force".
key_drop_mode     "remove"   the key encoder is built with 2 inputs (force, contact) and never sees the
                             action channels                                                   (default)
                  "zero"     the 9-input v2 encoder with its 7 action channels set to 0 (as in the first
                             V3 runs). Same function; kept only to reproduce those runs.

wrench_mode       "norm"     impulse head sees the scaled, clipped |f_xyz| (1 channel)          (v2)
                  "rectified_force" impulse head sees [relu(f), relu(-f)] of the scaled force
                             (6 channels). Pair with lcp.num_contacts = 6: E is no longer rank 1.
                             Recommended: in the Square data torque is large in free space (held-nut
                             load), so it separates contact poorly; force alone separates it well.
                  "rectified" the same with torque added (12 channels, num_contacts = 12). Ablation.
                             L_mag targets the L1 norm of the channels in both rectified modes.
torque_scale      torque / torque_scale (force uses lcp.force_scale). Only for "rectified".
energy_reduce     "mean"     E = mean_i lam_i phi_i, so logits keep the p = 1 scale for any p   (default)
                  "sum"      E = sum_i lam_i phi_i (the formulation's Eq. 5). Identical when p = 1.
cweight_source    "force"    contact-weight activity from |f| / force_scale only                (default)
                  "wrench"   from ||[f / force_scale, tau / torque_scale]||_1 (Neil's formula). With
                             the Square data this saturates on most free-space steps.

cond_split        "none"     one conditioning token, as in the port                             (v2)
                  "modality" one token per group: rgb / proprio (proprio_keys) / other low-dim (e.g.
                             object). Each token is the full [To * D] vector with every other group's
                             coordinates zeroed, so DiT-X's condition embedding sees the usual layout and
                             the learned position embedding tells the tokens apart. cond_len = #tokens.
cond_diag_every   N          every N train steps and on every validation batch, log per token
                             v3_attn_*  cross-attention mass (layers, heads, action tokens, batch avg)
                             v3_share_* attention x value-norm share (what the token contributes)
                             v3_swap_*  ||v(c) - v(c with that token from another sample)|| / ||v(c)||
                             With one token only v3_swap_* exists, on the rgb / proprio / other slices,
                             so the current single-token runs can be probed without retraining.
phi_tokens        bool       phi_hat on the To policy frames -> stop-gradient -> linear -> one extra
                             conditioning token for DiT-X (cond_len += 1). The projection lives in
                             nets["policy"] (policy optimizer, policy EMA); gap_encoder is added to the
                             EMA so inference uses averaged weights throughout. Force-free at test.
                             Needs lcp.enabled = True.

cond_query        bool       conditional force objective: the action-branch QUERY becomes
                             proj([obs token, emb(executed action chunk)]); the key stays force-only. With
                             actions on the query side the score can only explain the force profile
                             beyond what the motion predicts, i.e. it targets I(z; F | a).
                             Needs key_drop_actions = True, key_drop_mode = "remove", action.loss = "symmetric".
neg_action_kernel f          action-matched negatives (CCL-K style): negative l of anchor k is weighted by
                             W_kl = k(a_k, a_l) / mean_l k(a_k, a_l), k = exp(-D_kl / tau_a), D = mean squared
                             distance between executed action chunks, tau_a = f * median(D). Negatives with
                             similar motion count more. 0 = off (uniform). Multiplies Neil's force-profile
                             weights when action.neg_weighting = "force_profile" (those remove false negatives).
force_reg_weight  w          regression baseline: an MLP on [obs token, emb(action chunk)] predicts the future
                             force-magnitude profile (MSE) and contact flags (BCE); loss added with weight w.
                             For the pure regression arm set action.loss_weight_sym = 0. 0 = off.
hard_k            k          diagnostics: retrieval among the k most action-similar negatives only.
Logged with these options: act_retr_shuffle (retrieval with the observation part of the query taken
from another sample: high means actions alone solve the task, a shortcut), act_retr_hard,
act_kw_hard (mean action weight on the k hardest negatives), act_force_reg_loss.

contact_weight    gamma      w_i = 1 + gamma * max_{t in T_i} min(||w_bar_t||_1, 1) over the executed
                             chunk T_i, applied per sample to L_FM and L_CT. 0 = off.
normalize_weights bool       divide w by its batch mean so the loss scale (and gradient clipping)
                             is unchanged and only the allocation across samples moves.
"""

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.training_utils import EMAModel

import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.models.maniflow_policy_nets as MFNets
from robomimic.algo import register_algo_factory_func, PolicyAlgo
import robomimic.algo.maniflow_cami_v2 as _v2

# the class is ManiFlowCaMIV2 or ManiFlowCaMIv2 depending on the copy of v2 you have
_V2 = getattr(_v2, "ManiFlowCaMIV2", None) or getattr(_v2, "ManiFlowCaMIv2")


class ForceOnlyKeyEncoder(nn.Module):
    """
    Key encoder for the force-only action key: an ActionSnippetEncoder with 2 inputs per step
    ([|f| scaled, contact]). v2 builds the key input as [a, |f|, contact], so this module keeps only the
    last 2 channels before the LSTM; the action channels never enter the network.
    """

    def __init__(self, hidden_dim, num_layers, proj_hidden_dims, out_dim):
        super(ForceOnlyKeyEncoder, self).__init__()
        self.enc = _v2.ActionSnippetEncoder(action_dim=2, hidden_dim=hidden_dim, num_layers=num_layers,
                                            proj_hidden_dims=proj_hidden_dims, out_dim=out_dim)

    def forward(self, key_in):
        return self.enc(key_in[..., -2:])


<<<<<<< Updated upstream
=======
class ActionCondQuery(nn.Module):
    """
    Query for the conditional force objective: [obs token, emb(action chunk)] -> contrastive_dim, plus an
    optional regression head predicting the chunk's force-magnitude and contact profiles. Replaces v2's
    state_proj, so it is trained by the state_proj optimizer.
    """

    def __init__(self, obs_in, act_in, act_emb_dim, hidden_dims, out_dim, H, use_actions, with_reg):
        super(ActionCondQuery, self).__init__()
        self.use_actions = use_actions
        self.H = H
        self.act_emb = _v2.build_mlp(act_in, [128], act_emb_dim)
        self.proj = _v2.build_mlp(obs_in + (act_emb_dim if use_actions else 0), list(hidden_dims), out_dim)
        self.reg = _v2.build_mlp(obs_in + act_emb_dim, [256], 2 * H) if with_reg else None

    def forward(self, obs_flat, act_flat):
        if self.use_actions:
            return self.proj(torch.cat([obs_flat, self.act_emb(act_flat)], dim=-1))
        return self.proj(obs_flat)

    def regress(self, obs_flat, act_flat):
        out = self.reg(torch.cat([obs_flat, self.act_emb(act_flat)], dim=-1))
        return out.view(out.shape[0], self.H, 2)


>>>>>>> Stashed changes
@register_algo_factory_func("maniflow_cami_v3")
def algo_config_to_class(algo_config):
    if algo_config.transformer.enabled:
        return ManiFlowCaMIV3, {}
    raise RuntimeError("maniflow_cami_v3 requires algo.transformer.enabled = True")


class ManiFlowCaMIV3(_V2):

    # ------------------------------------------------------------------ networks
    def _create_networks(self):
        super(ManiFlowCaMIV3, self)._create_networks()
        v3 = self.algo_config.cami.v3
        lcp = self.algo_config.cami.lcp
        To = self.algo_config.horizon.observation_horizon

        if v3.proprio_history not in ("full", "current"):
            raise ValueError("algo.cami.v3.proprio_history must be 'full' or 'current'")
        if v3.wrench_mode not in ("norm", "rectified", "rectified_force"):
            raise ValueError("algo.cami.v3.wrench_mode must be 'norm', 'rectified' or 'rectified_force'")
        if v3.energy_reduce not in ("mean", "sum"):
            raise ValueError("algo.cami.v3.energy_reduce must be 'mean' or 'sum'")
        if v3.cweight_source not in ("force", "wrench"):
            raise ValueError("algo.cami.v3.cweight_source must be 'force' or 'wrench'")
        self._prop_keys = [k for k in v3.proprio_keys if k in self.obs_shapes]
        self._phi_tok = bool(v3.phi_tokens)
        if self._phi_tok and not self._phys_on:
            raise ValueError("algo.cami.v3.phi_tokens needs the physics branch (cami.enabled and lcp.enabled)")
        if bool(v3.key_drop_actions) and not self._key_force:
            raise ValueError("algo.cami.v3.key_drop_actions needs action.key_inputs = 'actions_force'")
        if v3.key_drop_mode not in ("remove", "zero"):
            raise ValueError("algo.cami.v3.key_drop_mode must be 'remove' or 'zero'")
        self._key_remove = bool(v3.key_drop_actions) and v3.key_drop_mode == "remove"
        if self._key_remove:
            # rebuild the key encoder (and its EMA target) with 2 inputs: force and contact only
            act = self.algo_config.cami.action
            enc = ForceOnlyKeyEncoder(hidden_dim=int(act.snippet_hidden_dim), num_layers=int(act.snippet_num_layers),
                                      proj_hidden_dims=list(act.key_proj_hidden_dims),
                                      out_dim=int(act.contrastive_dim)).float().to(self.device)
            self.nets["action_encoder"] = enc
            tgt = copy.deepcopy(enc)
            for prm in tgt.parameters():
                prm.requires_grad_(False)
            self.nets["action_encoder_target"] = tgt
            print("[ManiFlowCaMI v3] force-only key: encoder rebuilt with 2 inputs (force, contact)")
<<<<<<< Updated upstream
=======
        self._cond_on = self._act_on and (bool(v3.cond_query) or float(v3.force_reg_weight) > 0)
        if self._cond_on:
            if not self._act_sym:
                raise ValueError("cond_query / force_reg_weight need algo.cami.action.loss = 'symmetric'")
            if bool(v3.cond_query) and not self._key_remove:
                raise ValueError("cond_query needs key_drop_actions = True and key_drop_mode = 'remove'")
            act = self.algo_config.cami.action
            To = self.algo_config.horizon.observation_horizon
            obs_dim = self.nets["policy"]["obs_encoder"].output_shape()[0]
            self.nets["state_proj"] = ActionCondQuery(
                obs_in=obs_dim * To, act_in=self._H * self.ac_dim, act_emb_dim=64,
                hidden_dims=list(act.state_proj_hidden_dims), out_dim=int(act.contrastive_dim), H=self._H,
                use_actions=bool(v3.cond_query), with_reg=float(v3.force_reg_weight) > 0).float().to(self.device)
            print("[ManiFlowCaMI v3] conditional query: actions in query = {}, action-kernel negatives = {}, "
                  "force regression weight = {}".format(bool(v3.cond_query), float(v3.neg_action_kernel),
                                                        float(v3.force_reg_weight)))
>>>>>>> Stashed changes
        self._rect = v3.wrench_mode in ("rectified", "rectified_force")
        self._rect_ch = 12 if v3.wrench_mode == "rectified" else 6

        p = int(lcp.num_contacts)
        if self._rect:
            # v2 builds a 1-input impulse head; rebuild it for the 6 or 12 rectified channels
            self.nets["impulse_encoder"] = _v2.build_mlp(self._rect_ch, list(lcp.impulse_hidden_dims),
                                                         p).float().to(self.device)

        obs_dim = self.nets["policy"]["obs_encoder"].output_shape()[0]
        cond_dim = obs_dim * To

        # ---- split conditioning: one token per observation group (rgb / proprio / other low-dim)
        if v3.cond_split not in ("none", "modality"):
            raise ValueError("algo.cami.v3.cond_split must be 'none' or 'modality'")
        self._tok_names, self._tok_masks = ["obs"], None
        if v3.cond_split == "modality":
            spans = self._feature_spans()                                   # key -> (start, end) in e_t
            groups = OrderedDict([("rgb", []), ("proprio", []), ("lowdim_other", [])])
            for k, shp in self.obs_shapes.items():
                if len(shp) == 3:
                    groups["rgb"].append(k)
                elif k in self._prop_keys:
                    groups["proprio"].append(k)
                else:
                    groups["lowdim_other"].append(k)
            masks, names = [], []
            for g, keys in groups.items():
                if not keys:
                    continue
                m = torch.zeros(obs_dim)
                for k in keys:
                    s, e = spans[k]
                    m[s:e] = 1.0
                masks.append(m.repeat(To))                                   # same slots in every frame
                names.append(g)
            self._tok_names = names
            # a token keeps its group's coordinates of the full [To * D] vector and zeros elsewhere,
            # so vis_cond_obs_emb sees the same layout as the single-token model
            self._tok_masks = torch.stack(masks).to(self.device)              # [G, To * D] (derived, not saved)
            print("[ManiFlowCaMI v3] cond tokens:", {n: [k for k in groups[n]] for n in names})
        if self._phi_tok:
            self._tok_names = self._tok_names + ["phi"]
        n_tok = len(self._tok_names)

        if n_tok > 1:
            tcfg = self.algo_config.transformer
            # same DiT-X, cond_len = number of conditioning tokens (each gets its own position embedding)
            self.nets["policy"]["noise_pred_net"] = MFNets.ManiFlowTransformer(
                input_dim=self.ac_dim, output_dim=self.ac_dim,
                horizon=self.algo_config.horizon.prediction_horizon,
                cond_dim=cond_dim, cond_len=n_tok,
                timestep_embed_dim=tcfg.timestep_embed_dim, target_t_embed_dim=tcfg.timestep_embed_dim,
                n_layer=tcfg.n_layer, n_head=tcfg.n_head, n_emb=tcfg.n_emb,
            ).float().to(self.device)
        if self._phi_tok:
            # projected to cond_dim so the token goes through DiT-X's own condition embedding
            self.nets["policy"]["phi_proj"] = nn.Linear(To * p, cond_dim).float().to(self.device)

        # attention probes on the cross-attention layers (filled only on diagnostic steps)
        self._diag_every = int(v3.cond_diag_every)
        self._diag_step = 0
        self._attn_probe = None
        self._probe_handles = []

        # rebuild the EMA (v2 built it over the old modules); include gap_encoder when it is used at test
        src = {"policy": self.nets["policy"]}
        if self._phi_tok:
            src["gap_encoder"] = self.nets["gap_encoder"]
        self._ema_src = nn.ModuleDict(src)
        self.ema = None
        if self.algo_config.ema.enabled:
            self.ema = EMAModel(model=self._ema_src, power=self.algo_config.ema.power)

    # ------------------------------------------------------------------ inputs
    def _shape_proprio(self, obs, train):
        """Copycat controls on the low-dim proprioception. Returns a new dict; never edits the batch."""
        v3 = self.algo_config.cami.v3
        To = self.algo_config.horizon.observation_horizon
        if not self._prop_keys or (v3.proprio_history == "full" and (not train or v3.proprio_dropout <= 0)):
            return obs
        obs = dict(obs)
        B = next(iter(obs.values())).shape[0]
        drop = None
        if train and v3.proprio_dropout > 0:
            drop = torch.rand(B, device=self.device) < float(v3.proprio_dropout)
        for k in self._prop_keys:
            v = obs[k].clone()
            if v3.proprio_history == "current" and v.shape[1] >= To and To > 1:
                v[:, :To - 1] = v[:, To - 1:To]
            if drop is not None:
                v[drop] = 0.0
            obs[k] = v
        return obs

    def _wrench_scaled(self, force):
        """[B, T, 6] -> [B, T, 6] force / force_scale, torque / torque_scale."""
        lcp, v3 = self.algo_config.cami.lcp, self.algo_config.cami.v3
        f = force.float()
        f_s = f[..., :3] / lcp.force_scale
        t_s = f[..., 3:6] / v3.torque_scale if f.shape[-1] >= 6 else f[..., 3:3]
        return torch.cat([f_s, t_s], dim=-1)

    def _phys_force_input(self, force):
        """Impulse-head input: v2 scaled |f| [.., 1], rectified force [.., 6] or wrench [.., 12], clipped."""
        if not self._rect:
            return self._impulse_input(force)
        w = self._wrench_scaled(force)
        if self._rect_ch == 6:
            w = w[..., :3]
        elif w.shape[-1] != 6:
            raise ValueError("wrench_mode='rectified' needs a 6-D force key, got {}".format(w.shape[-1]))
        lcp = self.algo_config.cami.lcp
        return torch.cat([F.relu(w), F.relu(-w)], dim=-1).clamp(max=lcp.force_clip)

    def _sample_weights(self, batch):
        """w_i = 1 + gamma * max_{t in executed chunk} min(||w_bar_t||_1, 1)."""
        v3 = self.algo_config.cami.v3
        if v3.contact_weight <= 0:
            return None
        if batch["force"] is None:
            raise KeyError("contact_weight needs 'force' in train.dataset_keys")
        To = self.algo_config.horizon.observation_horizon
        Ta = self.algo_config.horizon.action_horizon
        win = batch["force"][:, To - 1:To - 1 + Ta]
        if v3.cweight_source == "force":
            lcp = self.algo_config.cami.lcp
            a_t = win.float()[..., :3].norm(dim=-1) / lcp.force_scale                  # |f| / s_f
        else:
            a_t = self._wrench_scaled(win).abs().sum(-1)                              # Neil's ||w_bar||_1
        act = a_t.clamp(max=1.0).max(dim=1).values                                    # [B]
        wts = 1.0 + float(v3.contact_weight) * act
        if v3.normalize_weights:
            wts = wts / wts.mean()
        return wts.detach()

    # ------------------------------------------------------------------ conditioning
    def _feature_spans(self):
        """Where each obs key sits in the encoder output e_t (mirrors ObservationEncoder.output_shape)."""
        enc = self.nets["policy"]["obs_encoder"].nets["obs"]
        spans, start = OrderedDict(), 0
        for k in enc.obs_shapes:                       # forward() concatenates in this order
            shp = list(enc.obs_shapes[k])
            rnd = enc.obs_randomizers[k] if hasattr(enc, "obs_randomizers") else None
            # robomimic >= 0.4 keeps a ModuleList of randomizers per key (entries may be None)
            rnds = [r for r in (rnd if isinstance(rnd, (nn.ModuleList, list, tuple)) else [rnd]) if r is not None]
            for r in rnds:
                shp = r.output_shape_in(shp)
            if enc.obs_nets[k] is not None:
                shp = enc.obs_nets[k].output_shape(shp)
            for r in reversed(rnds):
                shp = r.output_shape_out(shp)
            n = int(torch.tensor(shp).prod().item())
            spans[k] = (start, start + n)
            start += n
        total = self.nets["policy"]["obs_encoder"].output_shape()[0]
        if start != total:
            raise RuntimeError("feature spans sum to {} but the encoder outputs {}".format(start, total))
        return spans

    def _build_cond(self, feats_To, nets, detach_phi=True):
        """
        feats_To [B, To, D] -> (global_cond [B, n_tok, To * D], full token [B, 1, To * D]).
        The full token is what v2's action branch (state_proj) expects, whatever the split.
        """
        full = feats_To.flatten(start_dim=1).unsqueeze(1)
        toks = [full] if self._tok_masks is None else [full * self._tok_masks.unsqueeze(0)]   # [B, G, To*D]
        if self._phi_tok:
            raw = TensorUtils.time_distributed(feats_To, nets["gap_encoder"])          # [B, To, p]
            phi = self._phi_max * torch.sigmoid(raw) if self._phi_max > 0 else raw
            if detach_phi:
                phi = phi.detach()        # L_FM / L_CT must not reshape the physics head
            toks.append(nets["policy"]["phi_proj"](phi.flatten(start_dim=1)).unsqueeze(1))
        return torch.cat(toks, dim=1), full

    # ------------------------------------------------------------------ conditioning diagnostics
    def _attach_probes(self):
        """Forward hooks on every cross-attention: record per-token attention mass and value norm."""
        if self._probe_handles:
            return
        self._attn_probe = []

        def hook(mod, inputs, output):
            if self._attn_probe is None:
                return
            x, c = inputs
            with torch.no_grad():
                B, N, C = x.shape
                L = c.shape[1]
                q = mod.q(x).reshape(B, N, mod.num_heads, mod.head_dim).permute(0, 2, 1, 3)
                kv = mod.kv(c).reshape(B, L, 2, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
                k, v = kv.unbind(0)
                q, k = mod.q_norm(q), mod.k_norm(k)
                a = torch.softmax(q @ k.transpose(-1, -2) / mod.head_dim ** 0.5, dim=-1)   # [B, H, N, L]
                vn = v.norm(dim=-1)                                                         # [B, H, L]
                mass = a.mean(dim=(0, 1, 2))                                                # [L]
                contrib = (a * vn.unsqueeze(2)).mean(dim=(0, 1, 2))
                self._attn_probe.append((mass, contrib / contrib.sum().clamp_min(1e-12)))

        for blk in self.nets["policy"]["noise_pred_net"].blocks:
            self._probe_handles.append(blk.cross_attn.register_forward_hook(hook))

    @torch.no_grad()
    def _cond_diagnostics(self, actions, cond):
        """
        On one noisy flow sample:
          attention mass per token (averaged over layers, heads, action tokens, batch),
          attention x value-norm share per token (what each token actually contributes),
          swap sensitivity: ||v(cond) - v(cond with token g taken from another sample)|| / ||v(cond)||.
        Swapping (a batch permutation) keeps the token in-distribution, unlike zeroing it.
        A single-token model gets only the swap test, applied to the rgb / proprio / other slices.
        """
        net = self.nets["policy"]["noise_pred_net"]
        B = actions.shape[0]
        x1 = actions
        x0 = torch.randn_like(x1)
        t = self._sample_t(B, self.algo_config.maniflow.sample_t_mode_flow)
        xt = (1 - t) * x0 + t * x1
        # dt = 0, as in the flow loss
        tt = torch.zeros(B, device=self.device)
        if self.algo_config.maniflow.target_t_mode != "relative":
            tt = t.view(-1).clone()
        out = OrderedDict()

        self._attach_probes()
        self._attn_probe = []
        v_ref = net(xt, t.view(-1), tt, global_cond=cond)
        probes, self._attn_probe = self._attn_probe, None
        ref_norm = v_ref.flatten(1).norm(dim=1).clamp_min(1e-8)
        perm = torch.randperm(B, device=self.device)

        if cond.shape[1] > 1:
            mass = torch.stack([m for m, _ in probes]).mean(0)
            share = torch.stack([s for _, s in probes]).mean(0)
            for i, n in enumerate(self._tok_names):
                out["v3_attn_{}".format(n)] = mass[i]
                out["v3_share_{}".format(n)] = share[i]
            for i, n in enumerate(self._tok_names):
                c2 = cond.clone()
                c2[:, i] = cond[perm, i]
                d = (net(xt, t.view(-1), tt, global_cond=c2) - v_ref).flatten(1).norm(dim=1)
                out["v3_swap_{}".format(n)] = (d / ref_norm).mean()
        else:
            # one token: swap each group's slice of it instead
            spans = self._feature_spans()
            To = self.algo_config.horizon.observation_horizon
            D = cond.shape[-1] // To
            groups = OrderedDict([("rgb", []), ("proprio", []), ("lowdim_other", [])])
            for k, shp in self.obs_shapes.items():
                g = "rgb" if len(shp) == 3 else ("proprio" if k in self._prop_keys else "lowdim_other")
                groups[g].append(k)
            for g, keys in groups.items():
                if not keys:
                    continue
                src = cond.view(B, 1, To, D)
                c2 = src.clone()
                for k in keys:
                    s, e = spans[k]
                    c2[..., s:e] = src[perm][..., s:e]
                d = (net(xt, t.view(-1), tt, global_cond=c2.view(B, 1, -1)) - v_ref).flatten(1).norm(dim=1)
                out["v3_swap_{}".format(g)] = (d / ref_norm).mean()
        return out

    # ------------------------------------------------------------------ losses
    def _flow_and_consistency_losses(self, actions, obs_cond, weights=None):
        """Parent losses with optional per-sample weights (identical to v2 when weights is None)."""
        if weights is None:
            return super(ManiFlowCaMIV3, self)._flow_and_consistency_losses(actions, obs_cond)
        mf = self.algo_config.maniflow
        B = actions.shape[0]
        n_flow = int(B * mf.flow_batch_ratio)
        n_ct = B - n_flow
        net = self.nets["policy"]["noise_pred_net"]
        relative = (mf.target_t_mode == "relative")

        def wmse(pred, target, w):
            per = (pred - target).pow(2).flatten(start_dim=1).mean(dim=1)
            return (per * w).mean()

        x1 = actions[:n_flow]
        x0 = torch.randn_like(x1)
        t = self._sample_t(n_flow, mf.sample_t_mode_flow)
        xt = (1 - t) * x0 + t * x1
        dt = torch.zeros(n_flow, device=self.device)
        target_t = dt if relative else t.view(-1) + dt
        v_pred = net(xt, t.view(-1), target_t, global_cond=obs_cond[:n_flow])
        loss_flow = wmse(v_pred, x1 - x0, weights[:n_flow])

        loss_ct = torch.zeros((), device=self.device)
        if n_ct > 0:
            x1 = actions[n_flow:]
            x0 = torch.randn_like(x1)
            t = self._sample_t(n_ct, mf.sample_t_mode_consistency)
            dt = torch.rand(n_ct, device=self.device)
            t_next = torch.clamp(t + dt.view(-1, 1, 1), max=1.0)
            xt = (1 - t) * x0 + t * x1
            x_t_next = (1 - t_next) * x0 + t_next * x1
            target_t_next = dt if relative else t_next.view(-1) + dt
            ema_net = self.ema.averaged_model["policy"]["noise_pred_net"]
            with torch.no_grad():
                v_avg = ema_net(x_t_next, t_next.view(-1), target_t_next,
                                global_cond=obs_cond[n_flow:].detach())
            x1_hat = x_t_next + (1 - t_next) * v_avg
            v_target = (x1_hat - xt) / (1 - t)
            target_t = dt if relative else t_next.view(-1)
            v_pred = net(xt, t.view(-1), target_t, global_cond=obs_cond[n_flow:])
            loss_ct = wmse(v_pred, v_target, weights[n_flow:])
        return loss_flow, loss_ct

    def _physics_losses(self, feats, batch):
        """v2 physics branch; only the impulse-head input and the L_mag target change."""
        lcp = self.algo_config.cami.lcp
        K, off = self._K, self._frame_offset
        e = feats[:, off:off + K]
        B = e.shape[0]

        raw_phi = TensorUtils.time_distributed(e, self.nets["gap_encoder"])
        phi = self._phi_max * torch.sigmoid(raw_phi) if self._phi_max > 0 else raw_phi
        f_in = self._phys_force_input(batch["force"][:, :K])                        # [B, K, 1, 6 or 12]
        lam = F.softplus(TensorUtils.time_distributed(f_in, self.nets["impulse_encoder"]))

        p = phi.shape[-1]
        lam_a = lam[:, :-1].reshape(-1, p)
        phi_p = phi[:, 1:].reshape(-1, p)
        fmag_a = f_in[:, :-1].sum(-1).reshape(-1)        # |f| (norm) or ||rectified wrench||_1
        seq_id = torch.arange(B, device=e.device).unsqueeze(1).expand(B, K - 1).reshape(-1)
        cl = batch["contact_label"]
        cl_a = cl[:, :K][:, :-1].reshape(-1) if cl is not None else None
        contact_a = cl_a.bool() if cl is not None else None

        E = lam_a @ phi_p.T
        if self.algo_config.cami.v3.energy_reduce == "mean":
            E = E / p              # keeps logits at the p = 1 scale; identical to v2 when p = 1
        logits = -E / lcp.beta
        neg_mask = seq_id.unsqueeze(1) != seq_id.unsqueeze(0)
        if lcp.negative_mode == "regime":
            neg_mask = neg_mask & (cl_a.unsqueeze(1) != cl_a.unsqueeze(0))
        has_neg = neg_mask.any(dim=1)
        anchor = (has_neg & contact_a) if lcp.anchor_mode == "contact" else has_neg

        per_anchor = _v2._per_anchor_nce(logits, neg_mask)
        out = OrderedDict()
        out["nce_loss"] = _v2._masked_mean(per_anchor, anchor)
        out["pen_loss"] = torch.clamp(phi_p, max=0.0).pow(2).sum(-1).mean()
        out["mag_loss"] = F.mse_loss(lam_a.sum(-1), fmag_a)
        E_kk = E.diagonal()
        out["viol_loss"] = _v2._masked_mean(E_kk, contact_a) if lcp.anchor_mode == "contact" else E_kk.mean()

        with torch.no_grad():
            n_neg = neg_mask.sum(dim=1).float()
            zero = torch.zeros((), device=e.device)
            out["retrieval_acc"] = _v2._retrieval(logits, neg_mask, anchor)
            out["avg_valid_negatives"] = n_neg[anchor].mean() if bool(anchor.any()) else zero
            out["collapse_ceiling"] = torch.log1p(n_neg[anchor]).mean() if bool(anchor.any()) else zero
            out["valid_anchor_fraction"] = anchor.float().mean()
            out["pos_logit_mean"] = logits.diagonal()[anchor].mean() if bool(anchor.any()) else zero
            out["neg_logit_mean"] = logits[neg_mask].mean() if bool(neg_mask.any()) else zero
            if contact_a is not None:
                cm, fm = has_neg & contact_a, has_neg & ~contact_a
                out["contact_anchor_frac"] = _v2._masked_mean(contact_a.float(), has_neg)
                out["nce_loss_contact"] = _v2._masked_mean(per_anchor, cm)
                out["nce_loss_free"] = _v2._masked_mean(per_anchor, fm)
                out["retrieval_contact"] = _v2._retrieval(logits, neg_mask, cm)
                out["retrieval_free"] = _v2._retrieval(logits, neg_mask, fm)
                out["phi_contact"] = _v2._masked_mean(phi_p.mean(-1), cm)
                out["phi_free"] = _v2._masked_mean(phi_p.mean(-1), fm)
                out["lambda_contact"] = _v2._masked_mean(lam_a.sum(-1), cm)
                out["lambda_free"] = _v2._masked_mean(lam_a.sum(-1), fm)
            # effective rank of phi across anchors: ~1 means the gap is still one number
            if p > 1 and phi_p.shape[0] > 1:
                s = torch.linalg.svdvals(phi_p - phi_p.mean(0, keepdim=True))
                pr = s.pow(2) / s.pow(2).sum().clamp_min(1e-12)
                out["phi_eff_rank"] = torch.exp(-(pr * pr.clamp_min(1e-12).log()).sum())
        return out

    def _cond_action_losses(self, obs_cond, batch):
        """Conditional force objective (and/or the regression baseline); see cond_query in the module doc."""
        a, v3 = self.algo_config.cami.action, self.algo_config.cami.v3
        s0, s1 = self._snip
        actions = batch["actions"]
        B = actions.shape[0]
        tau = actions[:, s0:s1]                                                    # [B, H, da] executed chunk
        f_prof = self._impulse_input(batch["force"][:, s0:s1])                     # [B, H, 1]
        c_prof = (batch["contact_label"][:, s0:s1] > 0.5).float().unsqueeze(-1)    # [B, H, 1]
        obs_flat = obs_cond.flatten(start_dim=1)
        a_flat = tau.flatten(start_dim=1)
        qnet = self.nets["state_proj"]

        z = F.normalize(qnet(obs_flat, a_flat), dim=-1)
        q = F.normalize(self.nets["action_encoder"](torch.cat([tau, f_prof, c_prof], dim=-1)), dim=-1)
        neg_mask = ~torch.eye(B, dtype=torch.bool, device=actions.device)
        valid = neg_mask.any(dim=1)

        # negative weights: Neil's force-profile weights (false negatives) x action kernel (hard negatives)
        log_w = None
        w_mean = None
        if self._neg_w:
            log_w, w_mean = _v2._profile_weights(f_prof.squeeze(-1), neg_mask, float(a.neg_weight_tau))
        with torch.no_grad():
            D_a = torch.cdist(a_flat, a_flat).pow(2) / a_flat.shape[1]                # [B, B]
            k_hard = min(int(v3.hard_k), B - 1)
            Dm = D_a.masked_fill(~neg_mask, float("inf"))
            hard_idx = Dm.topk(k_hard, dim=1, largest=False).indices
            hard_mask = torch.zeros_like(neg_mask).scatter_(1, hard_idx, True) & neg_mask
            log_wa, kw_hard = None, None
            if float(v3.neg_action_kernel) > 0:
                tau_a = float(v3.neg_action_kernel) * D_a[neg_mask].median().clamp_min(1e-8)
                kmat = torch.exp(-D_a / tau_a) * neg_mask
                kmat = kmat / kmat.sum(dim=1, keepdim=True).clamp_min(1e-12) * neg_mask.sum(dim=1, keepdim=True)
                log_wa = torch.log(kmat.clamp_min(1e-6))
                kw_hard = kmat[hard_mask].mean()
        if log_wa is not None:
            log_w = log_wa if log_w is None else log_w + log_wa

        out = OrderedDict()
        S = (z @ q.T) / a.temperature
        l_zq = _v2._masked_mean(_v2._per_anchor_nce(S, neg_mask, log_w), valid)
        l_qz = _v2._masked_mean(_v2._per_anchor_nce(S.T, neg_mask.T, None if log_w is None else log_w.T), valid)
        out["act_loss_sym"] = 0.5 * (l_zq + l_qz)

        if qnet.reg is not None:
            pred = qnet.regress(obs_flat, a_flat)                                       # [B, H, 2]
            out["act_force_reg_loss"] = F.mse_loss(pred[..., 0], f_prof.squeeze(-1)) + \
                F.binary_cross_entropy_with_logits(pred[..., 1], c_prof.squeeze(-1))

        with torch.no_grad():
            out["act_retr_state"] = _v2._retrieval(S, neg_mask, valid)
            out["act_retr_key"] = _v2._retrieval(S.T, neg_mask.T, valid)
            out["act_retr_hard"] = _v2._retrieval(S, hard_mask, hard_mask.any(dim=1))
            perm = torch.randperm(B, device=actions.device)
            z_sh = F.normalize(qnet(obs_flat[perm], a_flat), dim=-1)
            out["act_retr_shuffle"] = _v2._retrieval((z_sh @ q.T) / a.temperature, neg_mask, valid)
            out["act_ceiling"] = torch.log1p(neg_mask.sum(dim=1).float()[valid]).mean()
            out["act_valid_frac"] = valid.float().mean()
            out["act_std_z"] = z.std(dim=0).mean()
            out["act_std_q"] = q.std(dim=0).mean()
            if w_mean is not None:
                out["act_neg_w_mean"] = w_mean
            if kw_hard is not None:
                out["act_kw_hard"] = kw_hard

        if not hasattr(self, "_dbg_cond"):
            self._dbg_cond = True
            print("\n[ManiFlowCaMI v3 DEBUG] conditional action branch")
            print("  query in (obs, actions):", tuple(obs_flat.shape), tuple(a_flat.shape), " key in:", (B, s1 - s0, 2))
            print("  hard_k:", k_hard, " action kernel:", float(v3.neg_action_kernel), " regression:", qnet.reg is not None)
        return out

    def _action_losses(self, obs_cond, batch):
        if self._cond_on:
            return self._cond_action_losses(obs_cond, batch)
        # v2's branch reads the full, unsplit observation token (state_proj input size is To * D)
        if self.algo_config.cami.v3.key_drop_actions and not self._key_remove:
            # "zero" mode: same 9-input encoder, action channels set to 0 (reproduces the first V3 runs)
            batch = dict(batch)
            batch["actions"] = torch.zeros_like(batch["actions"])
        return super(ManiFlowCaMIV3, self)._action_losses(obs_cond, batch)

    # ------------------------------------------------------------------ training
    def train_on_batch(self, batch, epoch, validate=False):
        To = self.algo_config.horizon.observation_horizon
        lcp = self.algo_config.cami.lcp
        act = self.algo_config.cami.action

        with TorchUtils.maybe_no_grad(no_grad=validate):
            info = PolicyAlgo.train_on_batch(self, batch, epoch, validate=validate)

            obs = self._shape_proprio(batch["obs"], train=not validate)
            inputs = {"obs": obs, "goal": batch["goal_obs"]}
            for k in self.obs_shapes:
                assert inputs["obs"][k].ndim - 2 == len(self.obs_shapes[k])
            feats = TensorUtils.time_distributed(inputs, self.nets["policy"]["obs_encoder"],
                                                 inputs_as_kwargs=True)                 # [B, F, D]
            cond, full_tok = self._build_cond(feats[:, :To], self.nets)                 # [B, n_tok, To * D]

            weights = self._sample_weights(batch)
            loss_flow, loss_ct = self._flow_and_consistency_losses(batch["actions"], cond, weights)
            policy_loss = loss_flow + loss_ct
            total = policy_loss
            losses = OrderedDict(loss_flow=loss_flow, loss_ct=loss_ct, policy_loss=policy_loss)
            if weights is not None:
                losses["v3_w_mean_raw"] = weights.mean()          # 1.0 when normalized
                losses["v3_w_max"] = weights.max()

            if self._phys_on:
                phys = self._physics_losses(feats, batch)
                losses.update(phys)
                total = total + lcp.loss_weight * phys["nce_loss"] + lcp.w_pen * phys["pen_loss"] \
                    + lcp.w_mag * phys["mag_loss"] + lcp.w_viol * phys["viol_loss"]
            if self._act_on:
                acts = self._action_losses(full_tok, batch)
                losses.update(acts)
                if self._act_sym:
                    total = total + act.loss_weight_sym * acts["act_loss_sym"]
                    if "act_force_reg_loss" in acts:
                        total = total + float(self.algo_config.cami.v3.force_reg_weight) * acts["act_force_reg_loss"]
                else:
                    total = total + act.loss_weight_state * acts["act_loss_state"] \
                        + act.loss_weight_traj * acts["act_loss_traj"]

            if self._diag_every > 0:
                self._diag_step += 1
                if validate or self._diag_step % self._diag_every == 0:
                    was_training = self.nets.training
                    self.nets.eval()          # no attention dropout in the probe
                    losses.update(self._cond_diagnostics(batch["actions"], cond.detach()))
                    self.nets.train(was_training)

            losses["l2_loss"] = total
            info["losses"] = TensorUtils.detach(losses)
            if not validate:
                info.update(self._step(total))
        return info

    def _cami_optimizer_names(self):
        names = super(ManiFlowCaMIV3, self)._cami_optimizer_names()
        # phi_tokens: gap_encoder sits in the EMA source, but it is still trained only by the
        # physics losses (the conditioning path is stop-gradient), so no extra optimizer is needed
        return names

    def log_info(self, info):
        log = super(ManiFlowCaMIV3, self).log_info(info)
        for k, v in info["losses"].items():
            if k.startswith("v3_") or k == "phi_eff_rank":
                log[k] = v.item()
        return log

    # ------------------------------------------------------------------ inference
    def _get_action_trajectory(self, obs_dict, goal_dict=None):
        """Parent inference + the same proprio shaping and conditioning as training."""
        assert not self.nets.training
        To = self.algo_config.horizon.observation_horizon
        Ta = self.algo_config.horizon.action_horizon
        Tp = self.algo_config.horizon.prediction_horizon
        mf = self.algo_config.maniflow
        N = mf.num_inference_steps

        nets = self.ema.averaged_model if self.ema is not None else self._ema_src

        inputs = {"obs": dict(obs_dict), "goal": goal_dict}
        for k in self.obs_shapes:
            if inputs["obs"][k].ndim - 1 == len(self.obs_shapes[k]):
                inputs["obs"][k] = inputs["obs"][k].unsqueeze(1)
            assert inputs["obs"][k].ndim - 2 == len(self.obs_shapes[k])
        inputs["obs"] = self._shape_proprio(inputs["obs"], train=False)
        feats = TensorUtils.time_distributed(inputs, nets["policy"]["obs_encoder"], inputs_as_kwargs=True)
        assert feats.ndim == 3
        B = feats.shape[0]
        cond, _ = self._build_cond(feats[:, :To], nets)

        naction = torch.randn((B, Tp, self.ac_dim), device=self.device)
        dt = 1.0 / N
        with torch.no_grad():
            for i in range(N):
                t = torch.full((B,), i * dt, device=self.device)
                target_t = torch.full((B,), dt, device=self.device)
                if mf.target_t_mode == "absolute":
                    target_t = t + dt
                v = nets["policy"]["noise_pred_net"](sample=naction, timestep=t,
                                                     target_t=target_t, global_cond=cond)
                naction = naction + v * dt
        start = To - 1
        return naction[:, start:start + Ta]