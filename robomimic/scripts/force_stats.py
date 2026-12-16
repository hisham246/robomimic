"""
Force / torque statistics for setting CaMI v3 scales.

    python force_stats.py /path/to/square_image_84_with_force.hdf5 [force_scale]

Prints |f| and |tau| percentiles in contact vs free space, then what the current scaling
does to (a) the norm-mode impulse input, (b) the 12-ch rectified input, and (c) the
contact-weight activity term min(||w_bar||_1, 1). Suggests torque_scale and a free-space bias.
"""
import sys
import h5py
import numpy as np

path = sys.argv[1]
force_scale = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
F, C = [], []
with h5py.File(path, "r") as h:
    for d in h["data"]:
        g = h["data"][d]
        # force / contact_label may live at the demo top level or under obs/
        fg = g if "force" in g else g["obs"]
        cg = g if "contact_label" in g else g["obs"]
        F.append(np.asarray(fg["force"], dtype=np.float64))
        C.append(np.asarray(cg["contact_label"]).reshape(-1) > 0.5)
F, C = np.concatenate(F), np.concatenate(C)
f, tau = np.linalg.norm(F[:, :3], axis=1), np.linalg.norm(F[:, 3:6], axis=1)
q = [5, 25, 50, 75, 95, 99]


def show(name, x):
    print("  {:<22s} contact {}  | free {}".format(
        name, np.round(np.percentile(x[C], q), 3), np.round(np.percentile(x[~C], q), 3)))


print("steps: {}  contact fraction: {:.3f}   percentiles {}".format(len(F), C.mean(), q))
show("|f| [N]", f)
show("|tau| [Nm]", tau)
print("\nfree-space mean wrench (bias candidate):", np.round(F[~C].mean(0), 3))
ts = np.percentile(tau[C], 95) / max(np.percentile(f[C], 95) / force_scale, 1e-9)
print("suggested torque_scale (tau matches f/force_scale at contact p95): {:.4f}".format(ts))

for name, t_scale in (("torque_scale=1.0", 1.0), ("suggested", ts)):
    w = np.concatenate([F[:, :3] / force_scale, F[:, 3:6] / t_scale], 1)
    act = np.minimum(np.abs(w).sum(1), 1.0)
    rect_l1 = np.minimum(np.concatenate([np.maximum(w, 0), np.maximum(-w, 0)], 1), 10.0).sum(1)
    print("\n[{}]".format(name))
    show("rectified L1 (L_mag tgt)", rect_l1)
    show("contact-weight activity", act)
    print("  fraction of FREE steps with activity >= 0.99: {:.3f}".format((act[~C] >= 0.99).mean()))
show_norm = np.minimum(f / force_scale, 10.0)
print("\n[norm mode] impulse input |f|/force_scale:")
show("|f|/s_f", show_norm)