"""Which n and dt does the gust study need? Errors in the quantities of interest
(peak root moment and peak tip deflection) against a fine reference, for the most
demanding cases in the study: the shortest gust and the strongest taper."""
from common import *
import numpy as np, json
from src.study import make_spar, gust_response

cases = [(0.3, 0.1), (0.3, 1.0), (1.0, 0.1)]       # (taper ratio, tg/T1)
REF_N, REF_STEPS = 64, 3200
out = {}
ns = [2, 4, 8, 16, 32]
steps = [25, 50, 100, 200, 400, 800]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for ci, (lam, r) in enumerate(cases):
    ref = gust_response(make_spar(lam, n=REF_N), r, steps_per_T1=REF_STEPS)
    e_n = []
    for n in ns:
        R = gust_response(make_spar(lam, n=n), r, steps_per_T1=REF_STEPS)
        e_n.append([abs(R["daf_root"] - ref["daf_root"]) / ref["daf_root"],
                    abs(R["daf_tip"] - ref["daf_tip"]) / ref["daf_tip"]])
    s32 = make_spar(lam, n=REF_N)
    e_t = []
    for k in steps:
        R = gust_response(s32, r, steps_per_T1=k)
        e_t.append([abs(R["daf_root"] - ref["daf_root"]) / ref["daf_root"],
                    abs(R["daf_tip"] - ref["daf_tip"]) / ref["daf_tip"]])
    e_n, e_t = np.array(e_n), np.array(e_t)
    key = f"lam={lam}, tg/T1={r}"
    out[key] = {"ref_daf_root": ref["daf_root"], "ref_daf_tip": ref["daf_tip"],
                "n": ns, "err_n_root": e_n[:, 0].tolist(), "err_n_tip": e_n[:, 1].tolist(),
                "steps_per_T1": steps, "err_dt_root": e_t[:, 0].tolist(), "err_dt_tip": e_t[:, 1].tolist()}
    print(key, "\n n:", e_n, "\n dt:", e_t)
    lbl = rf"$\lambda_c={lam}$, $t_g/T_1={r}$"
    ax[0].loglog(1 / np.array(ns), e_n[:, 0], "o-", color=COLORS[ci], label=lbl)
    ax[1].loglog(1 / np.array(steps), e_t[:, 0], "o-", color=COLORS[ci], label=lbl)
h = 1 / np.array(ns); d = 1 / np.array(steps)
ax[0].loglog(h, 2e-2 * (h / h[0])**4, "k--", lw=1, label=r"$\propto\Delta x^4$")
ax[1].loglog(d, 3e-2 * (d / d[0])**2, "k--", lw=1, label=r"$\propto\Delta t^2$")
for a in ax:
    a.axhline(1e-3, color="0.5", lw=0.8, ls=":")
ax[0].axvline(1 / 32, color="0.5", lw=0.8); ax[1].axvline(1 / 800, color="0.5", lw=0.8)
ax[0].set(xlabel=r"$\Delta x$", ylabel="relative error in root-moment DAF",
          title=rf"(a) Mesh ($\Delta t=T_1/{REF_STEPS}$)")
ax[1].set(xlabel=r"$\Delta t/T_1$", ylabel="relative error in root-moment DAF",
          title=rf"(b) Time step ($n={REF_N}$)")
ax[0].legend(fontsize=7.5); clean_log(*ax)
fig.tight_layout(); fig.savefig(FIG / "resolution.png")
json.dump(out, open(RES / "resolution.json", "w"), indent=1)
