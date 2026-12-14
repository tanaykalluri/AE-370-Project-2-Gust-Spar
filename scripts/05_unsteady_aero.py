"""Extension: unsteady (Kussner) gust lift and aerodynamic damping.

Checks: the Kussner lag reduces exactly to the quasi-steady model when k1 = 0, its
closed form matches a direct numerical integration, the aerodynamic damping gives the
prescribed decay rate in free vibration, and the time-step error of the DAF.
Results: root-moment DAF vs gust duration for the three aerodynamic models, and the
worst-case DAF vs aerodynamic damping and reduced frequency."""
from common import *
import numpy as np, json
from src.study import (make_spar, make_aero_spar, gust_response, gust_response_aero,
                       kussner_lag, K_RED, ZETA_AERO)
from src.timestep import trapezoid

out = {"k_red": K_RED, "zeta_aero": ZETA_AERO}
LAM = 0.3
RATIOS = np.geomspace(0.1, 5.0, 41)

# ---- checks ----
s = make_spar(LAM)
out["check_kred0_vs_quasisteady"] = max(
    abs(gust_response(s, r)["daf_root"] - gust_response_aero(s, r, k_red=0.0)["daf_root"]) for r in (0.25, 1.0, 3.0))
tg = 0.5; T = np.array([0.05, 0.34]); t = np.linspace(0, 2, 40001); dtt = t[1] - t[0]
gd = np.where(t <= tg, np.pi / tg * np.sin(2 * np.pi * t / tg), 0.0)
zn = np.zeros((len(t), 2))
for k in range(len(t) - 1):
    zn[k + 1] = (zn[k] * (1 - dtt / (2 * T)) + dtt / 2 * (gd[k] + gd[k + 1])) / (1 + dtt / (2 * T))
out["check_lag_closed_form_max_err"] = float(np.max(np.abs(zn - kussner_lag(t, tg, T))))

# free decay with aerodynamic damping only (zeta_s = 0): measured vs prescribed damping ratio
sa = make_aero_spar(LAM, zeta_aero=ZETA_AERO, zeta=0.0)
om, V = sa.eig(1); U0 = V[:, 0].copy(); V0 = 0 * U0
tt, U, Vv = trapezoid(sa, U0, V0, lambda t: 0.0, 6 * sa.T1, sa.T1 / 800)
tip = U[:, -2]
pk = [i for i in range(1, len(tip) - 1) if tip[i] > tip[i - 1] and tip[i] >= tip[i + 1] and tip[i] > 0]
delta = np.log(tip[pk[0]] / tip[pk[-1]]) / (len(pk) - 1)
zeta_meas = delta / np.sqrt(4 * np.pi**2 + delta**2)
out["check_free_decay_zeta_measured"] = float(zeta_meas)

# time-step check for the unsteady model (short gust is the hardest case)
sb = make_aero_spar(LAM)
ref = gust_response_aero(sb, 0.1, steps_per_T1=3200)["daf_root"]
out["check_dt_err_T1_over_800_short_gust"] = float(abs(gust_response_aero(sb, 0.1)["daf_root"] - ref) / ref)
print({k: v for k, v in out.items() if k.startswith("check")})

# ---- DAF vs gust duration for three aerodynamic models ----
models = [("quasi-steady lift, structural damping only", make_spar(LAM), 0.0),
          (f"Küssner lift ($k_1={K_RED}$)", make_spar(LAM), K_RED),
          (rf"Küssner lift + aero damping ($\zeta_a={ZETA_AERO}$)", make_aero_spar(LAM), K_RED)]
curves = {}
for name, sm, kr in models:
    d = np.array([gust_response_aero(sm, r, k_red=kr)["daf_root"] for r in RATIOS])
    i = int(np.argmax(d)); curves[name] = d
    out.setdefault("models", {})[name] = dict(peak_daf=float(d[i]), tuned_tg_over_T1=float(RATIOS[i]),
                                              daf_at_0p25=float(np.interp(np.log(0.25), np.log(RATIOS), d)))
    print(name, d[i], RATIOS[i])

# ---- worst case vs aerodynamic damping, for three reduced frequencies ----
zetas = [0.0, 0.05, 0.10, 0.15, 0.20]
krs = [0.0, 0.15, 0.30]
fine = np.geomspace(0.5, 2.0, 15)
sweep = {}
for kr in krs:
    row = []
    for za in zetas:
        sm = make_aero_spar(LAM, zeta_aero=za)
        row.append(float(max(gust_response_aero(sm, r, k_red=kr)["daf_root"] for r in fine)))
    sweep[str(kr)] = row
    print("k1", kr, row)
out["worst_case_sweep"] = dict(zeta_aero=zetas, k_red=krs, peak_daf=sweep)
json.dump(out, open(RES / "unsteady_aero.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
for i, (name, d) in enumerate(curves.items()):
    ax[0].semilogx(RATIOS, d, color=COLORS[i], lw=1.8, ls=["-", "--", "-."][i], label=name)
ax[0].axhline(1, color="k", lw=0.8)
ax[0].set(xlabel=r"$t_g/T_1$", ylabel=r"root-moment DAF", ylim=(0, 1.6),
          title=rf"(a) Effect of the aerodynamic model, $\lambda_c={LAM}$")
ax[0].legend(fontsize=8, loc="upper left")
for i, kr in enumerate(krs):
    ax[1].plot(zetas, sweep[str(kr)], "o-", color=COLORS[i], label=rf"$k_1={kr}$" + (" (quasi-steady lift)" if kr == 0 else ""))
ax[1].set(xlabel=r"aerodynamic damping ratio of mode 1, $\zeta_a$", ylabel="worst-case root-moment DAF",
          title=rf"(b) Worst case over $t_g$, $\lambda_c={LAM}$")
ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "unsteady_aero.png")
