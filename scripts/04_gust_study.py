"""Results: dynamic amplification of a tapered spar's bending moment in a
1-cosine gust, as a function of gust duration and taper."""
from common import *
import numpy as np, json, csv
from src.spar import hermite_xx, one_minus_cosine
from src.study import make_spar, gust_response, one_mode_daf, ZETA, N_STUDY, STEPS_PER_T1

TAPERS = [1.0, 0.6, 0.3]
RATIOS = np.geomspace(0.1, 5.0, 41)
# Illustrative aircraft for mapping the certification gust range onto tg/T1:
# first wing-bending frequency 2 Hz (T1 = 0.5 s), true airspeed 200 m/s,
# gust gradient H = 30-350 ft (9.1-106.7 m), tg = 2H/V.
T1_DIM, V_DIM = 0.5, 200.0
H_RANGE = np.array([30, 350]) * 0.3048
FAR_BAND = 2 * H_RANGE / V_DIM / T1_DIM
out = {"far_band_tg_over_T1": FAR_BAND.tolist(), "zeta": ZETA, "n": N_STUDY,
       "steps_per_T1": STEPS_PER_T1, "tapers": {}}

# ---------------- (1) DAF vs gust duration, full model and one mode ----------------
daf = {}
for lam in TAPERS:
    s = make_spar(lam)
    full = np.array([gust_response(s, r)["daf_root"] for r in RATIOS])
    tip = np.array([gust_response(s, r)["daf_tip"] for r in RATIOS])
    one = np.array([one_mode_daf(s, r) for r in RATIOS])
    daf[lam] = (full, tip, one)
    i = int(np.argmax(full))
    out["tapers"][str(lam)] = dict(
        T1=s.T1, omega=s.omega.tolist(), w2_over_w1=float(s.omega[1] / s.omega[0]),
        w3_over_w1=float(s.omega[2] / s.omega[0]), M_root_static=s.M_root_static,
        tip_static=s.tip_static, rayleigh=list(map(float, s.rayleigh)),
        peak_daf_root=float(full[i]), tuned_tg_over_T1=float(RATIOS[i]),
        peak_daf_tip=float(tip.max()), peak_daf_one_mode=float(one.max()),
        tuned_tg_one_mode=float(RATIOS[int(np.argmax(one))]),
        max_one_mode_underprediction_in_far_band=float(np.max(
            ((full - one) / full)[(RATIOS >= FAR_BAND[0]) & (RATIOS <= FAR_BAND[1])])),
        daf_far_band_min=float(np.min(full[(RATIOS >= FAR_BAND[0]) & (RATIOS <= FAR_BAND[1])])))
    print(lam, out["tapers"][str(lam)])
with open(RES / "daf_vs_duration.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["tg_over_T1"] + [f"{k}_{lam}" for lam in TAPERS for k in ("full", "tip", "onemode")])
    for j, r in enumerate(RATIOS):
        w.writerow([r] + [daf[lam][k][j] for lam in TAPERS for k in range(3)])

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
for i, lam in enumerate(TAPERS):
    full, tip, one = daf[lam]
    ax[0].semilogx(RATIOS, full, "-", color=COLORS[i], lw=1.8, label=rf"full model, $\lambda_c={lam}$")
    ax[0].semilogx(RATIOS, one, "--", color=COLORS[i], lw=1.1, label=rf"one mode, $\lambda_c={lam}$")
    ax[1].semilogx(RATIOS, (full - one) / full * 100, "-", color=COLORS[i], label=rf"$\lambda_c={lam}$")
for a in ax:
    a.axvspan(*FAR_BAND, color="0.85", alpha=0.6, lw=0)
ax[0].axhline(1, color="k", lw=0.8)
ax[0].text(np.sqrt(FAR_BAND[0] * FAR_BAND[1]), 0.08, "certification\ngust range*", ha="center", fontsize=8)
ax[0].set(xlabel=r"gust duration / first bending period, $t_g/T_1$",
          ylabel=r"root-moment DAF  $\max_t|M(0,t)|/M_{\rm static}(0)$",
          title="(a) Dynamic amplification of the root bending moment", ylim=(0, 1.8))
ax[0].legend(fontsize=7.5, ncol=1, loc="upper left")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel=r"$t_g/T_1$", ylabel="one-mode under-prediction of peak root moment (%)",
          title="(b) What a single-mode model misses")
ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "daf_vs_duration.png")

# ---------------- (2) peak DAF and tuned duration vs taper ----------------
lams = np.round(np.linspace(0.2, 1.0, 9), 3)
fine = np.geomspace(0.4, 2.5, 29)
peak, tuned, peak1, Trat = [], [], [], []
for lam in lams:
    s = make_spar(lam)
    d = np.array([gust_response(s, r)["daf_root"] for r in fine])
    d1 = np.array([one_mode_daf(s, r) for r in fine])
    i = int(np.argmax(d))
    # parabolic refinement of the maximum in log(tg)
    if 0 < i < len(fine) - 1:
        xl = np.log(fine[i - 1:i + 2]); c = np.polyfit(xl, d[i - 1:i + 2], 2)
        xs = -c[1] / (2 * c[0]); tuned.append(float(np.exp(xs))); peak.append(float(np.polyval(c, xs)))
    else:
        tuned.append(float(fine[i])); peak.append(float(d[i]))
    peak1.append(float(d1.max())); Trat.append(float(s.omega[1] / s.omega[0]))
out["taper_sweep"] = dict(lam=lams.tolist(), peak_daf=peak, tuned_tg_over_T1=tuned,
                          peak_daf_one_mode=peak1, w2_over_w1=Trat)
print(out["taper_sweep"])

# ---------------- (3) spanwise envelope and time histories (lam = 0.3) ----------------
def midpoint_moment_matrix(s):
    """Rows map the full DOF vector to EI w'' at each element midpoint."""
    B = np.zeros((s.n, 2 * (s.n + 1)))
    for e in range(s.n):
        B[e, 2 * e:2 * e + 4] = s.EI(s.x[e] + 0.5 * s.dx) * hermite_xx(0.5, s.dx)
    return B[:, s.free], s.x[:-1] + 0.5 * s.dx

def static_moment(lam, xs):
    xi = np.linspace(0, 1, 20001); c = 1 - (1 - lam) * xi
    return np.array([np.trapezoid(np.where(xi >= x, (xi - x) * c, 0.0), xi) for x in xs])

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
env_out = {}
for i, (lam, r) in enumerate([(0.3, 0.25), (0.3, 1.0), (0.3, 3.0), (1.0, 1.0)]):
    s = make_spar(lam); B, xm = midpoint_moment_matrix(s)
    R = gust_response(s, r)
    b = s.rayleigh[1]
    Mf = (R["U"] + b * R["V"]) @ B.T                     # internal moment, elastic + viscous
    Mst = static_moment(lam, xm)
    env = np.max(np.abs(Mf), axis=0)
    env_out[f"lam={lam}, tg/T1={r}"] = dict(x=xm.tolist(), env_over_root_static=(env / Mst[0]).tolist(),
                                             ratio_local=(env / Mst).tolist())
    ax[0].plot(xm, env / Mst[0], color=COLORS[i], ls="-" if lam == 0.3 else "--", marker="o", ms=2.5,
               label=rf"$\lambda_c={lam}$, $t_g/T_1={r}$")
    if lam == 0.3:
        ax[1].plot(R["t"] / s.T1, R["Mroot"] / s.M_root_static, color=COLORS[i],
                   label=rf"$t_g/T_1={r}$ (DAF {R['daf_root']:.2f})")
        ax[1].plot(R["t"] / s.T1, one_minus_cosine(R["tg"])(R["t"]), color=COLORS[i], lw=0.8, ls=":")
for lam, ls in [(0.3, "-"), (1.0, "--")]:
    xm2 = np.linspace(0, 1, 101); Ms = static_moment(lam, xm2)
    ax[0].plot(xm2, Ms / Ms[0], color="k", lw=1.0, ls=ls, label=rf"static, $\lambda_c={lam}$")
out["envelope"] = env_out
ax[0].set(xlabel=r"spanwise station $x$ (root $=0$, tip $=1$)",
          ylabel=r"$\max_t|M(x,t)|\,/\,M_{\rm static}(0)$",
          title="(a) Spanwise envelope of bending moment", xlim=(0, 1), ylim=(0, None))
ax[0].legend(fontsize=7.5)
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set(xlabel=r"$t/T_1$", ylabel=r"$M(0,t)/M_{\rm static}(0)$  (dotted: gust $g(t)$)",
          title=r"(b) Root moment histories, $\lambda_c=0.3$", xlim=(0, 4))
ax[1].legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "envelope_history.png")

fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.plot(lams, peak, "o-", color=COLORS[0], label="full model: worst-case DAF")
ax.plot(lams, peak1, "s--", color=COLORS[1], label="one mode: worst-case DAF")
ax2 = ax.twinx(); ax2.plot(lams, tuned, "^:", color=COLORS[2], label=r"tuned $t_g/T_1$ (right)")
ax2.set_ylabel(r"tuned gust duration $t_g/T_1$", color=COLORS[2]); ax2.grid(False)
ax.set(xlabel=r"taper ratio $\lambda_c=c_{\rm tip}/c_{\rm root}$", ylabel="worst-case root-moment DAF",
       title="Worst-case (tuned) gust vs. taper")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(FIG / "taper_sweep.png")

# ---------------- spar property figure ----------------
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
xx = np.linspace(0, 1, 200)
for i, lam in enumerate(TAPERS):
    c = 1 - (1 - lam) * xx
    ax[0].plot(xx, c**3, color=COLORS[i], label=rf"$EI/EI_r$, $\lambda_c={lam}$")
    ax[0].plot(xx, c, color=COLORS[i], ls="--", lw=1)
ax[0].set(xlabel="$x$", ylabel="normalized property", title=r"(a) $EI\propto c^3$ (solid), $m, q\propto c$ (dashed)")
ax[0].legend(fontsize=7.5)
tt = np.linspace(-0.1, 1.3, 400)
ax[1].plot(tt, one_minus_cosine(1.0)(tt), color="k")
ax[1].set(xlabel=r"$t/t_g$", ylabel=r"$g(t)$", title="(b) 1-cosine gust time history")
fig.tight_layout(); fig.savefig(FIG / "problem_setup.png")

json.dump(out, open(RES / "gust_study.json", "w"), indent=1)
