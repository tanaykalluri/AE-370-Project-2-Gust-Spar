"""Why trapezoid: where the eigenvalues of the semi-discrete spar lie (Lectures 12, 13, 21),
and what RK4 / BDF2 / trapezoid do to the energy of a free vibration."""
from common import *
import numpy as np, json
import scipy.sparse as sp
from scipy.linalg import eigvals
from scipy.sparse.linalg import spsolve
from src.spar import Spar
from src.study import make_spar
from src.timestep import trapezoid, rk4, bdf2

out = {}
# ---- eigenvalues of the first-order system z' = J z, J = [[0, I], [-M^-1 K, -M^-1 C]] ----
rows = []
for n in [4, 8, 16, 32, 64]:
    s = make_spar(0.3, n=n)
    om = np.sqrt(np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(s.M.toarray()),
          np.linalg.solve(np.linalg.cholesky(s.M.toarray()), s.K.toarray()).T)))
    rows.append(dict(n=n, omega_min=float(om[0]), omega_max=float(om[-1]),
                     stiffness_ratio=float(om[-1] / om[0]),
                     rk4_dt_limit_over_T1=float(2.828 / om[-1] / s.T1)))
out["eigs"] = rows
for r in rows: print(r)

s = make_spar(0.3, n=16)
Minv = np.linalg.inv(s.M.toarray()); N = s.K.shape[0]
J = np.block([[np.zeros((N, N)), np.eye(N)], [-Minv @ s.K.toarray(), -Minv @ s.C.toarray()]])
lam = eigvals(J)
s0 = make_spar(0.3, n=16, zeta=0.0)
J0 = np.block([[np.zeros((N, N)), np.eye(N)], [-Minv @ s0.K.toarray(), np.zeros((N, N))]])
lam0 = eigvals(J0)

# ---- energy of an undamped free vibration from the static shape (many modes) ----
U0 = spsolve(s0.K, s0.f); V0 = 0 * U0
zero = lambda t: 0.0
T1 = s0.T1; tf = 10 * T1
om_max = rows[2]["omega_max"]
dt_big = T1 / 40                     # what accuracy in mode 1 alone would allow
energies = {}
for name, fn, dt in [("trapezoid", trapezoid, dt_big), ("BDF2", bdf2, dt_big),
                     ("RK4 (dt = T1/40): blows up", rk4, dt_big),
                     ("RK4 (dt at 0.95x stability limit)", rk4, 0.95 * 2.785 / om_max)]:
    t, U, V = fn(s0, U0, V0, zero, tf, dt, save_every=max(1, int(round((T1/40)/dt))))
    E = np.array([s0.energy(u, v) for u, v in zip(U, V)])
    energies[name] = (t, E / E[0])
    print(name, dt / T1, E[-1] / E[0])
out["energy_final_ratio"] = {k: float(v[1][-1]) for k, v in energies.items()}
out["dt_big_over_T1"] = dt_big / T1
out["omega_max_dt_big_n16"] = om_max * dt_big
json.dump(out, open(RES / "stability.json", "w"), indent=1)

# ---- figure ----
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
dt = dt_big
th = np.linspace(0, 2 * np.pi, 800); zc = np.exp(1j * th)
# RK4 boundary: |R(w)| = 1, traced by solving R(w) = e^{i th}
pts = []
for e in zc:
    r = np.roots([1 / 24, 1 / 6, 1 / 2, 1, 1 - e]); pts.extend(r)
pts = np.array(pts)
ax[0].plot(pts.real, pts.imag, ".", ms=1.2, color=COLORS[1], label="RK4 stability boundary")
# BDF2 boundary: w = (3 - 4/z + 1/z^2)/2 with z = e^{i th}
wb = (3 - 4 / zc + 1 / zc**2) / 2
ax[0].plot(wb.real, wb.imag, "-", color=COLORS[2], lw=1.2, label="BDF2 boundary (stable outside)")
ax[0].axvline(0, color=COLORS[0], lw=1.6, label="trapezoid boundary (stable for Re $w\\leq 0$)")
ax[0].plot((dt * lam0).real, (dt * lam0).imag, "kx", ms=5, label=r"$w=\Delta t\,\lambda$, undamped")
ax[0].plot((dt * lam).real, (dt * lam).imag, "o", mfc="none", ms=5, color=COLORS[3], label=r"$w=\Delta t\,\lambda$, $\zeta=2\%$")
ax[0].set(xlabel="Re $w$", ylabel="Im $w$", xlim=(-6, 4), ylim=(-12, 12),
          title=rf"(a) $\Delta t\lambda$ for $n=16$, $\lambda_c=0.3$, $\Delta t=T_1/40$")
ax[0].legend(fontsize=7.5, loc="lower left")
wmax0 = np.max(np.abs(dt * lam0)); wmin_re = np.min((dt * lam).real)
ax[0].text(0.98, 0.98, f"off the chart: undamped $|w|$ up to {wmax0:.0f}\n"
           f"damped: Re $w$ down to {wmin_re:.0f}\nRK4 needs $|w|\\lesssim 2.8$",
           transform=ax[0].transAxes, ha="right", va="top", fontsize=8,
           bbox=dict(fc="white", ec="0.7"))
for i, (k, (t, E)) in enumerate(energies.items()):
    ax[1].plot(t / T1, E, color=COLORS[i], lw=1.6 if i == 0 else 1.2,
               ls=["-", "--", ":", "-."][i], label=k)
ax[1].set(xlabel=r"$t/T_1$", ylabel=r"$E(t)/E(0)$", ylim=(0, 1.15),
          title="(b) Energy of an undamped free vibration, $n=16$")
ax[1].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "stability.png")
