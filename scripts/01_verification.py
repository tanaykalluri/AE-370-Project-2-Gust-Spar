"""Independent checks: exact cantilever modes, exact free vibration, and the
Lecture 19 static tapered-spar solution reached as the long-time limit."""
from common import *
import numpy as np, json
from scipy.sparse.linalg import spsolve
from src.spar import Spar, one_minus_cosine
from src.timestep import trapezoid

one = lambda x: np.ones_like(np.asarray(x, float))
BL = np.array([1.875104068711961, 4.694091132974175, 7.854757438237613, 10.99554073487547])
out = {}

# ---- (a) natural frequencies of a uniform cantilever vs. the exact beta_k L ----
ns = [2, 4, 8, 16, 32]
ferr = []
for n in ns:
    om, _ = Spar(n, one, one).eig(4)
    ferr.append(np.abs(om - BL**2) / BL**2)
ferr = np.array(ferr)
out["freq_rel_err"] = {str(n): ferr[i].tolist() for i, n in enumerate(ns)}

# ---- (b) exact free vibration in mode 1: w = phi1(x) cos(w1 t) ----
b = BL[0]; w1 = b**2
sig = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
phi = lambda x: np.cosh(b*x) - np.cos(b*x) - sig*(np.sinh(b*x) - np.sin(b*x))
dphi = lambda x: b*(np.sinh(b*x) + np.sin(b*x) - sig*(np.cosh(b*x) - np.cos(b*x)))
phi_tip = phi(1.0); M0_exact = 2 * b**2           # EI phi''(0) = 2 beta^2
T1 = 2*np.pi/w1; tf = 2*T1
zero = lambda t: 0.0

def run(n, dt):
    s = Spar(n, one, one)
    U0 = s.nodal_from_function(phi, dphi); V0 = 0*U0
    t, U, V, Mr = trapezoid(s, U0, V0, zero, tf, dt, root_moment=True)
    e_tip = np.max(np.abs(U[:, -2] - phi_tip*np.cos(w1*t)))
    e_M = np.max(np.abs(Mr - M0_exact*np.cos(w1*t)))
    return t, U, Mr, e_tip/abs(phi_tip), e_M/M0_exact

# time history for the figure
t, U, Mr, _, _ = run(16, T1/50)
# convergence in space (tiny dt) and in time (fine mesh)
dt_tiny = T1/20000
sp_ns = [1, 2, 4, 8, 16]
sp_err = np.array([run(n, dt_tiny)[3:] for n in sp_ns])
dts = T1/np.array([25, 50, 100, 200, 400, 800])
tm_err = np.array([run(32, dt)[3:] for dt in dts])
out["space_conv"] = {"n": sp_ns, "tip": sp_err[:, 0].tolist(), "root_moment": sp_err[:, 1].tolist()}
out["time_conv"] = {"dt_over_T1": (dts/T1).tolist(), "tip": tm_err[:, 0].tolist(), "root_moment": tm_err[:, 1].tolist()}

# ---- (c) Lecture 19 tapered spar as the long-time limit of a slow, damped load ----
s = Spar(16, lambda x: 1 - x/2, one, one)
s.set_rayleigh_damping(0.05)
Tst = 2*np.pi/s.eig(1)[0][0]
ramp = lambda tt: min(tt/(10*Tst), 1.0)
z = np.zeros(s.K.shape[0])
ts, Us, Vs, Ms = trapezoid(s, z, z, ramp, 30*Tst, Tst/100, root_moment=True)
tip_exact = 5/6 - np.log(2)
out["static_limit"] = {"tip_final": float(Us[-1, -2]), "tip_exact": tip_exact,
                       "root_moment_final": float(Ms[-1]), "root_moment_exact": 0.5,
                       "tip_rel_err": float(abs(Us[-1, -2]-tip_exact)/tip_exact),
                       "M_rel_err": float(abs(Ms[-1]-0.5)/0.5)}
json.dump(out, open(RES/"verification.json", "w"), indent=1)
print(json.dumps(out["static_limit"], indent=1))
print("space:", sp_err, "\ntime:", tm_err)

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
for k in range(3):
    ax[0].loglog(1/np.array(ns), ferr[:, k], "o-", color=COLORS[k], label=f"mode {k+1}")
h = 1/np.array(ns)
ax[0].loglog(h, 0.5*ferr[-1, 0]*(h/h[-1])**4, "k--", lw=1, label=r"$\propto\Delta x^4$")
ax[0].set(xlabel=r"$\Delta x$", ylabel=r"$|\omega_k-\omega_k^{\rm exact}|/\omega_k^{\rm exact}$",
          title="(a) Natural frequencies, uniform spar")
ax[0].legend(fontsize=8)
tt = np.linspace(0, tf, 600)
ax[1].plot(tt/T1, phi_tip*np.cos(w1*tt), "k-", lw=1, label="exact")
ax[1].plot(t[::2]/T1, U[::2, -2], "o", ms=3, color=COLORS[0], label=r"trapezoid, $n=16$, $\Delta t=T_1/50$")
ax[1].set(xlabel=r"$t/T_1$", ylabel=r"tip deflection $w(1,t)$", title="(b) Free vibration in mode 1")
ax[1].legend(fontsize=8, loc="lower left")
ax[2].plot(ts/Tst, Us[:, -2]/tip_exact, color=COLORS[1], label=r"$w(1,t)/w_{\rm static}$")
ax[2].plot(ts/Tst, Ms/0.5, color=COLORS[0], ls="--", label=r"$M(0,t)/M_{\rm static}$")
ax[2].axhline(1, color="k", lw=0.8)
ax[2].set(xlabel=r"$t/T_1$", ylabel="ratio to exact static value",
          title="(c) Slow load on Lecture 19 spar")
ax[2].legend(fontsize=8, loc="lower right")
clean_log(ax[0]); fig.tight_layout(); fig.savefig(FIG/"verification.png")

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
hs = 1/np.array(sp_ns)
ax[0].loglog(hs, sp_err[:, 0], "o-", color=COLORS[0], label="tip deflection")
ax[0].loglog(hs, sp_err[:, 1], "s-", color=COLORS[1], label="root moment (reaction)")
ax[0].loglog(hs, sp_err[-1, 0]*(hs/hs[-1])**4, "k--", lw=1, label=r"$\propto\Delta x^4$")
ax[0].set(xlabel=r"$\Delta x$", ylabel="max relative error over $0\\leq t\\leq 2T_1$",
          title=r"(a) Space ($\Delta t=T_1/20000$)")
ax[0].legend(fontsize=8)
ax[1].loglog(dts/T1, tm_err[:, 0], "o-", color=COLORS[0], label="tip deflection")
ax[1].loglog(dts/T1, tm_err[:, 1], "s-", color=COLORS[1], label="root moment (reaction)")
ax[1].loglog(dts/T1, tm_err[-1, 0]*(dts/dts[-1])**2, "k--", lw=1, label=r"$\propto\Delta t^2$")
ax[1].set(xlabel=r"$\Delta t/T_1$", ylabel="max relative error over $0\\leq t\\leq 2T_1$",
          title=r"(b) Time ($n=32$)")
ax[1].legend(fontsize=8)
clean_log(*ax); fig.tight_layout(); fig.savefig(FIG/"convergence_exact.png")
