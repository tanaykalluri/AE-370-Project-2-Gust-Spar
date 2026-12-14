"""Gust-response helpers shared by the verification and results scripts."""
import numpy as np
from scipy.sparse.linalg import spsolve
from .spar import Spar, taper, one_minus_cosine
from .timestep import trapezoid

ZETA = 0.02          # structural damping ratio in modes 1 and 2
N_STUDY = 32         # elements used for the study (see 03_resolution.py)
STEPS_PER_T1 = 800   # time step dt = T1 / STEPS_PER_T1 (see 03_resolution.py)


def make_spar(lam, n=N_STUDY, zeta=ZETA):
    """Linearly tapered spar: lift ~ c, mass ~ c, EI ~ c^3 (constant-gauge box)."""
    s = Spar(n, EI=taper(lam, 3), m=taper(lam, 1), q_shape=taper(lam, 1))
    if zeta > 0:
        s.set_rayleigh_damping(zeta)
    om, _ = s.eig(3)
    s.omega = om
    s.T1 = 2 * np.pi / om[0]
    U_st = spsolve(s.K, s.f)
    s.U_static = U_st
    s.M_root_static = s.root_moment(U_st, 0 * U_st, 0 * U_st, 1.0)
    s.tip_static = U_st[-2]
    return s


def gust_response(s, tg_over_T1, steps_per_T1=STEPS_PER_T1, after=2.5, save_every=1):
    """Respond to a 1-cosine gust of duration tg; returns dict of histories and peaks."""
    tg = tg_over_T1 * s.T1
    dt = s.T1 / steps_per_T1
    tf = tg + after * s.T1
    g = one_minus_cosine(tg)
    z = np.zeros(s.K.shape[0])
    t, U, V, Mr = trapezoid(s, z, z, g, tf, dt, save_every=save_every, root_moment=True)
    return dict(t=t, U=U, V=V, Mroot=Mr, tg=tg, dt=dt,
                daf_root=np.max(np.abs(Mr)) / s.M_root_static,
                daf_tip=np.max(np.abs(U[:, -2])) / s.tip_static)


def one_mode_daf(s, tg_over_T1, steps_per_T1=STEPS_PER_T1, after=2.5):
    """Single-mode (mode-displacement) estimate of the root-moment DAF.

    Projects onto the first FEM mode: q'' + 2 zeta w1 q' + w1^2 q = phi1^T f g(t),
    marched with the same trapezoid rule, and takes M_root = q(t) * M_root[phi1].
    """
    om, V = s.eig(1); w1 = om[0]; phi = V[:, 0]
    a, b = s.rayleigh; c1 = a + b * w1**2            # = 2 zeta_1 w1
    p1 = phi @ s.f
    Mphi = s.root_moment(phi, 0 * phi, 0 * phi, 0.0)  # elastic root moment of mode 1
    tg = tg_over_T1 * s.T1; dt = s.T1 / steps_per_T1
    g = one_minus_cosine(tg); n = int(round((tg + after * s.T1) / dt))
    q = v = 0.0; qmax = 0.0; gk = g(0.0)
    A = np.array([[1.0, -dt / 2], [dt / 2 * w1**2, 1 + dt / 2 * c1]])
    Ainv = np.linalg.inv(A)
    for k in range(n):
        gk1 = g((k + 1) * dt)
        rhs = np.array([q + dt / 2 * v,
                        v + dt / 2 * (p1 * (gk + gk1) - c1 * v - w1**2 * q)])
        q, v = Ainv @ rhs; gk = gk1
        qmax = max(qmax, abs(q))
    return qmax * abs(Mphi) / s.M_root_static
