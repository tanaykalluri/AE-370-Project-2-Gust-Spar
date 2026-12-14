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
    c1 = float(phi @ (s.C @ phi))                    # modal damping, = 2 zeta_1 w1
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


# ---------------------------------------------------------------------------
# Unsteady gust lift (Kussner) and quasi-steady aerodynamic damping
# ---------------------------------------------------------------------------
# Sears-Sparks approximation of the Kussner function, s = 2 V t / c (semi-chords):
#   psi(s) = 1 - 0.5 exp(-0.13 s) - 0.5 exp(-s)
KUSSNER_A = np.array([0.5, 0.5])
KUSSNER_B = np.array([0.13, 1.0])
K_RED = 0.15         # reduced frequency of mode 1, k1 = omega1 c_r / (2V)  (baseline)
ZETA_AERO = 0.10     # aerodynamic damping ratio of mode 1 (baseline)


def make_aero_spar(lam, zeta_aero=ZETA_AERO, n=N_STUDY, zeta=ZETA):
    """Spar with structural Rayleigh damping plus strip-theory aerodynamic damping
    -kappa c(x)/c_r w_t, with kappa set so mode 1 has aerodynamic damping ratio zeta_aero."""
    s = make_spar(lam, n=n, zeta=zeta)
    if zeta_aero > 0:
        om, V = s.eig(1); phi = V[:, 0]
        Ca1 = s.aero_matrix_full(taper(lam, 1))[s.free][:, s.free]
        kappa = 2 * om[0] * zeta_aero / float(phi @ (Ca1 @ phi))
        s.add_aero_damping(kappa, taper(lam, 1))
    s.zeta_aero = zeta_aero
    return s


def kussner_lag(t, tg, T):
    """z(t) = int_0^t exp(-(t-tau)/T) g'(tau) dtau for the 1-cosine gust (closed form).

    t: array of times (nt,), T: array of time constants (nq,). Returns (nt, nq)."""
    t = np.asarray(t, float)[:, None]; a = 1.0 / np.asarray(T, float)[None, :]
    w = 2 * np.pi / tg; amp = np.pi / tg
    def inside(tt):
        return amp * (a * np.sin(w * tt) - w * np.cos(w * tt) + w * np.exp(-a * tt)) / (a**2 + w**2)
    tc = np.minimum(t, tg)
    z = inside(tc)
    return np.where(t <= tg, z, z * np.exp(-a * (t - tg)))


def gust_response_aero(s, tg_over_T1, k_red=K_RED, steps_per_T1=STEPS_PER_T1, after=2.5):
    """Gust response with Kussner lift build-up at every spanwise quadrature point.

    Lift per span: q0 c(x)/c_r [ g(t) - sum_i A_i z_i(x,t) ], with time constants
    T_i(x) = (c(x)/c_r) * (c_r / 2V) / b_i and c_r/(2V) = k_red / omega1.
    k_red = 0 recovers the quasi-steady lift q0 c(x)/c_r g(t)."""
    tg = tg_over_T1 * s.T1; dt = s.T1 / steps_per_T1
    nsteps = int(round((tg + after * s.T1) / dt))
    t = np.arange(nsteps + 1) * dt
    g = one_minus_cosine(tg)(t)
    S = np.repeat(g[:, None], len(s.xq), axis=1)
    if k_red > 0:
        lam_c = s.q_shape(s.xq)                     # c(x)/c_r at the quadrature points
        tau0 = k_red / s.omega[0]
        for A, b in zip(KUSSNER_A, KUSSNER_B):
            S -= A * kussner_lag(t, tg, tau0 * lam_c / b)
    F = (s.P_full @ S.T).T                         # (nsteps+1, N_full)
    z0 = np.zeros(s.K.shape[0])
    tt, U, V, Mr = trapezoid(s, z0, z0, None, nsteps * dt, dt, root_moment=True,
                             load_full=lambda k: F[k])
    return dict(t=tt, U=U, V=V, Mroot=Mr, tg=tg, dt=dt,
                daf_root=np.max(np.abs(Mr)) / s.M_root_static,
                daf_tip=np.max(np.abs(U[:, -2])) / s.tip_static)
