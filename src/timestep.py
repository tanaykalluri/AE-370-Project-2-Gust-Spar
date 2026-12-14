"""Time steppers for the semi-discrete spar, written from scratch.

The second-order system M U'' + C U' + K U = g(t) f is written in first-order
form z = (U, V), z' = f(z, t), and advanced with

  * trapezoid (the method used in the study; = Newmark average acceleration),
  * BDF2 and classical RK4 (used only to justify the choice of method).

Only sparse LU factorizations (scipy.sparse.linalg.splu) are called from SciPy,
to solve the linear system each implicit step produces.
"""
import numpy as np
from scipy.sparse.linalg import splu


def _accel(sp_, U, V, load, lu_M):
    return lu_M.solve(load * sp_.f - sp_.C @ V - sp_.K @ U)


def trapezoid(spar, U0, V0, g, tf, dt, save_every=1, root_moment=False, load_full=None):
    """Trapezoid rule on z' = f(z,t). Returns times, U, V (and root moment).

    The load is g(t) * f by default; load_full(k) instead returns the full-length
    load vector (root DOFs included) at step k, for loads that are not g(t) * f.

    U^{k+1} = U^k + dt/2 (V^k + V^{k+1})
    M (V^{k+1} - V^k) = dt/2 [ (g^k + g^{k+1}) f - C (V^k + V^{k+1}) - K (U^k + U^{k+1}) ]
    Eliminating U^{k+1}:
    (M + dt/2 C + dt^2/4 K) V^{k+1} = (M - dt/2 C - dt^2/4 K) V^k - dt K U^k + dt/2 (g^k + g^{k+1}) f
    """
    M, C, K, f = spar.M, spar.C, spar.K, spar.f
    nsteps = int(round(tf / dt))
    S = (M + 0.5 * dt * C + 0.25 * dt**2 * K).tocsc()
    B = (M - 0.5 * dt * C - 0.25 * dt**2 * K).tocsc()
    lu = splu(S)                                  # factor once, reuse each step
    lu_M = splu(M) if root_moment else None
    free = spar.free
    if load_full is None:
        Ffull = lambda k: g(k * dt) * spar.f_full
    else:
        Ffull = load_full
    def moment(U, V, Fk):
        A = lu_M.solve(Fk[free] - spar.C @ V - spar.K @ U)
        return spar.root_moment(U, V, A, 0.0, F_row=Fk[1])
    U, V = U0.copy(), V0.copy()
    Fk = Ffull(0)
    ts, Us, Vs, Mr = [0.0], [U.copy()], [V.copy()], []
    if root_moment:
        Mr.append(moment(U, V, Fk))
    for k in range(nsteps):
        Fk1 = Ffull(k + 1)
        Vn = lu.solve(B @ V - dt * (K @ U) + 0.5 * dt * (Fk[free] + Fk1[free]))
        U = U + 0.5 * dt * (V + Vn)
        V = Vn; Fk = Fk1
        if (k + 1) % save_every == 0 or k + 1 == nsteps:
            ts.append((k + 1) * dt); Us.append(U.copy()); Vs.append(V.copy())
            if root_moment:
                Mr.append(moment(U, V, Fk1))
    out = (np.array(ts), np.array(Us), np.array(Vs))
    return out + (np.array(Mr),) if root_moment else out


def rk4(spar, U0, V0, g, tf, dt, save_every=1):
    """Classical RK4 on z' = f(z,t); needs M^{-1} at every stage."""
    lu_M = splu(spar.M)
    def F(t, U, V):
        return V, _accel(spar, U, V, g(t), lu_M)
    nsteps = int(round(tf / dt)); U, V = U0.copy(), V0.copy()
    ts, Us, Vs = [0.0], [U.copy()], [V.copy()]
    for k in range(nsteps):
        t = k * dt
        a1, b1 = F(t, U, V)
        a2, b2 = F(t + dt / 2, U + dt / 2 * a1, V + dt / 2 * b1)
        a3, b3 = F(t + dt / 2, U + dt / 2 * a2, V + dt / 2 * b2)
        a4, b4 = F(t + dt, U + dt * a3, V + dt * b3)
        U = U + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        V = V + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        if (k + 1) % save_every == 0 or k + 1 == nsteps:
            ts.append((k + 1) * dt); Us.append(U.copy()); Vs.append(V.copy())
            if not np.all(np.isfinite(U)) or np.max(np.abs(U)) > 1e8:
                break
    return np.array(ts), np.array(Us), np.array(Vs)


def bdf2(spar, U0, V0, g, tf, dt, save_every=1):
    """BDF2 on z' = f(z,t), started with one backward Euler step.

    3 z^{k+1} - 4 z^k + z^{k-1} = 2 dt f(z^{k+1}); with z = (U, V):
      3U^{k+1} - 4U^k + U^{k-1} = 2dt V^{k+1}
      M(3V^{k+1} - 4V^k + V^{k-1}) = 2dt (g f - C V^{k+1} - K U^{k+1})
    """
    M, C, K, f = spar.M, spar.C, spar.K, spar.f
    nsteps = int(round(tf / dt)); U, V = U0.copy(), V0.copy()
    ts, Us, Vs = [0.0], [U.copy()], [V.copy()]
    # backward Euler start: U1 = U0 + dt V1;  M(V1 - V0) = dt (g f - C V1 - K U1)
    lu1 = splu((M + dt * C + dt**2 * K).tocsc())
    V1 = lu1.solve(M @ V - dt * (K @ U) + dt * g(dt) * f)
    U1 = U + dt * V1
    Up, Vp, U, V = U, V, U1, V1
    ts.append(dt); Us.append(U.copy()); Vs.append(V.copy())
    # U^{k+1} = (4U^k - U^{k-1} + 2dt V^{k+1}) / 3
    S = (3 * M + 2 * dt * C + (4 * dt**2 / 3) * K).tocsc()
    lu = splu(S)
    for k in range(1, nsteps):
        rhs = M @ (4 * V - Vp) + 2 * dt * g((k + 1) * dt) * f - (2 * dt / 3) * (K @ (4 * U - Up))
        Vn = lu.solve(rhs)
        Un = (4 * U - Up + 2 * dt * Vn) / 3
        Up, Vp, U, V = U, V, Un, Vn
        if (k + 1) % save_every == 0 or k + 1 == nsteps:
            ts.append((k + 1) * dt); Us.append(U.copy()); Vs.append(V.copy())
    return np.array(ts), np.array(Us), np.array(Vs)
