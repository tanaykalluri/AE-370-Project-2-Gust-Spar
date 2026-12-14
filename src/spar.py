"""Semi-discrete model of a vibrating, tapered cantilever wing spar.

    m(x) w_tt + c_damp[w] + (EI(x) w_xx)_xx = q(x, t),   0 < x < 1
    w(0,t) = w_x(0,t) = 0            (clamped root, essential)
    EI w_xx(1,t) = (EI w_xx)_x(1,t) = 0   (free tip, natural)

Space: cubic Hermite finite elements (AE 370 Lecture 19), giving the
second-order system  M U'' + C U' + K U = F(t)  for U = (w_1, th_1, ..., w_n, th_n).
Everything is nondimensional: span L = 1, root stiffness EI_r = 1, root mass m_r = 1.
"""
import numpy as np
import scipy.sparse as sp

# 4-point Gauss-Legendre rule on [0, 1]: exact for polynomials of degree 7,
# enough for EI(x) or m(x) up to cubic times the Hermite products.
_GP, _GW = np.polynomial.legendre.leggauss(4)
GP = 0.5 * (_GP + 1.0)
GW = 0.5 * _GW


def hermite(t, dx):
    """The four cubic Hermite shape functions on one element (t in [0, 1])."""
    return np.array([1 - 3 * t**2 + 2 * t**3,
                     dx * (t - 2 * t**2 + t**3),
                     3 * t**2 - 2 * t**3,
                     dx * (-t**2 + t**3)])


def hermite_xx(t, dx):
    """Second x-derivatives of the Hermite functions."""
    return np.array([(-6 + 12 * t) / dx**2,
                     (-4 + 6 * t) / dx,
                     (6 - 12 * t) / dx**2,
                     (-2 + 6 * t) / dx])


class Spar:
    """Assembled FEM matrices for a cantilever with n Hermite elements."""

    def __init__(self, n, EI, m, q_shape=lambda x: np.ones_like(x)):
        self.n = n
        self.dx = dx = 1.0 / n
        self.x = np.linspace(0.0, 1.0, n + 1)
        self.EI, self.m, self.q_shape = EI, m, q_shape
        N = 2 * (n + 1)
        rows, cols, kv, mv = [], [], [], []
        f = np.zeros(N)
        # P maps lift-shape samples at the quadrature points to the full load vector:
        # F_full = P @ s, with s_j the time factor of the lift at point x_j (s = g for quasi-steady lift)
        nq = n * len(GP); Prow, Pcol, Pval = [], [], []; xq_all = np.empty(nq)

        for e in range(n):
            a = self.x[e]
            dofs = np.arange(2 * e, 2 * e + 4)
            Ke = np.zeros((4, 4)); Me = np.zeros((4, 4)); fe = np.zeros(4)
            for iq, (t, wq) in enumerate(zip(GP, GW)):
                xq = a + t * dx
                H = hermite(t, dx); H2 = hermite_xx(t, dx)
                Ke += wq * dx * EI(xq) * np.outer(H2, H2)
                Me += wq * dx * m(xq) * np.outer(H, H)
                fe += wq * dx * q_shape(xq) * H
                j = e * len(GP) + iq; xq_all[j] = xq
                Prow += list(dofs); Pcol += [j] * 4; Pval += list(wq * dx * q_shape(xq) * H)
            rows.append(np.repeat(dofs, 4)); cols.append(np.tile(dofs, 4))
            kv.append(Ke.ravel()); mv.append(Me.ravel())
            f[dofs] += fe
        r = np.concatenate(rows); c = np.concatenate(cols)
        # full matrices (root DOFs included) are kept to recover root reactions
        self.K_full = sp.csr_matrix((np.concatenate(kv), (r, c)), shape=(N, N))
        self.M_full = sp.csr_matrix((np.concatenate(mv), (r, c)), shape=(N, N))
        self.f_full = f
        self.P_full = sp.csr_matrix((Pval, (Prow, Pcol)), shape=(N, nq))
        self.xq = xq_all
        self.C_full = sp.csr_matrix((N, N))
        free = np.arange(2, N)                     # w_0 = th_0 = 0 removed
        self.free = free
        self.K = self.K_full[free][:, free].tocsc()
        self.M = self.M_full[free][:, free].tocsc()
        self.f = f[free]                           # load vector for q = q_shape(x)
        self.C = sp.csc_matrix(self.K.shape)       # undamped unless set
        self.rayleigh = (0.0, 0.0)

    # ---------------------------------------------------------------
    def eig(self, k=None):
        """Natural frequencies omega (ascending) and mass-normalized modes."""
        from scipy.linalg import eigh
        lam, V = eigh(self.K.toarray(), self.M.toarray())
        om = np.sqrt(lam)
        if k is not None:
            om, V = om[:k], V[:, :k]
        return om, V

    def set_rayleigh_damping(self, zeta, modes=(1, 2)):
        """C = a M + b K with damping ratio zeta in the two given modes."""
        om, _ = self.eig()
        wi, wj = om[modes[0] - 1], om[modes[1] - 1]
        A = 0.5 * np.array([[1 / wi, wi], [1 / wj, wj]])
        a, b = np.linalg.solve(A, [zeta, zeta])
        self.rayleigh = (a, b)
        self.C_full = (a * self.M_full + b * self.K_full).tocsr()
        self._update_C()
        return a, b

    def add_aero_damping(self, kappa, c_shape):
        """Quasi-steady aerodynamic damping: lift -kappa * c_shape(x) * w_t per unit span.

        Adds C_aero_ij = kappa * int c_shape N_i N_j dx (an external, distributed damping).
        """
        Ca = kappa * self.aero_matrix_full(c_shape)
        self.C_full = (self.C_full + Ca).tocsr()
        self.kappa_aero = kappa
        self._update_C()

    def aero_matrix_full(self, c_shape):
        """int c_shape(x) N_i N_j dx over the span (full DOF set)."""
        N = self.K_full.shape[0]
        rows, cols, vals = [], [], []
        for e in range(self.n):
            dofs = np.arange(2 * e, 2 * e + 4); Ce = np.zeros((4, 4))
            for t, wq in zip(GP, GW):
                xq = self.x[e] + t * self.dx; H = hermite(t, self.dx)
                Ce += wq * self.dx * c_shape(xq) * np.outer(H, H)
            rows.append(np.repeat(dofs, 4)); cols.append(np.tile(dofs, 4)); vals.append(Ce.ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))

    def _update_C(self):
        f = self.free
        self.C = self.C_full[f][:, f].tocsc()

    def nodal_from_function(self, w, wx):
        """Hermite interpolant DOFs (free part) of a function with slope wx."""
        U = np.empty(2 * (self.n + 1))
        U[0::2] = w(self.x); U[1::2] = wx(self.x)
        return U[self.free]

    def full(self, U):
        out = np.zeros(2 * (self.n + 1)); out[self.free] = U
        return out

    def root_moment(self, U, V, A, load, F_row=None):
        """Root bending moment from the clamped-rotation reaction.

        The reaction is the residual of the theta_0 row of the *full* system,
        R = K u + C v + M a - F. It equals minus the moment the root must supply;
        with this sign convention an upward load gives a positive moment.
        F_row overrides load * f_full[theta_0] when the load is not g(t) * f.
        """
        u, v, acc = self.full(U), self.full(V), self.full(A)
        row = 1  # theta_0
        F = load * self.f_full[row] if F_row is None else F_row
        R = self.K_full[row] @ u + self.C_full[row] @ v + self.M_full[row] @ acc - F
        return -float(np.squeeze(R))

    def moment_field(self, U, npts=4):
        """Bending moment EI w'' at npts points per element (O(dx^2) accurate)."""
        u = self.full(U)
        xs, Ms = [], []
        for e in range(self.n):
            ue = u[2 * e:2 * e + 4]
            for t in np.linspace(0, 1, npts):
                xq = self.x[e] + t * self.dx
                xs.append(xq); Ms.append(self.EI(xq) * hermite_xx(t, self.dx) @ ue)
        return np.array(xs), np.array(Ms)

    def tip(self, U):
        return U[-2]

    def energy(self, U, V):
        return 0.5 * V @ (self.M @ V) + 0.5 * U @ (self.K @ U)


def taper(lam, p):
    """c(x)^p for a linear chord taper c(x) = 1 - (1 - lam) x."""
    return lambda x: (1.0 - (1.0 - lam) * np.asarray(x)) ** p


def one_minus_cosine(tg):
    """1-cosine gust time history (peak 1 at t = tg/2, zero after tg)."""
    def g(t):
        t = np.asarray(t, dtype=float)
        return np.where((t >= 0) & (t <= tg), 0.5 * (1 - np.cos(2 * np.pi * t / tg)), 0.0)
    return g
