# AE 370 Group Project 2 — Gust response of a tapered wing spar

How hard does a 1-cosine certification gust hit a flexible, tapered wing? We solve the damped
Euler–Bernoulli cantilever IBVP

    m(x) w_tt + D[w_t] + (EI(x) w_xx)_xx = q(x) g(t),   clamped root, free tip,

with the method of lines: cubic Hermite finite elements in space (AE 370 Lecture 19) and the
trapezoid rule in time (chosen from the semi-discrete eigenvalues, Lectures 12, 13, and 21).
An extension adds unsteady (Küssner) gust lift and strip-theory aerodynamic damping.
The time integrator is written from scratch; only a sparse LU factorization is used from SciPy.

## Layout

| Path | What it does |
|---|---|
| `src/spar.py` | Hermite FEM assembly (K, M, f), Rayleigh damping, root-reaction bending moment |
| `src/timestep.py` | Trapezoid integrator (used for all results); RK4 and BDF2 (comparison only) |
| `src/study.py` | Spar family (EI ~ c^3, m, q ~ c), gust runs, single-mode model, Küssner lift and aero damping, study settings |
| `scripts/01_verification.py` | Exact frequencies, exact free vibration, Lecture 19 static limit, convergence |
| `scripts/02_stability.py` | Eigenvalues vs. stability regions, energy behaviour of trapezoid/BDF2/RK4 |
| `scripts/03_resolution.py` | Choice of mesh (n = 32) and time step (dt = T1/800) |
| `scripts/04_gust_study.py` | Results: DAF vs gust duration and taper, spanwise envelope, histories |
| `scripts/05_unsteady_aero.py` | Extension: Küssner gust lift + aerodynamic damping, its checks and results |
| `figures/`, `results/` | Generated figures and the numbers behind them (JSON/CSV) |

## Running

```bash
python -m pip install -r requirements.txt
cd scripts
python 01_verification.py
python 02_stability.py
python 03_resolution.py
python 04_gust_study.py     # about 5 minutes
python 05_unsteady_aero.py  # about 3 minutes
```
