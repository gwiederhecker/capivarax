### Silica rod in vacuum, diameter 1.0 um: FEM vs Pochhammer-Chree

SiO2_2013_Laude (NumBAT): c11 = 78 GPa, c12 = 16 GPa, c44 = 31 GPa, rho = 2203 kg/m^3; c_L = 5950.3 m/s, c_T = 3751.2 m/s, sqrt(E/rho) = 5738.8 m/s.

#### 1. Dispersion, q = 0.25 ... 12.0 /um (48 points), all modes below 10.0 GHz

P2 Lagrange, h = 0.05 um, quadratic geometry, 4722 dofs; 2139 FEM eigenpairs in 245.5 s.

| family | azimuthal order | FEM modes matched | max rel. error f | median rel. error f | max abs(v_g error) / c_T |
|---|---|---|---|---|---|
| L | 0 | 169 | 8.19e-05 | 6.86e-06 | 1.65e-04 |
| T | 0 | 96 | 2.87e-05 | 6.07e-06 | 1.11e-05 |
| F | 1 | 518 | 8.02e-05 | 4.84e-06 | 3.86e-04 |
| n2 | 2 | 406 | 1.22e-04 | 1.03e-05 | 1.99e-04 |
| n3 | 3 | 312 | 1.45e-04 | 1.90e-05 | 2.02e-04 |
| n4 | 4 | 238 | 7.15e-05 | 4.18e-05 | 1.58e-04 |
| n5 | 5 | 176 | 1.15e-04 | 8.85e-05 | 2.05e-04 |
| n6 | 6 | 150 | 2.37e-04 | 1.93e-04 | 2.59e-04 |
| n7 | 7 | 74 | 4.25e-04 | 3.86e-04 | 1.19e-04 |

Worst case per family (q, f_FEM, f_exact, azimuthal order): F q=0.25 8.10472/8.10407 n=1.000; T q=0.25 6.13420/6.13402 n=0.014; L q=0.25 8.37833/8.37765 n=0.025; n2 q=6.0 9.95519/9.95398 n=2.001; n3 q=0.25 9.57239/9.57100 n=3.001; n4 q=5.75 9.93229/9.93158 n=4.000; n5 q=0.25 6.76650/6.76572 n=5.000; n6 q=0.25 7.92856/7.92668 n=6.001; n7 q=0.25 9.06975/9.06590 n=7.001

Unclassified FEM modes (azimuthal order not an integer): 0. Exact roots below 10.0 GHz without a FEM partner (rel. 1e-3; both members of each n >= 1 pair): 0.

Long-wave limits at q = 0.25 /um: L(0,1) phase velocity 5738.1 m/s (thin rod sqrt(E/rho) = 5738.8); F(1,1) 0.01417 GHz vs Euler-Bernoulli 0.01427 GHz (Euler-Bernoulli omits rotary inertia and shear, an O((q a)^2) correction at q a = 0.125; the exact root agrees with the FEM).

#### 2. Mesh size and element degree (first 8 distinct modes; max rel. error over them)

| q (1/um) | degree | h (um) | dofs | max rel. error | time (s) |
|---|---|---|---|---|---|
| 4.0 | 1 | 0.1 | 360 | 2.65e-02 | 0.6 |
| 4.0 | 1 | 0.05 | 1230 | 7.44e-03 | 0.7 |
| 4.0 | 1 | 0.025 | 4608 | 1.94e-03 | 1.2 |
| 4.0 | 2 | 0.1 | 1335 | 1.46e-04 | 0.7 |
| 4.0 | 2 | 0.05 | 4722 | 1.02e-05 | 1.1 |
| 4.0 | 2 | 0.025 | 18045 | 6.48e-07 | 2.8 |
| 4.0 | 3 | 0.1 | 2928 | 1.55e-06 | 0.8 |
| 4.0 | 3 | 0.05 | 10479 | 9.25e-08 | 1.7 |
| 4.0 | 3 | 0.025 | 40314 | 5.62e-09 | 6.1 |
| 11.0 | 1 | 0.1 | 360 | 2.20e-02 | 0.5 |
| 11.0 | 1 | 0.05 | 1230 | 1.05e-02 | 0.6 |
| 11.0 | 1 | 0.025 | 4608 | 2.81e-03 | 1.1 |
| 11.0 | 2 | 0.1 | 1335 | 6.70e-04 | 0.6 |
| 11.0 | 2 | 0.05 | 4722 | 4.82e-05 | 1.1 |
| 11.0 | 2 | 0.025 | 18045 | 3.13e-06 | 2.6 |
| 11.0 | 3 | 0.1 | 2928 | 3.84e-06 | 0.8 |
| 11.0 | 3 | 0.05 | 10479 | 9.90e-08 | 1.7 |
| 11.0 | 3 | 0.025 | 40314 | 3.60e-09 | 6.5 |

Geometry is quadratic (gmsh order 2) throughout. The torsional T(0,1) branch, u_theta = r, is exactly representable, so its error is at round-off level.
