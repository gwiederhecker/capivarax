"""Kerr coupling rates of a microring comb beyond the single g0 of the Lugiato-Lefever equation.

Si3N4 ring waveguide (1.6 x 0.8 um, SiO2 clad, R = 100 um as a straight guide), pump at 1.55 um.
For signal/idler pairs symmetric in frequency about the pump, the exact four-mode couplings
(degenerate FWM p + p -> s + i, and XPM of the pump on the signal) are compared with the rank-1
rule g0 w_mu w_nu w_eta w_rho that the resonator block of a dispersion run reports (docs/dispersion.md).

    python kerr_coupling.py
"""


import numpy as np

from capivarax.builder import Model, rect

C_UM_THZ = 299.792458  # c in um THz

m = Model("Si3N4 ring waveguide")
m.domain(rect(6.0, 5.0), "SiO2")
m.add("core", rect(1.6, 0.8), "Si3N4", mesh_size=0.06)
m.mesh(size=0.3)
m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
sim = m.optical()


def quasi_te(wl):
    """Fundamental quasi-TE mode at one wavelength."""
    modes = [md for md in sim.solve(wl, 4) if md.properties["te_fraction"] > 0.5]
    return max(modes, key=lambda md: md.neff.real)


f_p = C_UM_THZ / 1.55
offsets = [0.05, 0.10, 0.15, 0.20]  # (f_s - f_p) / f_p
wls = [1.55] + [C_UM_THZ / (f_p * (1 + x)) for x in offsets] + [C_UM_THZ / (f_p * (1 - x)) for x in offsets]
modes = [quasi_te(wl) for wl in wls]
n = len(offsets)
fwm = [(1 + k, 0, 0, 1 + n + k) for k in range(n)]  # a_s <- a_p a_p a_i*
xpm = [(1 + k, 1 + k, 0, 0) for k in range(n)]      # a_s <- a_s |a_p|^2
r = sim.kerr_overlaps(modes, [(0, 0, 0, 0)] + fwm + xpm, reference=0, radius_um=100.0)
g0 = float(r["g_over_2pi_Hz"][0].real)
g, rank1 = np.abs(r["g_over_2pi_Hz"][1:]) / g0, r["g_rank1_over_2pi_Hz"][1:] / g0

print(f"g0/2pi = {g0:.4g} Hz (pump 1.55 um, R = 100 um)")
print(" signal  idler   FWM exact  FWM rank-1   XPM exact  XPM rank-1   (units of g0)")
for k in range(n):
    s, i = wls[1 + k], wls[1 + n + k]
    print(f"{s:6.3f} {i:6.3f}   {g[k]:9.4f}  {rank1[k]:9.4f}   {g[n + k]:9.4f}  {rank1[n + k]:9.4f}")
print(f"largest rank-1 error: {np.max(np.abs(r['rank1_error'])):.2%}")
