"""Backward SBS in a 1 um silica rod from Python: optical modes, phase-matched acoustic modes,
per-mode couplings, the gain spectrum and the integrand maps of the strongest mode.

Same physics as `capivarax run ../silica_rod_brillouin.yaml`, but every object stays in memory.

    python brillouin_api.py
"""

import os

import numpy as np

from capivarax.builder import Model

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    m = Model.from_yaml(os.path.join(HERE, "..", "silica_rod_brillouin.yaml"))
    b = m.brillouin()
    r = b.run(num_acoustic=60)
    print(f"pump n_eff = {r['pump'].neff.real:.6f}, q = {r['q']:.5f} 1/um")
    rows = sorted(zip(r["acoustic"], r["couplings"]), key=lambda t: -t[1]["gain_peak_per_W_per_m"])
    for a, c in rows[:5]:
        print(f"{a.frequency_GHz:9.5f} GHz  {a.family:4s}  G = {c['gain_peak_per_W_per_m']:.4g} 1/(W m)  "
              f"PE {c['overlap_N_per_W_per_m']['photoelastic'][0]:+.3e}  "
              f"MB {c['overlap_N_per_W_per_m']['moving_boundary'][0]:+.3e} N/(W m)")
    best = rows[0][0]
    f = np.linspace(best.frequency_GHz - 0.1, best.frequency_GHz + 0.1, 2001)
    G = b.spectrum(f, r["couplings"])
    print(f"peak gain {G.max():.4g} 1/(W m)")
    best.plot("|u|", path=os.path.join(HERE, "sbs_best_u.png"))
    maps = b.maps(r["pump"], r["stokes"], best)
    from capivarax.plotting import plot_field

    plot_field(maps, "f_pe_xx", part="real", path=os.path.join(HERE, "sbs_best_f_pe_xx.png"))
