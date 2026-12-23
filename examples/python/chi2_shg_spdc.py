"""Second-order processes in the x-cut TFLN ridge of ../tfln_shg.yaml from Python: SHG couplings and their
d_iJ contributions, an integrand map, and SPDC from a 0.775 um pump, all on one mesh.

    python chi2_shg_spdc.py
"""

from capivarax import api
from capivarax.builder import Model, rect, ridge
from capivarax.plotting import plot_field


def build(film=0.6, etch=0.4, top_width=1.2, sidewall_deg=60.0, orientation="x-cut-y-prop"):
    m = Model("x-cut TFLN ridge SHG")
    m.domain(rect(7.0, 4.6, center=(0, 0.3)), "Air")
    m.layer("box", -2.0, 0.0, "SiO2")
    m.layer("slab", 0.0, film - etch, "LiNbO3", orientation=orientation, mesh_size=0.08)
    m.add("ridge", ridge(top_width, etch, sidewall_deg, base_y=film - etch), "LiNbO3",
          orientation=orientation, mesh_size=0.08)
    m.mesh(size=0.3)
    m.set(physics="chi2", wavelength=1.55, solver={"num_modes": 6}, chi2={"process": "shg"})
    return m


def report(name, c):
    print(f"{name}: modes {c['modes']}, kappa = {c['kappa_per_sqrtW_cm']:.3f} 1/(sqrt(W) cm), "
          f"eta = {c['eta_qpm_percent_per_W_cm2']:.0f} %/(W cm^2) at a {c['qpm_period_um']:.3f} um period")
    for d, v in sorted(c["crystal_components"].items(), key=lambda kv: -abs(kv[1]))[:4]:
        print(f"    {d}: {v.real:+.4f}")


if __name__ == "__main__":
    sim = api.chi2(build())
    shg = sim.run("shg", 1.55, num_modes=6, length_mm=10)
    best = next(c for c in shg["couplings"] if c["modes"][0] == c["modes"][1])  # one pump mode
    report("SHG 1.55 um", best)

    m1, m2, m3 = (modes[i] for modes, i in zip(shg["modes"], best["modes"]))
    maps = sim.maps(m1, m2, m3)  # FEMField: total, f_d11 ... (crystal axes), fl_d11 ... (lab axes)
    print("integral of the d33 map:", maps.integrate("f_d33").real)
    plot_field(maps, "f_d33", part="real", path="chi2_integrand_d33.png")

    spdc = sim.run("spdc", 0.775, signal=1.5, num_modes=6, length_mm=10)  # idler from energy conservation
    report("SPDC 0.775 um -> 1.5 um + idler", spdc["couplings"][0])
