"""Tour of the live API on a Si3N4 strip: mesh, dofs, FEM matrices, modes and fields from Python.

Cross-checks the solver against SciPy: the assembled blocks of T(beta) = K0 + beta K1 + beta^2 K2 -
k0^2 M are exported as scipy.sparse matrices; at the solver's beta, scipy.sparse.linalg.eigs on
the free dofs gives back k0 (the fixed-beta generalised problem).

    python fem_data_tour.py            # writes tour_*.png next to this script
"""

import os

import numpy as np
import scipy.sparse.linalg as sla

from capivarax.builder import Model, rect

HERE = os.path.dirname(os.path.abspath(__file__))


def build(width=1.6, height=0.8):
    m = Model("Si3N4 strip 1.6 x 0.8 in oxide")
    m.domain(rect(5.0, 4.0), "SiO2")
    m.add("core", rect(width, height), "Si3N4", mesh_size=0.06)
    m.mesh(size=0.3)
    m.set(wavelength=1.55, solver={"num_modes": 4, "element": {"family": "N1curl", "degree": 2}})
    return m


if __name__ == "__main__":
    sim = build().optical()                         # meshes once; nothing written to disk
    print(sim)
    print(sim.mesh.summary()["regions"])            # triangles and element sizes per region
    print(sim.dofs.counts())                         # e_t (Nedelec) / e_z (Lagrange) / constrained

    modes = sim.solve(1.55)
    for md in modes:
        p = md.properties
        print(f"{md}  A_eff = {p['effective_area_um2']:.4f} um^2  n_g = {p['group_index']:.4f}  "
              f"TE fraction = {p['te_fraction']:.3f}  core power = {p['power_fraction']['core']:.3f}")

    A = sim.matrices(1.55)                           # K0, K1, K2, M (scipy CSR), PEC rows decoupled
    print(A)
    print("residual of mode 0 with the exported matrices:", A.residual(modes[0]))
    R = A.reduced()                                  # free dofs only
    beta = modes[0].beta.real
    k0 = 2 * np.pi / 1.55
    lam, vec = sla.eigs(R.stiffness(beta), k=3, M=R.M, sigma=k0**2)
    k = int(np.argmin(abs(lam - k0**2)))
    print(f"scipy fixed-beta eigenvalue: k0 = {np.sqrt(lam[k]).real:.10f}  (solver: {k0:.10f})")

    sim.mesh.plot(path=os.path.join(HERE, "tour_mesh.png"))
    sim.dofs.plot(mesh=sim.mesh, path=os.path.join(HERE, "tour_dofs.png"))
    A.spy("K0", path=os.path.join(HERE, "tour_spy_K0.png"))
    modes[0].plot("|E|", path=os.path.join(HERE, "tour_mode0_E.png"))
    modes[0].plot("Sz", path=os.path.join(HERE, "tour_mode0_Sz.png"))
    f = modes[0].field()                              # FEMField: eval, integrate on the FEM triangles
    print("E at the centre:", {c: complex(v[0]) for c, v in f.eval(["Ex", "Ey", "Ez"], [0.0], [0.0]).items()})
