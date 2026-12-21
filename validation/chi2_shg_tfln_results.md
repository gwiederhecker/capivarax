# SHG in published thin-film LiNbO3 waveguides

Script: `chi2_shg_tfln.py` (11 cases, about 20 s with 3 workers).  Quasi-TE fundamental to quasi-TE second harmonic, x-cut
film, light along Y, SiO2 below and air above, first-order QPM with 50 % duty included in the efficiency.  Air cladding is
assumed; the mesh and domain rows show the numerical error, the scans show what the unstated dimensions do.

| | published | computed |
|---|---|---|
| **M. Jankowski et al., Optica 7, 40 (2020)**, 700 nm film, 350 nm etch, 1.85 um top width, SHG of 2.05 um, d33 = 20.5 pm/V; sidewall angle not stated, 45-90 deg scanned | | |
| efficiency, %/(W cm2) | 1100 | 936-1075 |
| effective area, um2 | 1.6 | 1.77-1.57 |
| group-velocity mismatch, fs/mm | 5 | 13.4-0.0 |
| **C. Wang et al., Optica 5, 1438 (2018)**, 600 nm film, 1.44 um top width, SHG of 1.55 um, d33 = 25 pm/V; etch depth not stated, 0.30-0.60 um scanned, 60 deg walls assumed | | |
| efficiency, %/(W cm2) | above 4000 (theory) | 3980-4298 |
| poling period, um | about 4.05-4.2 | 4.17-4.07 |
| group-velocity mismatch, fs/mm | 150 (measured) | 157-120 |
| **J. Zhao et al., Opt. Express 28, 19669 (2020)**, 300 nm film, 50 nm etch, 1.2 um top width, SHG of 1.56 um; d33 = 25 pm/V and 75 deg walls assumed | | |
| poling period, um | 2.80 | 2.774 |
| efficiency, %/(W cm2) | 3757 (measured, 1.14 um wide guide) | 3676 |

A sidewall of 60-75 deg reproduces Jankowski's mismatch and area; the efficiency is then 6-10 % below the published one.
Wang's numbers all fit an etch of 0.30-0.40 um.  These are consistency checks: with one unstated dimension per paper they do
not test the code below the 5-10 % level.  The closed-form checks in `tests/test_chi2.py` do.

## Raw output
```
case                                          eta %/(W cm2)  period um  A_eff um2  GVM fs/mm
Jankowski 2020, sidewall 45 deg                         936      5.243      1.772       13.4
Jankowski 2020, sidewall 60 deg                         989      5.144      1.686        7.1
Jankowski 2020, sidewall 75 deg                        1035      5.056      1.622        2.8
Jankowski 2020, sidewall 90 deg                        1075      4.970      1.571        0.0
Jankowski 2020, 60 deg, mesh / 1.5                      990      5.144      1.686        7.3
Jankowski 2020, 60 deg, 12 x 8 um domain                990      5.144      1.686        7.3
Wang 2018, etch 0.3 um                                 3980      4.168      1.017      157.2
Wang 2018, etch 0.35 um                                4096      4.133      0.990      146.9
Wang 2018, etch 0.4 um                                 4177      4.109      0.972      138.1
Wang 2018, etch 0.6 um                                 4298      4.071      0.947      119.6
Zhao 2020, 1.2 um top width                            3676      2.774      1.466      674.0
```
