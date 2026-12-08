# Twisted guides: validation (capivarax, helicoidal coordinates)

Produced by `python validation/twisted_fibre.py`. beta is the twisted-frame (helical Bloch) propagation constant; alpha > 0 turns the cross-section counter-clockwise as z grows.

## 1. Centred step-index fibre: beta = beta_0 + j alpha (exact)

Core n = 2.0, radius 0.5 um, cladding n = 1.45 (PEC circle r = 2.5 um), lambda = 1.55 um, V = 2.79; P2 geometry, N1curl degree 2. beta_0 from the untwisted solve on the same mesh.

| alpha (rad/um) | period (um) | mode | j = round(<J_z>) | <J_z> | beta - beta_0 (1/um) | j alpha | error / alpha |
|---|---|---|---|---|---|---|---|
| 0.02 | 314.2 | HE11 | +1 | +1.0001 | +0.0200007 | +0.020 | 3.7e-05 |
| 0.02 | 314.2 | HE11 | -1 | -1.0001 | -0.0200007 | -0.020 | 3.6e-05 |
| 0.02 | 314.2 | TM01 | +0 | -0.0000 | +0.0000001 | +0.000 | 3.1e-06 |
| 0.02 | 314.2 | TE01 | +0 | -0.0001 | +0.0000001 | +0.000 | 3.7e-06 |
| 0.02 | 314.2 | HE21 | +2 | +1.9929 | +0.0400021 | +0.040 | 1.1e-04 |
| 0.02 | 314.2 | HE21 | -2 | -1.9931 | -0.0400021 | -0.040 | 1.1e-04 |
| 0.05 | 125.7 | HE11 | +1 | +1.0001 | +0.0500019 | +0.050 | 3.8e-05 |
| 0.05 | 125.7 | HE11 | -1 | -1.0002 | -0.0500018 | -0.050 | 3.5e-05 |
| 0.05 | 125.7 | TM01 | +0 | -0.0001 | +0.0000004 | +0.000 | 7.8e-06 |
| 0.05 | 125.7 | TE01 | +0 | -0.0001 | +0.0000005 | +0.000 | 9.4e-06 |
| 0.05 | 125.7 | HE21 | +2 | +1.9928 | +0.1000053 | +0.100 | 1.1e-04 |
| 0.05 | 125.7 | HE21 | -2 | -1.9932 | -0.1000054 | -0.100 | 1.1e-04 |
| 0.1 | 62.8 | HE11 | +1 | +1.0001 | +0.1000039 | +0.100 | 3.9e-05 |
| 0.1 | 62.8 | HE11 | -1 | -1.0002 | -0.1000034 | -0.100 | 3.4e-05 |
| 0.1 | 62.8 | TM01 | +0 | -0.0001 | +0.0000016 | +0.000 | 1.6e-05 |
| 0.1 | 62.8 | HE21 | +2 | +1.9926 | +0.2000105 | +0.200 | 1.0e-04 |
| 0.1 | 62.8 | TE01 | +0 | -0.0003 | +0.0000018 | +0.000 | 1.8e-05 |

Largest relative error: 1.1e-04 (the untwisted degenerate pairs are split by the mesh by 3.6e-05 1/um, which sets this floor).

## 2. Off-axis core on a helix, rho = 4 um

Same core and cladding as part 1, core centre at (rho, 0), PEC circle of radius rho + 2.5 um. beta_ell: straight guide with the elliptical cross-section normal to the helix (rx = 0.5, ry = 0.5 cos psi). Untwisted beta = 7.201481 1/um.

| alpha rho | alpha (rad/um) | beta_mean FEM | sec(psi) beta_ell | rel. diff | shift FEM | shift predicted | split FEM | 2 alpha cos psi | split rel. diff |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.0250 | 7.233926 | 7.233903 | 3.3e-06 | 0.03245 | 0.03242 | 0.049770 | 0.049752 | +3.7e-04 |
| 0.2 | 0.0500 | 7.330256 | 7.330045 | 2.9e-05 | 0.12877 | 0.12856 | 0.098197 | 0.098058 | +1.4e-03 |
| 0.3 | 0.0750 | 7.487553 | 7.486544 | 1.3e-04 | 0.28607 | 0.28506 | 0.144140 | 0.143674 | +3.2e-03 |

Both residuals grow quickly with alpha rho (mean: ~(alpha rho)^3; split: ~(alpha rho)^2), as expected from the helix curvature 1/R = alpha^2 rho / (1 + alpha^2 rho^2) that the ray picture neglects: a bend pushes the mode outwards and raises its index.

## 3. Twisted solid-core PCF (showcase)

Silica (Malitson), hexagonal lattice pitch 2 um, hole diameter 0.8 um (d/pitch = 0.4), 3 rings, PEC at r = 7.4 um, lambda = 1.55 um. Modes kept: >= 50 % of the power within r = 1.2 um.

| period (mm) | alpha (rad/mm) | n_eff (twisted frame) | <J_z> | S3 | n_eff lab = (beta - j alpha)/k0 | lab circ. birefringence n(+) - n(-) |
|---|---|---|---|---|---|---|
| inf | 0.000 | 1.4176947 | +0.000 | +0.000 | 1.4176947 | nan |
| inf | 0.000 | 1.4176945 | -0.000 | -0.000 | 1.4176945 | nan |
| 4.0 | 1.571 | 1.4180809 | +1.000 | +0.993 | 1.4176934 | 1.0e-05 |
| 4.0 | 1.571 | 1.4172957 | -0.976 | -0.986 | 1.4176832 | 1.0e-05 |
| 2.0 | 3.142 | 1.4184703 | +1.003 | +0.993 | 1.4176953 | 1.0e-05 |
| 2.0 | 3.142 | 1.4169102 | -0.995 | -0.992 | 1.4176852 | 1.0e-05 |
| 1.0 | 6.283 | 1.4192519 | +1.008 | +0.993 | 1.4177019 | 1.6e-05 |
| 1.0 | 6.283 | 1.4161354 | -0.995 | -0.993 | 1.4176854 | 1.6e-05 |
| 0.5 | 12.566 | 1.4208203 | +1.013 | +0.993 | 1.4177203 | 3.0e-05 |
| 0.5 | 12.566 | 1.4145908 | -0.988 | -0.993 | 1.4176908 | 3.0e-05 |

In the twisted frame the two core states are circularly polarised (|S3| ~ 0.99) and split by ~2 alpha, as for a rotationally symmetric guide. Back in the lab frame they are degenerate to ~1e-5, which is what an on-axis core should give (Russell et al. 2017: twist-induced circular birefringence of a solid-core PCF is small and linear in alpha). The lab-frame splitting in the last column does NOT go to zero linearly as alpha -> 0, so at this level it is not the intrinsic circular birefringence: the j = -1 state couples weakly to cladding/jacket modes of angular momentum -1 + 6m (allowed by the six-fold symmetry), which twist sweeps past it by (j' - j) alpha. At 8 mm period such a crossing hybridises it completely (core power fraction 0.27/0.37). These crossings are the twist-induced OAM resonances of Wong et al., Science 337, 446 (2012), but here the jacket is bounded by PEC, so the cladding modes are bound artefacts. Quantitative circular birefringence and resonance loss need the PML (built in a separate thread), with the PEC wall replaced by an absorber.

_Total run time 271 s._
