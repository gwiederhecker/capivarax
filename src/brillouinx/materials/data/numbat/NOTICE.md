# NumBAT material data

The `*.json` files in this directory are copied unmodified from NumBAT
(https://github.com/michaeljsteel/NumBAT, directory `backend/material_data`,
commit c8c987180248d78dfdc3a94f55a7f337a2abcb01, 1 Dec 2026).

NumBAT is Copyright (C) 2017-2025 Michael Steel, Bjorn Sturmberg, Kokou Dossou
and contributors, and is distributed under the GNU General Public License
(source headers: version 3 or, at your option, any later version; the full
licence text is in `LICENSE-NumBAT-GPL-3.0.txt`). Each file names the authors
and the publication its values come from (`author`, `date`, `doi`).

brillouinx loads these files with `materials: {library: [builtin, numbat]}`.
Each file holds a single, non-dispersive optical index valid near the
wavelength it was written for.

Please cite NumBAT and the original data sources when you use these values.
To contribute a material upstream, export it with
`brillouinx materials NAME --export-numbat NAME.json --wavelength WL` and open a
pull request against NumBAT.
