"""Command line: ``brillouinx run input.yaml``, ``brillouinx materials``, ``brillouinx orient``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brillouinx")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="solve the modes described by a YAML/JSON input")
    r.add_argument("input")
    r.add_argument("--no-write", action="store_true")
    m = sub.add_parser("materials", help="list materials, or show one at a wavelength")
    m.add_argument("name", nargs="?")
    m.add_argument("--library", action="append", default=None, help="builtin, numbat, a YAML/JSON file, or a NumBAT material_data dir")
    m.add_argument("--wavelength", type=float, default=1.55)
    m.add_argument("--orientation", default=None, help="named orientation or JSON spec")
    m.add_argument("--export-numbat", default=None, metavar="FILE.json",
                   help="write the material in NumBAT's JSON format (index at --wavelength)")
    parser_orient = sub.add_parser("orient", help="print the rotation matrix for an orientation spec (JSON)")
    parser_orient.add_argument("spec")
    args = p.parse_args(argv)

    if args.cmd == "run":
        from .runner import run

        res = run(args.input, write=not args.no_write, verbose=True)
        for s in res["solves"]:
            key = f"wl={s['wavelength_um']}" if "wavelength_um" in s else f"beta={s['beta_per_um']}"
            for md in s["modes"]:
                print(f"{key} mode {md['index']}: neff={md['neff'][0]:.8f}{md['neff'][1]:+.2e}j"
                      f"  ng={md.get('group_index', float('nan')):.5f}  TE-frac={md['te_fraction']:.3f}")
        return 0
    if args.cmd == "materials":
        from .materials import load_library

        lib = load_library(args.library or ["builtin"])
        if not args.name:
            print("\n".join(lib.names()))
            return 0
        mat = lib[args.name]
        if args.export_numbat:
            from .materials.importers import material_to_numbat

            with open(args.export_numbat, "w", encoding="utf-8") as fh:
                json.dump(material_to_numbat(mat, args.wavelength), fh, indent=1)
            print(f"wrote {args.export_numbat}")
            return 0
        spec = args.orientation
        if spec and spec.strip().startswith(("{", "[")):
            spec = json.loads(spec)
        np.set_printoptions(precision=6, suppress=True)
        print(f"{mat.name}: {mat.description}")
        print("eps (crystal frame):\n", mat.eps_crystal(args.wavelength))
        print("R:\n", mat.rotation(spec))
        print("eps (lab frame):\n", mat.eps_lab(args.wavelength, spec))
        if mat.orientations:
            print("named orientations:", ", ".join(mat.orientations))
        return 0
    if args.cmd == "orient":
        from .rotations import orientation_matrix

        np.set_printoptions(precision=8, suppress=True)
        print(orientation_matrix(json.loads(args.spec)))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
