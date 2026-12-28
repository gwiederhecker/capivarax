"""Command line: ``capivarax run input.yaml``, ``check``, ``mesh``, ``batch``, ``materials``, ``orient``, ``ui``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="capivarax")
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
    me = sub.add_parser("mesh", help="mesh the geometry of an input and save vertices/triangles/tags (.npz)")
    me.add_argument("input")
    me.add_argument("--out", default="mesh.npz")
    me.add_argument("--msh", default=None, help="also write the gmsh .msh file")
    ck = sub.add_parser("check", help="validate an input without meshing (schema, materials, region overlaps)")
    ck.add_argument("input")
    ck.add_argument("--plot", default=None, metavar="FILE.png", help="also draw the regions (matplotlib)")
    ck.add_argument("--mesh", action="store_true", help="also mesh it with gmsh and print element counts")
    ba = sub.add_parser("batch", help="run every unfinished point of a parameter-sweep directory (sweep.json)")
    ba.add_argument("directory")
    u = sub.add_parser("ui", help="start the browser user interface (needs panel and plotly)")
    u.add_argument("--workspace", "--folder", default=".",
                   help="folder where inputs and runs are read, stored and watched (changeable in the UI)")
    u.add_argument("--no-watch", action="store_true",
                   help="start with folder watching off (new inputs and results then need a manual refresh)")
    u.add_argument("--poll", type=float, default=1.5, metavar="SECONDS", help="how often the folder is checked")
    u.add_argument("--lock-folder", action="store_true",
                   help="do not let the browser change the folder (for a UI served to other machines)")
    u.add_argument("--port", type=int, default=5006)
    u.add_argument("--address", default="localhost", help="0.0.0.0 to serve on a network")
    u.add_argument("--allow-websocket-origin", action="append", default=None)
    u.add_argument("--no-browser", action="store_true")
    parser_orient = sub.add_parser("orient", help="print the rotation matrix for an orientation spec (JSON)")
    parser_orient.add_argument("spec")
    args = p.parse_args(argv)

    if args.cmd == "run":
        from .runner import run

        res = run(args.input, write=not args.no_write, verbose=True)
        if res.get("physics") == "acoustic":
            for s in res["solves"]:
                for md in s["modes"]:
                    at = (f"m={s['azimuthal_order']:g}" if "azimuthal_order" in s
                          else f"q={s['wavenumber_per_um']:.6g}/um")
                    print(f"{at} mode {md['index']}: f={md['frequency_GHz']:.6f} GHz"
                          f"  v_p={md['phase_velocity_m_per_s']:.1f}  v_g={md['group_velocity_m_per_s']:.1f} m/s"
                          f"  n={float(md['azimuthal_order']):.2f} ({md['family']})"
                          + (f"  Im f={md['frequency_imag_GHz']:.4e} GHz  Q={md['quality_factor']:.4g}"
                             f"  loss={md['loss_dB_per_cm']:.4g} dB/cm  PML {md['pml_energy_fraction']:.3f}"
                             if "frequency_imag_GHz" in md else ""))
            return 0
        if res.get("physics") == "brillouin":
            b = res["brillouin"]
            print(f"{b['scattering']} SBS, q = {b['wavenumber_per_um']:.6f}/um, {len(b.get('modes', []))} acoustic modes")
            if b.get("strongest_mode"):
                st = b["strongest_mode"]
                print(f"strongest: acoustic mode {st['acoustic_mode']} at {st['frequency_GHz']:.6f} GHz, "
                      f"energy-normalised peak gain {st['gain_peak_per_W_per_m']:.6g} 1/(W m)")
            gs, me = b.get("gain_spectrum"), b.get("method") or {}
            if gs:
                print(f"gain ({me.get('label', gs['method'])}, method {me.get('requested', '?')}): peak "
                      f"{gs['peak_gain_per_W_per_m']:.6g} 1/(W m) at {gs['peak_frequency_GHz']:.6f} GHz")
            for w in b.get("warnings") or []:
                print(f"warning: {w}")
            return 0
        if res.get("physics") == "chi2":
            return 0  # run() printed the modes and the selected coupling
        for s in res["solves"]:
            key = f"wl={s['wavelength_um']}" if "wavelength_um" in s else f"beta={s['beta_per_um']}"
            if "azimuthal_order" in s:
                key = f"m={s['azimuthal_order']:g}"
            for md in s["modes"]:
                cyl = ""
                if "azimuthal_order" in md:
                    m = md["azimuthal_order"]
                    cyl = f"m={m[0]:.6f}{m[1]:+.2e}j  " + (f"lambda={md['wavelength_um']:.8f}um  " if "azimuthal_order" in s
                                                           else "")
                    cyl += f"Q={md['quality_factor']:.4g}  " if "quality_factor" in md and m[1] > 0 else ""
                print(f"{key} mode {md['index']}: {cyl}neff={md['neff'][0]:.8f}{md['neff'][1]:+.2e}j"
                      f"  ng={md.get('group_index', float('nan')):.5f}  TE-frac={md['te_fraction']:.3f}")
        return 0
    if args.cmd == "mesh":
        from .geometry import Geometry, build_mesh, mesh_arrays
        from .runner import load_input

        from .symmetry import apply_symmetry

        cfg, _ = load_input(args.input)
        cfg, _ = apply_symmetry(cfg)
        bundle = build_mesh(Geometry.from_dict(cfg["geometry"]), msh_file=args.msh)
        arr = mesh_arrays(bundle)
        np.savez_compressed(args.out, **arr)
        print(f"wrote {args.out}: {len(arr['triangles'])} triangles, {len(arr['points'])} vertices")
        return 0
    if args.cmd == "check":
        from .builder import GeometryError, Model

        try:
            model = Model.from_yaml(args.input)
            warnings = model.check()
        except GeometryError as exc:
            print(f"error: {exc}")
            return 1
        print(model)
        for w in warnings:
            print("warning:", w)
        if args.plot:
            model.plot(args.plot)
            print(f"wrote {args.plot}")
        if args.mesh:
            s = model.mesh_summary()
            print(f"mesh: {s['triangles']} triangles, {s['vertices']} vertices, edge length "
                  f"{s['h_min']:.3g}..{s['h_max']:.3g} um; per region: {s['per_region']}")
        print("ok" if not warnings else f"ok with {len(warnings)} warning(s)")
        return 0
    if args.cmd == "batch":
        from .ui.sweeps import run_batch

        return run_batch(args.directory)
    if args.cmd == "ui":
        from .ui.app import serve

        serve(workspace=args.workspace, port=args.port, address=args.address,
              allow_websocket_origin=args.allow_websocket_origin, show=not args.no_browser,
              watch=not args.no_watch, poll_s=args.poll, lock_folder=args.lock_folder)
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
