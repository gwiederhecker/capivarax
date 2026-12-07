# capivarax on Windows

conda-forge ships DOLFINx for Windows, but not SLEPc or a complex-valued PETSc, which the solver
needs. So the `capivarax` conda environment cannot be created natively on Windows (checked December
2026). Use one of these instead.

## Docker Desktop (simplest)
1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (it sets up WSL 2 for you).
2. In PowerShell:
   ```powershell
   mkdir $HOME\capivarax-runs
   docker run --rm -p 5006:5006 -v "$HOME\capivarax-runs:/work" ghcr.io/gwiederhecker/capivarax
   ```
3. Open http://localhost:5006. Runs are saved in `capivarax-runs`. Stop with Ctrl+C.

The image is published from `main` by `.github/workflows/docker.yml`. To build it yourself from a
clone instead: `docker build -t capivarax .` and use `capivarax` in place of the ghcr.io name.

The command line works the same way, from a folder holding your inputs:
```powershell
docker run --rm -v "${PWD}:/work" ghcr.io/gwiederhecker/capivarax capivarax run my_guide.yaml
```

## WSL (for development)
```powershell
wsl --install -d Ubuntu        # as administrator, then reboot and open "Ubuntu"
```
Inside Ubuntu, install Miniconda or Miniforge and follow the Linux instructions in the README. Clone the
repository inside the Linux home (`~/capivarax`), not under `/mnt/c`, which is much slower. Start the
UI with `capivarax ui --no-browser` and open http://localhost:5006 in the Windows browser.

## Native (future)
DOLFINx on Windows can assemble the complex forms without PETSc. A SciPy/ARPACK eigen backend in
`solver.py` would therefore make a plain `conda install` work on Windows. It is not implemented yet.
