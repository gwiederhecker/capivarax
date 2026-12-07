# capivarax on Windows

conda-forge ships DOLFINx for Windows, but not SLEPc or a complex-valued PETSc, which the solver
needs. The `capivarax` environment therefore cannot be created in native Windows conda (checked
December 2026). It runs in WSL instead, the Linux that ships with Windows.

## WSL (recommended)
WSL 2 runs a real Linux kernel in a lightweight virtual machine. Computation runs at essentially
native speed, the browser UI opens in your normal Windows browser, and Windows Explorer can reach
the files at `\\wsl$\Ubuntu\home\<user>`. Docker Desktop on Windows also runs inside WSL 2, so WSL is
the more direct of the two.

1. **Install Ubuntu** (once). Open PowerShell *as administrator*:
   ```powershell
   wsl --install -d Ubuntu
   ```
   Reboot if asked, then open **Ubuntu** from the Start menu and choose a Linux user name and password.
2. **Install capivarax** in the Ubuntu window (5 to 10 minutes; safe to repeat later to update):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/gwiederhecker/capivarax/main/scripts/install_linux.sh | bash
   ```
   The script installs git/curl if missing (asks for your Linux password), installs Miniforge
   in `~/miniforge3` if there is no conda, clones the repository into `~/capivarax`, creates the
   `capivarax` environment, checks that PETSc is the complex build, and puts a **capivarax UI**
   launcher on your Windows desktop. To install a branch, pass `-s -- --branch <name>` after `bash`.
3. **Start the UI**: double-click **capivarax UI** on the desktop, or run `~/capivarax/scripts/capivarax-ui`
   in Ubuntu. Your browser opens http://localhost:5006. Runs are saved in `~/capivarax-runs`. Close the
   window (or press Ctrl+C) to stop it.

Command line, in Ubuntu:
```bash
conda activate capivarax
cd ~/capivarax && capivarax run examples/si_wire.yaml
pytest -m "not slow"
```
Keep inputs and the repository in the Linux home (`~`), not under `/mnt/c`: WSL reads the Windows
drive much more slowly. VS Code's *WSL* extension edits these files directly from Windows.

## Docker Desktop
If Docker Desktop is already installed:
```powershell
mkdir $HOME\capivarax-runs
docker run --rm -p 5006:5006 -v "$HOME\capivarax-runs:/work" ghcr.io/gwiederhecker/capivarax
```
and open http://localhost:5006. The image is published from `main` by `.github/workflows/docker.yml`.
To build it from a clone instead, run `docker build -t capivarax .` and use `capivarax` in place of the
ghcr.io name. The command line works the same way:
`docker run --rm -v "${PWD}:/work" ghcr.io/gwiederhecker/capivarax capivarax run my_guide.yaml`.

## Native Windows (not available yet)
DOLFINx on Windows can assemble the complex forms without PETSc. A SciPy/ARPACK eigen backend in
`solver.py` would therefore make a plain `conda install` work on Windows. It is not implemented.
