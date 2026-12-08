#!/usr/bin/env bash
# capivarax installer for Linux and WSL (Ubuntu on Windows).
#
#   bash install_linux.sh [--branch NAME] [--dir PATH] [--env NAME]
#
#   curl -fsSL https://raw.githubusercontent.com/gwiederhecker/capivarax/main/scripts/install_linux.sh | bash
#
# Run it from a clone, or on its own (it then clones the repository into --dir, default ~/capivarax).
# It installs Miniforge into ~/miniforge3 if no conda/mamba is found, creates or updates the conda
# environment from environment.yml, installs capivarax in editable mode, runs a quick check and
# prints how to start the browser UI.  Safe to run again (it updates instead of reinstalling).
set -euo pipefail

REPO_URL="https://github.com/gwiederhecker/capivarax.git"
BRANCH=""
DIR="$HOME/capivarax"
ENV_NAME="capivarax"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch) BRANCH="$2"; shift 2 ;;
    --dir) DIR="$2"; shift 2 ;;
    --env) ENV_NAME="$2"; shift 2 ;;
    -h|--help) echo "usage: install_linux.sh [--branch NAME] [--dir PATH] [--env NAME]"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Linux/WSL. On macOS install Miniforge and follow the README." >&2
  exit 1
fi
for tool in git curl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    say "Installing $tool (needs sudo)"
    sudo apt-get update -y && sudo apt-get install -y "$tool"
  fi
done

# ---------------------------------------------------------------- repository
SRC="${BASH_SOURCE[0]:-}"   # empty when piped: curl ... | bash
HERE=""
if [[ -n "$SRC" && -f "$SRC" ]]; then HERE="$(cd "$(dirname "$SRC")" && pwd)"; fi
if [[ -n "$HERE" && -f "$HERE/../environment.yml" && -f "$HERE/../pyproject.toml" ]]; then
  DIR="$(cd "$HERE/.." && pwd)"
  say "Using the repository at $DIR"
else
  if [[ -d "$DIR/.git" ]]; then
    say "Updating $DIR"
    git -C "$DIR" fetch origin
  else
    case "$DIR" in /mnt/*) echo "Note: $DIR is on the Windows drive; WSL is much faster in the Linux home (~)." ;; esac
    say "Cloning $REPO_URL into $DIR"
    git clone "$REPO_URL" "$DIR"
  fi
fi
if [[ -n "$BRANCH" ]]; then
  say "Checking out $BRANCH"
  git -C "$DIR" fetch origin "$BRANCH"
  git -C "$DIR" checkout "$BRANCH" 2>/dev/null || git -C "$DIR" checkout -b "$BRANCH" "origin/$BRANCH"
  git -C "$DIR" pull --ff-only origin "$BRANCH" || true
fi

# ---------------------------------------------------------------- conda
find_conda() {
  for c in conda mamba; do
    if command -v "$c" >/dev/null 2>&1; then command -v "$c"; return 0; fi
  done
  for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/mambaforge"; do
    if [[ -x "$d/bin/conda" ]]; then echo "$d/bin/conda"; return 0; fi
  done
  return 1
}
if ! CONDA="$(find_conda)"; then
  say "No conda found: installing Miniforge into ~/miniforge3"
  arch="$(uname -m)"
  curl -fL -o /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-${arch}.sh"
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  rm -f /tmp/miniforge.sh
  "$HOME/miniforge3/bin/conda" init bash >/dev/null
  CONDA="$HOME/miniforge3/bin/conda"
fi
CONDA_BASE="$("$CONDA" info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
say "conda: $CONDA_BASE"

# Package specs from environment.yml, installed from conda-forge only (--override-channels), so a
# Miniconda/Anaconda setup with the 'defaults' channel (and its Terms of Service prompt) is not involved.
mapfile -t SPECS < <(awk '/^dependencies:/{f=1; next} f && /^[^ #-]/{f=0} f && /^ *- /{sub(/^ *- */, ""); sub(/ *#.*/, ""); if ($0 != "") print}' "$DIR/environment.yml")
[[ ${#SPECS[@]} -gt 0 ]] || { echo "could not read dependencies from environment.yml" >&2; exit 1; }
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  say "Updating environment '$ENV_NAME' (a few minutes)"
  conda install -y -n "$ENV_NAME" --override-channels -c conda-forge "${SPECS[@]}"
else
  say "Creating environment '$ENV_NAME' (FEniCSx, PETSc/SLEPc complex, gmsh, UI; several minutes)"
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge "${SPECS[@]}"
fi
conda activate "$ENV_NAME"
ENV_PREFIX="$CONDA_PREFIX"
PY="$ENV_PREFIX/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "environment '$ENV_NAME' has no python at $PY" >&2; exit 1
fi
# Some conda configurations do not add pip to new environments; never fall back to a system pip.
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  say "Adding pip to the environment"
  conda install -y -n "$ENV_NAME" --override-channels -c conda-forge pip setuptools
fi
"$PY" -m pip install --no-deps --no-build-isolation -e "$DIR" -q

# ---------------------------------------------------------------- check
say "Checking the install"
( cd / && "$PY" - <<'PY'
import dolfinx, petsc4py, slepc4py, gmsh, panel, plotly
from petsc4py import PETSc
import numpy as np
assert np.issubdtype(PETSc.ScalarType, np.complexfloating), "PETSc is not the complex build"
import capivarax, capivarax.solver, capivarax.ui.app  # noqa: F401
print(f"  capivarax from {capivarax.__file__}")
print(f"  DOLFINx {dolfinx.__version__}, PETSc complex, gmsh {gmsh.__version__}, Panel {panel.__version__}: OK")
PY
)
[[ -x "$ENV_PREFIX/bin/capivarax" ]] || { echo "the capivarax command was not installed into $ENV_PREFIX/bin" >&2; exit 1; }
# Remember which environment to use, so the launcher never depends on PATH or conda init.
mkdir -p "$HOME/.config/capivarax"
echo "$ENV_PREFIX" > "$HOME/.config/capivarax/env_prefix"
chmod +x "$DIR/scripts/capivarax-ui" 2>/dev/null || true

# Under WSL, put a double-clickable launcher on the Windows desktop (best effort).
WIN_LAUNCHER=""
if grep -qi microsoft /proc/version 2>/dev/null && command -v powershell.exe >/dev/null 2>&1; then
  desk="$(powershell.exe -NoProfile -Command "[Environment]::GetFolderPath('Desktop')" 2>/dev/null | tr -d '\r')"
  if [[ -n "$desk" ]] && deskl="$(wslpath -u "$desk" 2>/dev/null)" && [[ -d "$deskl" ]]; then
    distro="${WSL_DISTRO_NAME:-}"
    {
      printf '@echo off\r\n'
      printf 'rem capivarax browser UI (runs in WSL). Keep this window open while using it; close it to stop.\r\n'
      printf 'wsl.exe %s-- bash -lc "%s/scripts/capivarax-ui %%*"\r\n' "${distro:+-d $distro }" "$DIR"
    } > "$deskl/capivarax UI.cmd"
    WIN_LAUNCHER="$desk\\capivarax UI.cmd"
    say "Windows launcher: $WIN_LAUNCHER"
  fi
fi

cat <<MSG

$(printf '\033[1;32m')capivarax is installed.$(printf '\033[0m')

Start the browser UI (opens http://localhost:5006 in your Windows browser under WSL):
    $DIR/scripts/capivarax-ui

or by hand:
    conda activate $ENV_NAME
    capivarax ui --workspace ~/capivarax-runs --no-browser      # then open http://localhost:5006

Run the tests:   cd $DIR && conda activate $ENV_NAME && pytest -m "not slow"
MSG
if [[ -n "$WIN_LAUNCHER" ]]; then
  echo "From Windows:    double-click \"capivarax UI\" on your desktop"
fi
