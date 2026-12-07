#!/usr/bin/env bash
# capivarax installer for Linux and WSL (Ubuntu on Windows).
#
#   bash install_linux.sh [--branch NAME] [--dir PATH] [--env NAME]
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
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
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
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$HERE/../environment.yml" && -f "$HERE/../pyproject.toml" ]]; then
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

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  say "Updating environment '$ENV_NAME' (a few minutes)"
  conda env update -n "$ENV_NAME" -f "$DIR/environment.yml"
else
  say "Creating environment '$ENV_NAME' (FEniCSx, PETSc/SLEPc complex, gmsh, UI; several minutes)"
  conda env create -n "$ENV_NAME" -f "$DIR/environment.yml"
fi
conda activate "$ENV_NAME"
pip install --no-deps --no-build-isolation -e "$DIR" -q

# ---------------------------------------------------------------- check
say "Checking the install"
python - <<'PY'
import dolfinx, petsc4py, slepc4py, gmsh, panel, plotly
from petsc4py import PETSc
import numpy as np
assert np.issubdtype(PETSc.ScalarType, np.complexfloating), "PETSc is not the complex build"
import capivarax.solver, capivarax.ui.app  # noqa: F401
print(f"  DOLFINx {dolfinx.__version__}, PETSc complex, gmsh {gmsh.__version__}, Panel {panel.__version__}: OK")
PY
chmod +x "$DIR/scripts/capivarax-ui" 2>/dev/null || true

cat <<MSG

$(printf '\033[1;32m')capivarax is installed.$(printf '\033[0m')

Start the browser UI (opens http://localhost:5006 in your Windows browser under WSL):
    $DIR/scripts/capivarax-ui

or by hand:
    conda activate $ENV_NAME
    capivarax ui --workspace ~/capivarax-runs --no-browser      # then open http://localhost:5006

Run the tests:   cd $DIR && conda activate $ENV_NAME && pytest -m "not slow"
From Windows:    double-click scripts\\capivarax-ui.cmd (opened via \\\\wsl\$\\...\\capivarax\\scripts)
MSG
