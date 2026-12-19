#!/bin/bash
# Build python-fsps with MILES and MIST for the MILES fits, without touching the project venv. The
# default source commit of galactic-ai/python-fsps has free_speclib, so workers can share the SSPs.
# The wheel goes into B/fsps_site, which a fit puts first on PYTHONPATH. Run on a compute node from
# the repository root, with SPS_HOME on the FSPS data:
# B=<build folder> bash builds/build_miles_fsps.sh
# The check at the end prints the library and its resolution. FSPS miles.res gives FWHM 2.54 A
# over 3530-7490 A and a negative value outside.
set -euo pipefail
: "${B:?set B}" "${SPS_HOME:?set SPS_HOME}"
SHA=${SHA:-11f99c7f220b93bc594255fe9230f18cf4f5036c}
PY=$PWD/.venv/bin/python
mkdir -p "$B"
cd "$B"
[ -d src ] || { curl -sL https://github.com/galactic-ai/python-fsps/archive/$SHA.tar.gz | tar xz \
    && mv python-fsps-$SHA src; }
if ! ls wheel/fsps-*.whl >/dev/null 2>&1; then
    FFLAGS="-DC3K_LR=0 -DC3K_HR=0 -DC3K_ER=0 -DMILES=1 -DMIST=1" SETUPTOOLS_SCM_PRETEND_VERSION=0.5.0 \
        uv build --wheel -o wheel src > build.log 2>&1 || { tail -30 build.log; exit 1; }
fi
[ -d fsps_site/fsps ] || uv pip install --python "$PY" --no-deps --target fsps_site wheel/fsps-*.whl
export OMP_NUM_THREADS=1
PYTHONPATH=$B/fsps_site $PY -c '
import numpy as np
import fsps
sp = fsps.StellarPopulation(zcontinuous=1)
print(fsps.__file__, sp.libraries)
w, r = sp.wavelengths, sp.resolutions
for lam in (3500, 3550, 3601.8, 4500, 5500, 7400.8, 7490, 7600):
    i = np.argmin(abs(w - lam))
    print(f"{w[i]:8.1f} A  sigma {r[i]:8.2f} km/s  FWHM {r[i] * w[i] / 299792.458 * 2.355:6.2f} A")
'
