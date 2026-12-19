"""Write the SV3 BGS Bright and Faint parent sample of the DESI DR1 redshift catalog.

INPUT: data/desi_dr1/zpix-sv3-bright.fits, DR1 iron zcatalog/v1, sha256 85e292b8...194ced.
COMMAND: ``uv run python scripts/bgs_parent.py``.
OUTPUT: parent_bgs.npz (sorted targetid) and cutflow.txt in results/2026-11-20_bgs_parent_selection.
"""

import numpy as np
from astropy.io import fits

from hubersed.io.desi import bgs_cuts
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection"
OUT.mkdir(parents=True, exist_ok=True)

cat = fits.getdata(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", "ZCATALOG")
tid = np.asarray(cat["TARGETID"])
assert np.unique(tid).size == tid.size, "TARGETID is not unique in the catalog"

keep = np.ones(tid.size, bool)
lines = [
    f"{'cut':28s} {'alone':>8s} {'cumulative':>11s}",
    f"{'all rows':28s} {tid.size:8d} {tid.size:11d}",
]
for name, cut in bgs_cuts(cat).items():
    keep &= cut
    lines.append(f"{name:28s} {cut.sum():8d} {keep.sum():11d}")
(OUT / "cutflow.txt").write_text("\n".join(lines) + "\n")
np.savez(OUT / "parent_bgs.npz", targetid=np.sort(tid[keep]))
print(*lines, sep="\n")
