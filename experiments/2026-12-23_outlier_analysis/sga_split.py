"""Where the fibre falls for the 43 emission-line outliers, from the Siena Galaxy Atlas 2020.

QUESTION: is the fibre on a part of a larger galaxy?
HYPOTHESIS: about half are, by eye.
INPUTS: review_105.tsv, SGA-2020.fits, FastSpecFit METADATA and the cutouts of analysis.py.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/sga_split.py``.
RESULT: 19 are on a part of an atlas galaxy, 3 on the centre of one (within 0.75''), 21 outside every D26.
FIGURES: sga_split.png.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join

from hubersed.paths import PATHS

R = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"

# %% The emission-line outliers without a cross, and the atlas
rows = Table.read(R / "review_105.tsv", format="ascii.tab")
rows["page"] = np.arange(1, len(rows) + 1)
rows = rows[(rows["kind"] == "emission_line") & (rows["crossed"] == "no")]
rows.rename_column("target_id", "TARGETID")
meta = Table.read(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
                  hdu="METADATA")["TARGETID", "RA", "DEC", "Z"]  # fmt: skip
rows = join(rows, meta)
rows.sort("page")
sga = Table.read(PATHS["DATA"] / "catalogs" / "SGA-2020.fits", hdu="ELLIPSE")
sga = sga["GALAXY", "RA", "DEC", "D26", "PA", "BA", "Z_LEDA", "D26_REF"]

# %% Elliptical radius of each fibre in the frame of every atlas galaxy; 1 is the D26 ellipse
centre = SkyCoord(sga["RA"], sga["DEC"], unit="deg")
place = []
for r in rows:
    fibre = SkyCoord(r["RA"], r["DEC"], unit="deg")
    sep = fibre.separation(centre).arcsec
    angle = centre.position_angle(fibre) - sga["PA"] * u.deg
    radius = np.hypot(np.cos(angle), np.sin(angle) / sga["BA"]) * sep / (sga["D26"] * 30)
    k = np.nanargmin(radius)
    name = "none" if radius[k] > 1 else "centre" if sep[k] < 0.75 else "part"
    place.append(name)
    host = f"{sga['GALAXY'][k]}, {sep[k]:.1f} arcsec, z {sga['Z_LEDA'][k]:.4f}, {sga['D26_REF'][k]}"
    print(f"{r['page']:3d} z {r['Z']:.4f} {name:6s} radius {radius[k]:.2f} of {host}")
print({name: place.count(name) for name in ("part", "centre", "none")})

# %% Cutouts in the three groups
label = {"part": "part of a larger galaxy", "centre": "atlas galaxy", "none": "not in the atlas"}
fig, axes = plt.subplots(5, 9, figsize=(14.5, 8.8))
for ax in axes.flat[len(rows) :]:
    ax.axis("off")
for k, i in enumerate(np.argsort([list(label).index(p) for p in place], kind="stable")):
    ax = axes.flat[k]
    ax.imshow(plt.imread(R / "cutouts" / f"{rows['TARGETID'][i]}.jpg"))
    ax.add_patch(plt.Circle((47.5, 47.5), 0.75 / 0.262, fill=False, color="w", lw=0.6))
    ax.set_title(f"{rows['page'][i]} {label[place[i]]}", fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(R / "sga_split.png", dpi=110)
