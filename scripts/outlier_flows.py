#!/usr/bin/env python
"""Pair the latents, fit the 20 outlier flows and score every row (hubersed.detect.outlier_flows).

Run ``split`` once, then ``fit SET SEED`` for each of the four sets and seeds 0 to 4 on a gpu, then
``score``. All three read and write in OUTDIR. For example
``uv run python scripts/outlier_flows.py OUTDIR split --train DIR NAME --cal DIR NAME --desi DIR NAME``,
where NAME has ``{}`` in place of the set (cont15, 15, cont10, 10).
"""

import argparse
from pathlib import Path

from hubersed.detect import outlier_flows

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("outdir", type=Path, help="folder of latents.npz, the flows and scores.npz")
step = parser.add_subparsers(dest="step", required=True)
sp = step.add_parser("split", help="pair, split and scale the latents")
for sample in ("train", "cal", "desi"):
    sp.add_argument(f"--{sample}", nargs=2, required=True, metavar=("DIR", "NAME"))
fp = step.add_parser("fit", help="fit the flow of one set and seed")
fp.add_argument("set", choices=outlier_flows.SETS)
fp.add_argument("seed", type=int)
step.add_parser("score", help="score every row with the 20 flows")
args = parser.parse_args()

if args.step == "split":
    train, cal, desi = ((Path(d), n) for d, n in (args.train, args.cal, args.desi))
    outlier_flows.split(train, cal, desi, args.outdir)
elif args.step == "fit":
    outlier_flows.fit(args.outdir, args.set, args.seed)
else:
    outlier_flows.score(args.outdir)
