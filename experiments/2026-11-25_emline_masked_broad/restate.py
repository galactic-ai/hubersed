"""Point a pocoMC state file at another output folder, so a run can resume on another machine.

pocoMC's load_state restores ``output_dir`` from the state, so a state copied to a new machine
keeps saving to the old path. This rewrites that one field and leaves the rest of the state as is.

COMMAND: ``uv run python experiments/2026-11-25_emline_masked_broad/restate.py <state> <output_dir> <out>``
"""

import sys
from pathlib import Path

import dill


def restate(src, output_dir, dst):
    """Write the state ``src`` to ``dst`` with its ``output_dir`` set to ``output_dir``."""
    with open(src, "rb") as f:
        state = dill.load(f)
    print(f"t {state['t']}: output_dir {state['output_dir']} -> {output_dir}")
    state["output_dir"] = output_dir
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        dill.dump(state, f)


if __name__ == "__main__":
    restate(*sys.argv[1:4])
