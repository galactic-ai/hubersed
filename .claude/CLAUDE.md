# hubersed

Amortized SED fitting with normalizing flows trained on Prospector and FSPS mock spectra,
applied to DESI DR1 BGS SV3. Outliers are found in the spender latent space with a flow
and then checked with forward-model fits.

## Layout

- `src/hubersed/` is the package. Subpackages are `alf`, `detect`, `fitting`, `io`, `mocks`,
  `plotting` and `sps`.
- `scripts/` holds thin command line entry points.
- `experiments/` holds tracked analyses, one folder per experiment named `YYYY-MM-DD_name/`.
  - `fit.py` runs the fit. Its docstring says what changed from the previous experiment and gives
    the run command.
  - `analysis.py` makes the figures and tables in `# %%` cells. Its docstring holds QUESTION,
    HYPOTHESIS, INPUTS, SEED, COMMAND, RESULT and FIGURES.
  - Slurm scripts, comparison scripts and small inputs sit in the same folder.
  - Outputs go to `results/YYYY-MM-DD_name/`, with the same name as the folder.
  - Every experiment gets a folder, one-offs too. Docstrings stay short, one or two lines per field.
  - Notebooks are not source.
- `tests/` holds the tests. `tests/golden/` holds the golden output check for pure moves.
- `tmp/` and `nb/` are legacy and not linted. Do not add new work there.
- `data/` and `results/` are not tracked.

Import from the `hubersed` package. Never edit `sys.path`.

## Commands

```bash
uv run pytest -m "not slow"                        # quick loop
uv run pytest -m "not fsps and not data and not slow"   # what CI runs
uv run ruff check
uv run ruff format
```

Always use `uv run`, never `uvx`, so tools run in the project environment.
Test markers are `fsps` (needs python-fsps and SPS_HOME), `data` (reads `data/`) and `slow`.

## Working on code

- Read the installed source of a dependency before saying what it does. `prospect`, `spender`
  and `cuejax` are forks, so upstream docs describe different code. `uv.lock` has the commits.
- A grep hit is not proof a function is used, and a docstring is not proof of behaviour.
  Read the code.
- Every artifact needs the code and command that made it, committed next to it.
- Change one file at a time and keep one concern per commit. Formatting, lint fixes and
  behaviour changes go in separate commits.
- A pure move changes nothing but location. Check it with the golden output in
  `tests/golden/`, not with new unit tests.
- Write numpy style docstrings in short plain sentences.

## Experiments

- Give a short plan (question, method, thresholds, assumptions, output folder) and get a yes first.
- Numbers behind a claim come from committed experiment code, never from scratch scripts.
- One experiment at a time. Each result ends with the assumptions that could change it.

## Keeping experiment scripts lean

- Docstrings are very brief. Each field takes one line; RESULT gives only the headline numbers.
- Use vetted astronomy packages (astropy, astroquery) and the project's dependencies before
  writing your own functions. For example astropy Table for FITS and CSV, joins and groups;
  `datasets` for the spender Parquet; scipy for smoothing, peaks and binning.
- Few `say()` or `print()` calls. Show results in neat, succinct figures of a standard
  literature kind, not ad hoc plots or long printed tables.
- No helper for a one-liner, no constant used once, and no option nobody asked for.
- Do not use `ast` or `importlib` to parse or load other scripts. Code that two scripts share goes
  into the `hubersed` package and is imported normally.
- Keep only what the RESULT cites or another experiment reads.
- Aim for about 100 lines. Past 150 lines, say why before running it.
- Give a subagent these rules in its brief, and trim its script before handing over the commit.
