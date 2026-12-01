# potluck

Inverse-problem generator and forward model for metal-poor stellar abundance patterns (PISN, Pop III CCSN, and Pop II CCSN enrichment).

## Folder Structure

```text
params.py               Data paths and physical constants
pyproject.toml          Project dependencies and metadata
src/
  formulas.py           Lifetimes, IMF, and abundance ratio formulas
  load_data.py          Yield-table and catalogue readers
  salvadori_funcs.py    Forward-model reference functions
  utils.py              Isotope and element helpers
  yield_sources.py      Pop II yield-source registry
  potluck/
    config.py           Model bounds and priors
    constants.py        Element list and solar mass fractions
    chronology.py       Stellar lifetimes and timing gates
    events.py           Prior event sampling
    ejecta.py           Source matrix, physical cuts, and metallicity
    features.py         Abundance features, ratios, and labels
    detect.py           Counterfactual detectability labels
    observation.py      Observational masks, errors, and limits
    calibration.py      Model calibration utilities
    dataset.py          Rejection sampling and dataset generation
    validation.py       Internal checks and ablation
    io.py               Dataset serialization and provenance
    cli.py              Command-line interface
    yields/             Yield table loaders (pisn, popiii, popii, base)
    diagnostics/        Diagnostic and analysis scripts
```

## Setup

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv sync
```

Run commands from the repository root so `params` and `src` resolve cleanly:

```bash
uv run python -m src.potluck --help
```
