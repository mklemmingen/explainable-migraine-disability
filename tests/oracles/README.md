# Oracles: the authors' own code behind the reference values in the tests

Where the authors of a method publish code that is not a maintained Python package, the software computes the method itself and
the tests compare it with the authors' code on a known example. The numbers are frozen in the tests with the version or commit
they came from. Nothing here runs with the software.

| method | authors' code | reference in |
|---|---|---|
| accumulated local effects | ALEPlot 1.1 (Apley), `ale_curve.R` | `tests/test_requirements.py` (MODEL-3) |
| integrated calibration index and E90 | Austin and Steyerberg 2019, appendix code (p. 4065), `calibration_ici.R` | `tests/test_requirements.py` (EVAL-1) |
| stability index and interval | Nogueira et al. 2018, github.com/nogueirs/JMLR2018 at e3a0566 (python/stability) | `tests/test_requirements.py` (MODEL-4) |

The R environment that ran the R scripts is pinned in `conda-linux-64.lock`:
`conda create -n emd-r --override-channels -c conda-forge --file tests/oracles/conda-linux-64.lock`.
