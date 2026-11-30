# Artifact validation

The prepared artifact was checked with Python 3.9.18, NumPy 1.26.4,
SciPy 1.11.4 and Matplotlib 3.8.2 on Windows.

The following checks passed:

- Python syntax and a source/data scan for absolute workstation paths, home
  directories, email addresses and recorded GPU identifiers.
- Matching the 430 bundled per-run records to the published workload matrix.
- Reconstructing every displayed value in Tables IV, V and VI and checking
  the reference capacity and matched location/fading samples.
- Sixteen short simulations with event-level checks of radio occupancy,
  HARQ accumulation, feedback eligibility, cloud queue order and energy accounting.
- Seven full-duration comparisons against archived per-run results: spatial
  IID and clustered motivation runs; Feasible EDF and GPU-aware main runs;
  no-location ranking; GPU-aware under 24 dB blockage; and GPU-aware with a
  6 dB CKM error. Each comparison used a 60 s warmup and 300 s measurement.
  SLO, utility, completion counts, both energy metrics, P99 latency and cloud
  queue statistics matched with relative tolerance 1e-10 / absolute tolerance 1e-9.
- Regeneration of all four experimental figures and numerical table files.
- Copying source and bundled data to an independent directory outside the
  original workspace and running the reference checks and all sixteen short
  simulations there, from a different working directory.

Repeat the checks with:

```bash
python verify.py
python verify.py --smoke
python verify.py --full
python generate_figures.py
```

The original V100 measurements are supplied as the simulation inputs. The
optional GPU profiling code was packaged and syntax checked; hardware profiling
was not rerun during artifact preparation. Full parameter-grid selection and
the complete 430-run simulation matrix are available through the documented
commands; the validation above reran the listed representative cases.
