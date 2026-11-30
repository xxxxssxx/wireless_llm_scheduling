# CKM-Enabled Joint Transmission and Batching Scheduling for Wireless LLM Services

Anonymous code artifact for the paper's spatial HARQ and batched prefill experiments.
The simulator runs on a CPU. Measured Qwen3-8B/V100 prefill costs are included, so
reproducing the simulation results does not require a GPU or model weights.

## Quick start

Use Python 3.9–3.11 in a virtual environment:

```bash
python -m venv .venv
# Activate the environment using your shell's activation command.
python -m pip install -r requirements.txt
python verify.py
python generate_figures.py
```

`generate_figures.py` rebuilds all four experimental figures and numerical tables
from the bundled per-run records. Results are written to `outputs/paper/`:

| Paper artifact | Generated file | Experiment |
|---|---|---|
| Table I | `configs/system.json` | System settings |
| Table II | `tables/prefill_profile.csv` | Measured prefill latency and energy |
| Table III | `configs/policies.json` | Selected policy settings |
| Table IV | `tables/motivation.csv` | Matched mean service and request ordering |
| Table V | `tables/main_slo.csv` | Main comparison and location ablation |
| Table VI | `tables/transfer.csv` | Shadowing and blockage changes |
| Fig. 2 | `figures/synthetic_channel.pdf` | Channel field and geographical classes |
| Fig. 3 | `figures/motivation_trace.pdf` | Cloud arrivals and waiting queues |
| Fig. 4 | `figures/heldout_slo.pdf` | SLO versus load and regional SLO |
| Fig. 5 | `figures/robustness.pdf` | Channel conditions and CKM errors |

Figures are exported as PDF and PNG. `tables/paper_tables.tex` contains reusable
LaTeX table bodies; `summary.json` includes confidence intervals and energy/tail
metrics. Fig. 1 is the system schematic in the manuscript, not a simulation output.

## Run simulations

```bash
python run_experiments.py list
python run_experiments.py smoke --workers 2
python verify.py --full
python run_experiments.py run --suite all --workers 4
python generate_figures.py --results outputs/experiments/runs.json
```

The smoke command runs 16 short cases, including all reported upload disciplines,
location ablation, both CKM error levels and the overloaded blockage condition.
`verify.py --full` compares seven 60 s warmup / 300 s measurement runs against the
bundled original per-run records, including event-level invariants.

The complete published workload matrix contains 430 simulations:

| `--suite` | Runs | Conditions |
|---|---:|---|
| `motivation` | 40 | Four spatial inputs, load 0.75, seeds 900–909 |
| `main` | 250 | Five methods; 2 s clustering at loads 0.65/0.70/0.72/0.75 and 8 s clustering at 0.65; seeds 4100–4109 |
| `ablation` | 20 | No-location upload ranking at loads 0.70/0.72; seeds 4100–4109 |
| `transfer` | 60 | Two new shadow fields and blockage losses 12/24 dB; three methods; seeds 4300–4304 |
| `ckm` | 60 | Errors of 3/6 dB RMS, two error maps, three methods; seeds 4300–4304 |

Each full run uses a 60 s warmup, 300 s measurement and 0.5 s continued-arrival
followup. The main comparison supplies the Base and zero-error references in
Fig. 5 and Table VI (ten workload seeds). Changed maps and nonzero CKM errors
use five workload seeds. For CKM errors, the two error maps are averaged within
each workload seed before computing a 95% Student t interval.

Suites can be run separately and resumed in the same output directory:

```bash
python run_experiments.py run --suite main --workers 4
python run_experiments.py run --suite ablation --workers 4
python run_experiments.py run --suite transfer --workers 4
python run_experiments.py run --suite ckm --workers 4
python run_experiments.py run --suite motivation --workers 4
```

Use `--seed`, `--load` and `--limit` to select a small subset. `--logs` writes
compressed request, batch, event and channel-mark records; `--audit` reconstructs
HARQ combining, radio occupancy, feedback timing and cloud queue order.
Completed runs are reused only when their task, measurement duration, data and
implementation fingerprints match. New outputs are separate from `reference/`.

## Policy parameters

`configs/policies.json` stores the exact settings used in the manuscript.
Internal method identifiers map to paper labels as follows:

| Identifier | Paper label |
|---|---|
| `fifo_reserved_rule` | Request-reserved reference |
| `fifo_ready_rule` | Round FIFO |
| `rr_rule` | Round robin |
| `live_edf_rule` | Feasible EDF |
| `joint_rule` | GPU-aware |
| `joint_blind_rule` | No-location ranking |
| `fixed_power_timeout` | Fixed-power motivation experiment |

The no-location ablation inherits the GPU-aware power, batching and age-guard
settings. It replaces the location-dependent gain only in upload ranking;
power selection still uses the CKM. The motivation experiment uses reserved
FIFO uploads, 0.2 W, target batch size 8 and a 20 ms waiting limit.

To repeat the main parameter selection:

```bash
python run_experiments.py tune --workers 4
python run_experiments.py run --policies outputs/tuning/policies.json --output outputs/retuned --workers 4
```

The tuning command uses the documented grid seed 4010, then validation seeds
4011–4013 and loads 0.65/0.70/0.72. It retains the best four grid candidates by
SLO, the best four by utility, and the default setting for each method, then
selects by mean validation SLO. `configs/tuning.json` records the full grid and
window lengths. Published frozen settings remain in `configs/policies.json`.

## Implementation map

| File | Role |
|---|---|
| `wireless_prefill/model.py` | Requests, batch states, radio and measurement parameters |
| `wireless_prefill/channel.py` | Spatial channel fields, Rayleigh HARQ samples and regional clustering |
| `wireless_prefill/simulator.py` | Event-driven reserved-resource uplink and batched GPU server |
| `wireless_prefill/interleaved_harq.py` | Round-level resource release and upload priorities |
| `wireless_prefill/control.py` | CKM power selection, batching and fixed-power motivation policy |
| `wireless_prefill/metrics.py` | SLO, completion-normalized energy, utility and tail latency |
| `wireless_prefill/analysis.py` | Queue integrals, regional outcomes and event audits |
| `wireless_prefill/experiments.py` | Published workload matrix, execution and resume support |
| `wireless_prefill/tuning.py` | Grid search and validation selection |
| `wireless_prefill/paper.py` | Figures, tables and seed-level confidence intervals |
| `profiling/` | Optional GPU measurement code; see its separate README |

All required simulation inputs are inside this directory. `data/scenes/`
contains the five synthetic maps. Their numeric seeds are retained for exact
reproduction. `data/prefill_profile.csv` contains the four measured batch costs
used by the simulator. `reference/runs.json` contains the original per-run
numeric results for the published matrix; local paths, machine identifiers and
host timing metadata have been removed. The trace for Fig. 3 is supplied as CSV.

The experimental scope follows the current manuscript. Earlier PPO, predictive
control, static-upload and feedback-reservation studies are separate experiments
and are not required by these entry points.

## Metric definitions

- SLO attainment uses every request arriving during the measurement window and
  counts completion within its 0.5 s deadline. Requests still unfinished after
  followup are SLO misses.
- Uplink elapsed time includes feedback and waits between scheduled rounds.
  The matched-mean motivation table uses isolated fixed-power upload service
  requirements, including failed-round feedback delays.
- GPU queue means and percentiles are time weighted. The waiting queue excludes
  requests already executing in a batch.
- Energy and utility use requests completed during the measurement window.
  Event energy and unfinished-work inventory are checked independently.
- Under 24 dB blockage, the radio is overloaded. Reported SLO attainment is
  measured over the same finite 300 s window.

## Repository contents

The package contains source, frozen inputs and compact numeric reference data.
Generated results, virtual environments, bytecode and hardware profiling traces
are excluded by `.gitignore`. No model checkpoint, local account information,
repository remote, or author identity is needed to run the CPU experiments.
