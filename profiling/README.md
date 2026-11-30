# Optional V100 prefill measurements

The CPU simulations use the bundled `data/prefill_profile.csv`. This directory
contains the measurement implementation used to obtain those costs.

Run profiling in a separate Linux environment with a V100-SXM2-32GB GPU,
Python 3.11 and the CUDA-enabled dependencies in `requirements.txt`:

```bash
python -m pip install -r profiling/requirements.txt
python profiling/run_profile.py --model /path/to/local/Qwen3-8B --gpu 0 --output outputs/profile
```

The model directory must contain the public Qwen3-8B model and tokenizer files.
The implementation uses local files and the vLLM 0.8.5 V0 runner. Defaults cover
batch sizes 1/2/4/8 and 256-token prompts, FP16, a single GPU, eager execution,
and disabled prefix caching and chunked prefill.

Each configuration uses five warmup passes, a stabilization period, twenty
single-batch measurements and three continuous energy windows. CUDA events
measure prompt forward execution, KV writes and final-position logits. A
separate process samples GPU power through NVML and integrates each measured
window. GPU energy includes the device's idle baseline.

Outputs include `profile_raw.csv`, `profile_summary.csv` and a four-column
`prefill_profile.csv` compatible with the simulator. Reanalyze an existing run:

```bash
python profiling/analyze.py outputs/profile
```

The bundled values remain the fixed measurements used for the paper; newly
measured timings and energy depend on the GPU and software environment.
Profiling output goes under `outputs/`, which is excluded from the repository.
