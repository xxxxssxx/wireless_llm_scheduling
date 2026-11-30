"""Run Qwen3 pure prefill profiling through the pinned vLLM 0.8.5 V0 runner."""

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from datetime import datetime
from datetime import timezone

import numpy as np
import pandas as pd

from telemetry import hardware_info, integrate_windows, sample_power


BATCHES = [1, 2, 4, 8]
LENGTHS = [256]
RAW_FIELDS = [
    "batch_size", "prompt_length", "kind", "iteration", "repetitions",
    "status", "error", "start_ns", "end_ns", "latency_ms", "wall_ms",
]
STATUS_FIELDS = ["batch_size", "prompt_length", "status", "stage", "error"]


def append_csv(path, fields, row):
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob('*.py'))}


def capture_batch(llm, runner, tokenizer, batch, length):
    """Get a real, single-step scheduled prefill, then verify an exact replay."""
    from vllm import SamplingParams

    ids = tokenizer.encode(
        "A language model processes the entire prompt before predicting its "
        "next token. This experiment measures inference on a single GPU. " * 1000,
        add_special_tokens=False,
    )[:length]
    assert len(ids) == length
    captured = []
    original = runner.execute_model

    def capture(model_input, *args, **kwargs):
        meta = model_input.attn_metadata
        actual = (meta.num_prefills, meta.num_prefill_tokens, meta.num_decode_tokens)
        assert actual == (batch, batch * length, 0), f"Split/mixed batch: {actual}"
        assert model_input.query_lens == model_input.seq_lens == [length] * batch
        assert not meta.context_lens_tensor.any().item()
        captured.append(model_input)
        return original(model_input, *args, **kwargs)

    runner.execute_model = capture
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": ids.copy()} for _ in range(batch)],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True,
                           detokenize=False),
            use_tqdm=False,
        )
    finally:
        runner.execute_model = original
    assert len(captured) == 1 and len(outputs) == batch
    assert all(len(o.prompt_token_ids) == length for o in outputs)
    expected = [o.outputs[0].token_ids[0] for o in outputs]
    return captured[0], expected, hashlib.sha256(
        np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def worker(args, configs, output, pause):
    # Set these before importing torch/vLLM, including in spawned children.
    os.environ.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "VLLM_USE_V1": "0", "VLLM_ATTENTION_BACKEND": "XFORMERS",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
    })
    import torch
    import pynvml
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.forward_context import set_forward_context

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.ones(1, device="cuda")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    assert os.getpid() in [
        p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    ], "CUDA device does not match the requested physical GPU"
    pynvml.nvmlShutdown()
    assert torch.cuda.get_device_capability(0) == (7, 0), "Expected a V100"

    engine_config = dict(
        model=args.model, tokenizer=args.model, dtype="float16",
        tensor_parallel_size=1, max_model_len=max(args.lengths) + 1,
        max_num_seqs=max(args.batches),
        max_num_batched_tokens=max(max(args.batches) * max(args.lengths),
                                  max(args.lengths) + 1),
        gpu_memory_utilization=0.9, enforce_eager=True,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        disable_async_output_proc=True, cpu_offload_gb=0, swap_space=0,
        seed=args.seed,
    )
    llm = LLM(**engine_config)
    runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    packages = ["torch", "vllm", "xformers", "transformers", "huggingface-hub",
                "numpy", "pandas", "matplotlib", "nvidia-ml-py"]
    software = {
        "python": sys.version, "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "torch_cuda": torch.version.cuda,
        "cuda_visible_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "cpu_threads": torch.get_num_threads(), "engine": {**engine_config, "model": "Qwen/Qwen3-8B", "tokenizer": "Qwen/Qwen3-8B"},
        "model_config_sha256": hashlib.sha256(
            (Path(args.model) / "config.json").read_bytes()).hexdigest(),
        "model_id": "Qwen/Qwen3-8B",
        "model_architecture": json.loads(
            (Path(args.model) / "config.json").read_text()),
    }
    write_json(output / "software.json", software)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def timed(call, count=1):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        events[0].record()
        for _ in range(count):
            call()
        events[1].record()
        events[1].synchronize()
        end = time.perf_counter_ns()
        return dict(start_ns=start, end_ns=end,
                    latency_ms=events[0].elapsed_time(events[1]),
                    wall_ms=(end - start) / 1e6)

    for index, (batch, length) in enumerate(configs):
        base = dict(batch_size=batch, prompt_length=length)
        stage = "capture"
        try:
            torch.cuda.empty_cache()  # Release allocations from the previous shape.
            inputs, expected, prompt_hash = capture_batch(
                llm, runner, tokenizer, batch, length)

            @torch.inference_mode()
            def prefill():
                # Cache slots remain allocated; context length is zero, and
                # every prompt token is recomputed and written on every call.
                runner.attn_state.begin_forward(inputs)
                with set_forward_context(inputs.attn_metadata,
                                         runner.vllm_config, inputs.virtual_engine):
                    hidden = runner.model(input_ids=inputs.input_tokens,
                                          positions=inputs.input_positions)
                return runner.model.compute_logits(hidden, inputs.sampling_metadata)

            assert prefill().argmax(-1).tolist() == expected, "Replay mismatch"
            write_json(output / f"batch_B{batch}_L{length}.json", {
                **base, "num_prefills": batch, "num_prefill_tokens": batch * length,
                "num_decode_tokens": 0, "context_length": 0,
                "prompt_ids_sha256": prompt_hash, "replay_matches_vllm": True,
            })
            stage = "warmup"
            for _ in range(args.warmup):
                timed(prefill)
            deadline = time.perf_counter() + 2
            while time.perf_counter() < deadline:
                timed(prefill)

            if index == 0:
                # A/B/A comparison after clock/power warmup. Not part of raw trials.
                on_before = [timed(prefill)["latency_ms"] for _ in range(10)]
                pause.set()
                time.sleep(0.05)
                off = [timed(prefill)["latency_ms"] for _ in range(20)]
                pause.clear()
                time.sleep(0.05)
                on_after = [timed(prefill)["latency_ms"] for _ in range(10)]
                on_ms, off_ms = map(float, (
                    np.median(on_before + on_after), np.median(off)))
                write_json(output / "sampler_check.json", {
                    **base, "sampler_on_median_ms": on_ms,
                    "sampler_off_median_ms": off_ms,
                    "difference_pct": 100 * (on_ms / off_ms - 1),
                })
            stage = "trial"
            latencies = []
            for iteration in range(args.repeats):
                measured = timed(prefill)
                latencies.append(measured["latency_ms"])
                append_csv(output / "profile_raw.csv", RAW_FIELDS, {
                    **base, "kind": "single", "iteration": iteration,
                    "repetitions": 1, "status": "ok", "error": "", **measured,
                })

            stage = "energy_window"
            # Warm the sustained workload separately; no synchronization per batch.
            count = max(1, math.ceil(2000 / np.median(latencies)))
            timed(prefill, count)
            count = max(1, math.ceil(args.energy_window_seconds * 1000 /
                                    np.median(latencies)))
            window_times = []
            for iteration in range(args.energy_windows):
                measured = timed(prefill, count)
                append_csv(output / "profile_raw.csv", RAW_FIELDS, {
                    **base, "kind": "sustained", "iteration": iteration,
                    "repetitions": count, "status": "ok", "error": "", **measured,
                })
                window_times.append(measured["wall_ms"] / count)
                count = max(1, math.ceil(args.energy_window_seconds * 1000 /
                                        window_times[-1]))
            if args.trace and index == 0:
                stage = "trace"
                with torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]) as trace:
                    with torch.profiler.record_function("prefill.forward_and_logits"):
                        prefill()
                    torch.cuda.synchronize()
                trace.export_chrome_trace(str(output / "prefill_trace.json"))
            append_csv(output / "config_status.csv", STATUS_FIELDS, {
                **base, "status": "ok", "stage": "complete", "error": "",
            })
            print(f"B={batch:2d} L={length:4d}: "
                  f"{np.mean(latencies):8.2f} ms; "
                  f"{args.repeats} trials, {args.energy_windows} energy windows",
                  flush=True)
        except Exception as error:
            traceback.print_exc()
            message = f"{type(error).__name__}: {error}"
            append_csv(output / "profile_raw.csv", RAW_FIELDS, {
                **base, "kind": "failure", "status": "failed", "error": message,
            })
            append_csv(output / "config_status.csv", STATUS_FIELDS, {
                **base, "status": "failed", "stage": stage, "error": message,
            })
            # A fresh CUDA/engine process handles the remaining configurations.
            return
    cleanup_dist_env_and_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", required=True, help="Local Qwen3-8B model directory")
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    parser.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--energy-windows", type=int, default=3)
    parser.add_argument("--energy-window-seconds", type=float, default=5)
    parser.add_argument("--poll-ms", type=float, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batches + args.lengths) < 1 or min(
            args.warmup, args.repeats, args.energy_windows) < 1:
        parser.error("Batch sizes, lengths and repeat counts must be positive")
    if min(args.poll_ms, args.energy_window_seconds) <= 0:
        parser.error("Sampling/window intervals must be positive")
    now = datetime.now(timezone.utc)
    output = args.output or Path("results") / now.strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    args.model = str(Path(args.model).resolve())
    configs = list(itertools.product(args.batches, args.lengths))
    original_sources = source_hashes()
    metadata = {
        "started_at": now.isoformat(), "hardware": hardware_info(args.gpu),
        "arguments": {k: v for k, v in vars(args).items() if k not in ("model", "output")},
        "latency_scope": "prompt forward + KV writes + final-position logits",
        "excluded": ["scheduler", "input preparation", "sampling", "decode",
                     "model loading", "initialization", "warmup"],
        "clock": "time.perf_counter_ns, shared monotonic clock across processes",
        "precision_change": "FP16 replaces BF16; V100 has no native BF16",
        "source_hashes_before": original_sources,
        "implementation_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    sampler_uuid = metadata["hardware"].pop("uuid")
    write_json(output / "environment.json", metadata)
    context = mp.get_context("spawn")
    ready, stop, pause = (context.Event() for _ in range(3))
    sampler = context.Process(target=sample_power, args=(
        sampler_uuid, output / "power_samples.csv",
        args.poll_ms, ready, stop, pause))
    sampler.start()
    if not ready.wait(20):
        stop.set()
        sampler.join()
        raise RuntimeError("NVML sampler failed to start")
    try:
        remaining = configs
        while remaining:
            process = context.Process(target=worker, args=(args, remaining, output, pause))
            process.start()
            process.join()
            status_path = output / "config_status.csv"
            if not status_path.exists():
                raise RuntimeError(f"Worker failed during initialization: exit {process.exitcode}")
            statuses = pd.read_csv(status_path)
            completed = set(zip(statuses.batch_size, statuses.prompt_length))
            todo = [cell for cell in configs if cell not in completed]
            if len(todo) == len(remaining):
                raise RuntimeError(f"Worker stopped without completing a configuration: {process.exitcode}")
            remaining = todo
    finally:
        time.sleep(0.05)  # Obtain samples after the last measured boundary.
        stop.set()
        sampler.join()
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        metadata["source_files_unchanged"] = original_sources == source_hashes()
        write_json(output / "environment.json", metadata)
    samples = pd.read_csv(output / "power_samples.csv")
    raw = integrate_windows(pd.read_csv(output / "profile_raw.csv"), samples,
                            metadata["hardware"]["native_power_sample_interval_ms"])
    raw = raw.astype({"start_ns": "Int64", "end_ns": "Int64"})
    raw.to_csv(output / "profile_raw.csv", index=False, float_format="%.9g")
    from analyze import analyze
    analyze(output)
    print(f"Results: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
