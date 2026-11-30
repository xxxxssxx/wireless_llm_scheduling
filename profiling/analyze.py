"""Summarize V100 prefill latency and energy measurements."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def statistics(values, prefix, unit):
    values = values.dropna()
    return {
        f"{prefix}_mean_{unit}": values.mean(),
        f"{prefix}_std_{unit}": values.std(ddof=1),
        f"{prefix}_p50_{unit}": values.quantile(0.50, interpolation="linear"),
        f"{prefix}_p95_{unit}": values.quantile(0.95, interpolation="linear"),
    }


def summarize(raw, statuses):
    rows = []
    for status in statuses.itertuples():
        group = raw[(raw.batch_size == status.batch_size) &
                    (raw.prompt_length == status.prompt_length) &
                    (raw.status == "ok")]
        single = group[group.kind == "single"]
        sustained = group[group.kind == "sustained"]
        row = {
            "batch_size": status.batch_size, "prompt_length": status.prompt_length,
            "status": status.status, "error": status.error,
            "n_trials": len(single), "n_sustained_windows": len(sustained),
            **statistics(single.latency_ms, "latency", "ms"),
            **statistics(single.wall_ms, "wall", "ms"),
            **statistics(single.energy_j, "energy", "j"),
            **statistics(single.power_w, "power", "w"),
            "low_resolution_trials": single.energy_low_resolution.sum(),
            "max_sample_gap_ms": group.max_sample_gap_ms.max(),
            "sustained_energy_mean_j": np.nan,
        }
        if len(sustained):
            count = sustained.repetitions.sum()
            row.update({
                "sustained_energy_mean_j": sustained.energy_j.sum() / count,
                "sustained_energy_window_std_j": sustained.energy_per_batch_j.std(ddof=1),
                "sustained_counter_energy_mean_j": sustained.counter_energy_j.sum() / count,
                "sustained_power_mean_w": sustained.energy_j.sum() /
                                          (sustained.wall_ms.sum() / 1000),
                "sustained_latency_mean_ms": sustained.latency_ms.sum() / count,
                "sustained_repetitions": count,
                "sustained_counter_difference_pct": (
                    sustained.counter_energy_j.sum() / sustained.energy_j.sum() - 1) * 100,
            })
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["batch_size", "prompt_length"])
    summary["tokens_per_second"] = (
        summary.batch_size * summary.prompt_length / (summary.latency_mean_ms / 1000))
    if "sustained_latency_mean_ms" in summary:
        summary["sustained_over_single_latency"] = (
            summary.sustained_latency_mean_ms / summary.latency_mean_ms)
        summary["sustained_vs_single_energy_pct"] = (
            summary.sustained_energy_mean_j / summary.energy_mean_j - 1) * 100
    return summary


def analyze(output):
    output = Path(output)
    raw = pd.read_csv(output / 'profile_raw.csv', dtype={'energy_low_resolution': 'boolean'})
    statuses = pd.read_csv(output / 'config_status.csv')
    summary = summarize(raw, statuses)
    summary.to_csv(output / 'profile_summary.csv', index=False, float_format='%.6f')
    summary[['batch_size','prompt_length','latency_mean_ms','energy_mean_j']].to_csv(
        output / 'prefill_profile.csv', index=False, float_format='%.6f')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    analyze(parser.parse_args().results)
