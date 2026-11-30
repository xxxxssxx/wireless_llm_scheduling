"""NVML sampling in a separate CPU process; all boundaries use monotonic ns."""

import csv
import time

import numpy as np
import pandas as pd
import pynvml


def hardware_info(gpu):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    _, samples = pynvml.nvmlDeviceGetSamples(
        handle, pynvml.NVML_TOTAL_POWER_SAMPLES, 0
    )
    intervals = np.diff([s.timeStamp for s in samples]) / 1000
    info = {
        "physical_gpu": gpu,
        "uuid": pynvml.nvmlDeviceGetUUID(handle),
        "name": pynvml.nvmlDeviceGetName(handle),
        "memory_gib": pynvml.nvmlDeviceGetMemoryInfo(handle).total / 2**30,
        "driver": pynvml.nvmlSystemGetDriverVersion(),
        "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000,
        "native_power_sample_interval_ms": float(np.median(intervals)),
    }
    pynvml.nvmlShutdown()
    return info


def sample_power(uuid, path, interval_ms, ready, stop, pause):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
    fields = [
        "monotonic_ns", "power_w", "total_energy_mj", "read_duration_us",
        "temperature_c", "sm_clock_mhz", "memory_used_mib", "gpu_util_pct",
    ]
    last_health = 0
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        while not stop.is_set():
            if pause.is_set():
                stop.wait(interval_ms / 1000)
                continue
            start = time.perf_counter_ns()
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
            energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            end = time.perf_counter_ns()
            if end - last_health > 1_000_000_000:
                health = [
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                    pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                    pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
                    pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                ]
                last_health = end
                file.flush()
            writer.writerow([(start + end) // 2, power, energy,
                             (end - start) / 1000, *health])
            ready.set()
            elapsed = (time.perf_counter_ns() - start) / 1e9
            stop.wait(max(0, interval_ms / 1000 - elapsed))
    pynvml.nvmlShutdown()


def integrate_windows(raw, samples, native_interval_ms):
    """Integrate measured power, with interpolated samples at both boundaries."""
    raw = raw.copy()
    times = samples.monotonic_ns.to_numpy(dtype=np.int64)
    power = samples.power_w.to_numpy()
    counters = samples.total_energy_mj.to_numpy()
    results = []
    for row in raw.itertuples():
        if row.status != "ok":
            results.append({})
            continue
        start, end = int(row.start_ns), int(row.end_ns)
        if not times[0] <= start < end <= times[-1]:
            raise ValueError("Power samples do not bracket a measurement window")
        left, right = np.searchsorted(times, [start, end])
        inside = times[left:right]
        grid = np.r_[start, inside, end]
        values = np.interp(grid, times, power)
        seconds = (grid - start) / 1e9
        energy = float(np.trapezoid(values, seconds))
        counter_j = float(np.diff(np.interp([start, end], times, counters))[0] / 1000)
        duration_ms = (end - start) / 1e6
        # Include the two bracketing samples when reporting the largest gap.
        nearby = times[max(0, left - 1):min(len(times), right + 1)]
        max_gap_ms = float(np.diff(nearby).max() / 1e6)
        results.append({
            "energy_j": energy,
            "power_w": energy / (duration_ms / 1000),
            "counter_energy_j": counter_j,
            "energy_per_batch_j": energy / row.repetitions,
            "power_samples": len(inside),
            "max_sample_gap_ms": max_gap_ms,
            "energy_low_resolution": duration_ms < 5 * native_interval_ms,
        })
    columns = ["energy_j", "power_w", "counter_energy_j", "energy_per_batch_j",
               "power_samples", "max_sample_gap_ms", "energy_low_resolution"]
    calculated = pd.DataFrame(results, index=raw.index, columns=columns)
    for column in calculated:
        raw[column] = calculated[column]
    return raw
