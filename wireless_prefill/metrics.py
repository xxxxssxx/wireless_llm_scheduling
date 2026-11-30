from __future__ import annotations

import math
import numpy as np

from .model import EPS


def summarize(requests, batches, events, boundaries, scenario, pf_reference):
    """Works with record dictionaries so exported data can be independently summarized."""
    lo, hi = scenario.warmup_s, scenario.window_end
    served = [r for r in requests if r['t_fin'] is not None and lo <= r['t_fin'] < hi]
    arrived = [r for r in requests if lo <= r['t_arr'] < hi]
    latency = np.array([r['t_fin'] - r['t_arr'] for r in served])
    count = len(served)
    passed = sum(x <= scenario.slo_s + EPS for x in latency)
    cohort_passed = sum(r['t_fin'] is not None and r['t_fin'] - r['t_arr'] <= scenario.slo_s + EPS for r in arrived)
    ul = math.fsum(r['ul_energy_j'] for r in served)
    pf = math.fsum(r['pf_energy_j'] for r in served)
    event_ul = math.fsum(e['ul_energy_j'] for e in events if lo <= e['time'] < hi)
    event_pf = math.fsum(e['pf_energy_j'] for e in events if lo <= e['time'] < hi)
    start, end = boundaries['start'], boundaries['end']
    gpu_busy = math.fsum(max(0., min(b['end'], hi) - max(b['start'], lo)) for b in batches)
    launched = [b for b in batches if lo <= b['start'] < hi]
    sizes = [len(b['request_ids']) for b in launched]
    stats = {
        'n_arrivals': len(arrived), 'n_served': count, 'n_slo_completed': passed,
        'cohort_slo_count': cohort_passed,
        'throughput': count / scenario.measure_s,
        'effective_throughput': passed / scenario.measure_s,
        'slo_ratio': cohort_passed / len(arrived) if arrived else None,
        'normalized_throughput': passed / scenario.measure_s / scenario.arrival_rate,
        'ttft_mean_s': float(latency.mean()) if count else None,
        'ttft_p95_s': float(np.quantile(latency, .95)) if count else None,
        'ttft_p99_s': float(np.quantile(latency, .99)) if count else None,
        'ul_energy_mean_j': ul / count if count else None,
        'pf_energy_mean_j': pf / count if count else None,
        'gpu_utilization': gpu_busy / (scenario.measure_s * scenario.n_gpu),
        'mean_batch_size': float(np.mean(sizes)) if sizes else None,
        'n_batches': len(sizes), 'backlog_start': start['backlog'], 'backlog_end': end['backlog'],
        'backlog_change': end['backlog'] - start['backlog'],
        'ul_completed_energy_j': ul, 'pf_completed_energy_j': pf,
        'ul_event_energy_j': event_ul, 'pf_event_energy_j': event_pf,
        'ul_inventory_change_j': end['inventory_ul_j'] - start['inventory_ul_j'],
        'pf_inventory_change_j': end['inventory_pf_j'] - start['inventory_pf_j'],
        'unfinished_at_window_end': end['backlog'], 'overdue_at_window_end': end['overdue_pending'],
        'cohort_unfinished_at_followup': sum(r['t_fin'] is None for r in arrived),
    }
    for name, a, b in [('ul_wait', 't_ul_start', 't_arr'), ('upload', 't_cl', 't_ul_start'),
                       ('cloud_wait', 't_pf_start', 't_cl'), ('prefill', 't_fin', 't_pf_start')]:
        values = np.array([r[a] - r[b] for r in served])
        stats[name + '_mean_s'] = float(values.mean()) if count else None
        tail = latency >= np.quantile(latency, .99) if count else []
        stats[name + '_ttft_tail1_mean_s'] = float(values[tail].mean()) if count else None
    for b in (1, 2, 4, 8):
        stats['batch_count_' + str(b)] = sizes.count(b)
    stats['ul_balance_residual_j'] = event_ul - ul - stats['ul_inventory_change_j']
    stats['pf_balance_residual_j'] = event_pf - pf - stats['pf_inventory_change_j']
    stats['utility'] = (stats['normalized_throughput'] - .05 * ul / count / scenario.ul_energy_reference
                        - .05 * pf / count / pf_reference) if count else None
    return stats
