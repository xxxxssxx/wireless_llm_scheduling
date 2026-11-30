from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT
BATCHES = (1, 2, 4, 8)
POWERS = (0.05, 0.10, 0.15, 0.20)
EPS = 1e-12


@dataclass(frozen=True)
class Scenario:
    rho: float = 0.60
    n_gpu: int = 2
    n_uplink: int = 2
    bandwidth_hz: float = 500000.0
    spectral_efficiency: float = 1.0
    payload_bits: int = 8192
    noise_psd: float = 3.98e-21
    noise_figure_db: float = 7.0
    gain_db: float = 10.0
    feedback_s: float = 0.001
    slo_s: float = 0.5
    warmup_s: float = 60.0
    measure_s: float = 300.0
    reference_capacity: float = 40.78506311503811
    ul_energy_reference: float = 0.007278559232
    load_schedule: Tuple[Tuple[float, float], ...] = ()

    @property
    def arrival_rate(self):
        if self.load_schedule:
            total = 0.0
            schedule = list(self.load_schedule) + [(self.end, 0.)]
            for (start, rho), (end, _) in zip(schedule, schedule[1:]):
                total += max(0., min(end, self.window_end) - max(start, self.warmup_s)) * rho
            return total / self.measure_s * self.reference_capacity
        return self.rho * self.reference_capacity

    @property
    def tx_s(self):
        return self.payload_bits / (self.spectral_efficiency * self.bandwidth_hz / self.n_uplink)

    @property
    def noise_w(self):
        return self.noise_psd * 10 ** (self.noise_figure_db / 10) * self.bandwidth_hz / self.n_uplink

    @property
    def threshold(self):
        return 2 ** self.spectral_efficiency - 1

    @property
    def window_end(self):
        return self.warmup_s + self.measure_s

    @property
    def end(self):
        return self.window_end + self.slo_s


@dataclass(frozen=True)
class PolicySpec:
    name: str
    power: float = 0.2
    batch: int = 8
    wait_s: float = 0.0
    reliability: float = 0.9




@dataclass
class Request:
    request_id: int
    t_arr: float
    row: int
    col: int
    mu: float
    cv2: float
    t_ul_start: Optional[float] = None
    t_cl: Optional[float] = None
    t_pf_start: Optional[float] = None
    t_fin: Optional[float] = None
    rounds: int = 0
    gamma: float = 0.0
    ul_energy_j: float = 0.0
    pf_energy_j: float = 0.0
    batch_id: Optional[int] = None
    batch_size: int = 0
    power: float = 0.0
    slot: int = -1
    status: str = 'waiting_ul'
    event_time: float = math.inf


@dataclass
class Batch:
    batch_id: int
    gpu_id: int
    request_ids: Tuple[int, ...]
    start: float
    end: float
    energy_j: float


@dataclass(frozen=True)
class GPUView:
    gpu_id: int
    end: float
    request_ids: Tuple[int, ...] = ()
    arrival_times: Tuple[float, ...] = ()
    start: Optional[float] = None


@dataclass(frozen=True)
class Observation:
    t: float
    cloud: Tuple[Request, ...]
    active: Tuple[Request, ...]
    gpus: Tuple[GPUView, ...]
    waiting_ul: Tuple[Request, ...] = ()
    recent_arrivals: Tuple[float, float] = (0., 0.)


@dataclass
class Decision:
    powers: Dict[int, float] = field(default_factory=dict)
    batches: Dict[int, int] = field(default_factory=dict)
    wakes: Dict[int, float] = field(default_factory=dict)
    power_targets: Dict[int, Tuple[float, int]] = field(default_factory=dict)


@dataclass
class RunResult:
    scenario: Scenario
    spec: PolicySpec
    seed: int
    requests: List[Request]
    batches: List[Batch]
    events: List[tuple]
    boundaries: dict
    snapshots: List[dict]
    runtime_s: float
    decisions: int


@dataclass
class StepResult:
    observation: Observation
    reward_events: List[Tuple[float, int, float, float]]
    elapsed_s: float
    truncated: bool




