from __future__ import annotations

import bisect
import heapq
import math
import time
import copy
from collections import deque
from dataclasses import asdict

from .model import Batch, EPS, GPUView, Observation, RunResult, StepResult
from .control import TimeoutPolicy


EVENT_FIELDS = ('time', 'kind', 'request_id', 'batch_id', 'resource', 'power_w',
                'batch_size', 'ul_energy_j', 'pf_energy_j', 'value')


class Simulator:
    def __init__(self, scenario, spec, seed, assets, requests=None, gain_draw=None, snapshots=False,
                 policy=None, record=True, stop_time=None):
        self.s, self.spec, self.seed, self.assets = scenario, spec, seed, assets
        self.policy = policy if policy is not None else TimeoutPolicy(scenario, spec, assets)
        if requests is None or gain_draw is None:
            raise ValueError("Supply the paper workload and Rayleigh fading callback")
        self.input_requests = requests
        self.gain_draw = gain_draw
        self.capture_snapshots = snapshots
        self.record = record
        self.stop_time = scenario.end if stop_time is None else stop_time
        self.initialized = False

    def reset(self):
        self.arrivals = copy.deepcopy(self.input_requests)
        self.requests = []
        self.by_id = {}
        self.batches = []
        self.events = []
        self.boundaries = {}
        self.snapshots = []
        self.ul_queue = deque()
        self.cloud = []
        self.active = [None] * self.s.n_uplink
        self.gpus = [None] * self.s.n_gpu
        self.heap = []
        self.serial = 0
        self.timer_generation = 0
        self.decisions = 0
        self.sample_counter = 0
        self.t = 0.0
        self.recent = deque()
        self.reward_events = []
        self.truncated = False
        self.started_at = time.perf_counter()
        self.initialized = True
        for label, t in [('start', self.s.warmup_s), ('end', self.s.window_end)]:
            self.push(t, -1, 'boundary', label)
        if self.arrivals:
            self.push(self.arrivals[0].t_arr, 3, 'arrival', 0)
        return self._advance()

    def push(self, t, priority, kind, entity):
        self.serial += 1
        heapq.heappush(self.heap, (t, priority, self.serial, kind, entity))

    def log(self, kind, request_id=-1, batch_id=-1, resource=-1, power=0., size=0, ul=0., pf=0., value=0.):
        if self.record:
            self.events.append((self.t, kind, request_id, batch_id, resource, power, size, ul, pf, value))

    def boundary(self, label):
        pending = [r for r in self.requests if r.t_fin is None]
        self.boundaries[label] = {
            'time': self.t,
            'inventory_ul_j': math.fsum(r.ul_energy_j for r in pending),
            'inventory_pf_j': math.fsum(b.energy_j for b in self.gpus if b is not None),
            'waiting_ul': len(self.ul_queue), 'active_ul': sum(r is not None for r in self.active),
            'waiting_cloud': len(self.cloud),
            'running_requests': sum(len(b.request_ids) for b in self.gpus if b is not None),
            'backlog': len(pending),
            'overdue_pending': sum(self.t > r.t_arr + self.s.slo_s for r in pending),
        }

    def observe(self):
        views = []
        for i, batch in enumerate(self.gpus):
            if batch is None:
                views.append(GPUView(i, self.t))
            else:
                views.append(GPUView(i, batch.end, batch.request_ids,
                                     tuple(self.by_id[j].t_arr for j in batch.request_ids), batch.start))
        while self.recent and self.recent[0] < self.t - 5.:
            self.recent.popleft()
        rates = (sum(t >= self.t - 1. for t in self.recent) / min(max(self.t, EPS), 1.),
                 len(self.recent) / min(max(self.t, EPS), 5.))
        return Observation(self.t, tuple(self.cloud), tuple(r for r in self.active if r is not None),
                           tuple(views), tuple(self.ul_queue), rates)

    def complete_tx(self, req):
        energy = req.power * self.s.tx_s
        gain = self.gain_draw(req.request_id, req.rounds)
        req.gamma += req.power * gain / self.s.noise_w
        req.ul_energy_j += energy
        self.reward_events.append((self.t, 0, energy, 0.))
        self.log('tx_end', req.request_id, resource=req.slot, power=req.power, ul=energy, value=req.gamma)
        if req.gamma >= self.s.threshold:
            req.t_cl = self.t
            req.status = 'waiting_cloud'
            self.active[req.slot] = None
            index = bisect.bisect_left([r.request_id for r in self.cloud], req.request_id)
            self.cloud.insert(index, req)
            self.log('upload_complete', req.request_id, resource=req.slot)
        else:
            req.status = 'feedback'
            req.event_time = self.t + self.s.feedback_s
            self.push(req.event_time, 2, 'feedback_end', req)

    def complete_batch(self, batch):
        passed = 0
        for request_id in batch.request_ids:
            req = self.by_id[request_id]
            req.t_fin = self.t
            req.status = 'finished'
            passed += self.t - req.t_arr <= self.s.slo_s + EPS
            self.log('request_complete', request_id, batch.batch_id, batch.gpu_id,
                     size=len(batch.request_ids), value=self.t - req.t_arr)
        self.gpus[batch.gpu_id] = None
        self.reward_events.append((self.t, passed, 0., 0.))
        self.log('batch_end', batch_id=batch.batch_id, resource=batch.gpu_id, size=len(batch.request_ids))

    def apply(self, decision):
        for gpu_id in sorted(decision.batches):
            b = decision.batches[gpu_id]
            assert self.gpus[gpu_id] is None and b <= len(self.cloud)
            selected = self.cloud[:b]
            del self.cloud[:b]
            batch = Batch(len(self.batches), gpu_id, tuple(r.request_id for r in selected),
                          self.t, self.t + self.assets.tau[b], self.assets.energy[b])
            self.batches.append(batch)
            self.gpus[gpu_id] = batch
            for r in selected:
                r.t_pf_start, r.batch_id, r.batch_size = self.t, batch.batch_id, b
                r.pf_energy_j = batch.energy_j / b
                r.status = 'prefill'
            self.log('batch_start', batch_id=batch.batch_id, resource=gpu_id, size=b, pf=batch.energy_j)
            self.reward_events.append((self.t, 0, 0., batch.energy_j))
            self.push(batch.end, 1, 'batch_end', batch)

        for slot, power in decision.powers.items():
            req = self.active[slot]
            assert req.status == 'ready' and 0.05 <= power <= 0.2
            req.power, req.status = power, 'tx'
            req.rounds += 1
            req.event_time = self.t + self.s.tx_s
            self.log('tx_start', req.request_id, resource=slot, power=power, value=req.rounds)
            self.push(req.event_time, 0, 'tx_end', req)

        self.timer_generation += 1
        if decision.wakes:
            wake = min(decision.wakes.values())
            assert wake > self.t + EPS
            self.push(wake, 4, 'wake', self.timer_generation)

    def _advance(self):
        while self.heap:
            event = heapq.heappop(self.heap)
            t, _, _, kind, entity = event
            if t >= self.stop_time:
                break
            if kind == 'wake' and entity != self.timer_generation:
                continue
            self.t = t
            group = [event]
            while self.heap and self.heap[0][0] == t:
                group.append(heapq.heappop(self.heap))
            group.sort(key=lambda x: (x[1], x[2]))
            changed = False
            for _, _, _, kind, entity in group:
                if kind == 'boundary':
                    self.boundary(entity)
                elif kind == 'wake':
                    changed |= entity == self.timer_generation
                elif kind == 'tx_end':
                    self.complete_tx(entity)
                    changed = True
                elif kind == 'batch_end':
                    self.complete_batch(entity)
                    changed = True
                elif kind == 'feedback_end':
                    entity.status = 'ready'
                    changed = True
                elif kind == 'arrival':
                    req = self.arrivals[entity]
                    self.requests.append(req)
                    self.recent.append(req.t_arr)
                    self.by_id[req.request_id] = req
                    self.ul_queue.append(req)
                    self.log('arrival', req.request_id)
                    if entity + 1 < len(self.arrivals):
                        self.push(self.arrivals[entity + 1].t_arr, 3, 'arrival', entity + 1)
                    changed = True
            if not changed:
                continue
            for slot, req in enumerate(self.active):
                if req is None and self.ul_queue:
                    req = self.ul_queue.popleft()
                    req.t_ul_start, req.slot, req.status = t, slot, 'ready'
                    self.active[slot] = req
            if not any(r is not None and r.status == 'ready' for r in self.active) and not (self.cloud and any(g is None for g in self.gpus)):
                continue
            return self.observe()
        self.t = self.stop_time
        self.truncated = True
        self.boundary('final')
        return self.observe()

    def step(self, decision):
        action_time = self.t
        self.reward_events = []
        self.decisions += 1
        self.apply(decision)
        obs = self._advance()
        return StepResult(obs, self.reward_events, self.t - action_time, self.truncated)

    def result(self):
        return RunResult(self.s, self.spec, self.seed, self.requests, self.batches, self.events,
                         self.boundaries, self.snapshots, time.perf_counter() - self.started_at, self.decisions)

    def run(self):
        obs = self.reset()
        while not self.truncated:
            decision = self.policy.decide(obs)
            if self.capture_snapshots and self.s.warmup_s <= self.t < self.s.window_end:
                self.sample_counter += 1
                if self.sample_counter % 20 == 0 and len(self.snapshots) < 100:
                    self.snapshots.append({'observation': asdict(obs), 'decision': asdict(decision)})
            obs = self.step(decision).observation
        return self.result()
