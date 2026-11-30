"""Power and batching rules used in the paper."""
from dataclasses import dataclass, replace
import math
import time
import numpy as np
from .model import BATCHES, POWERS, EPS, Decision

@dataclass(frozen=True)
class ControlSpec:
    name: str
    power: float = .2
    batch: int = 8
    wait_s: float = .02
    q: float = .95
    guard: bool = True
    kappa: float = .5
    beta: float = .5
    particles: int = 8
    horizon_s: float = .5


def floor_batch(n):
    return 1 << (int(n).bit_length()-1)


class ChannelBelief:
    """Location-aware statistics, or a calibrated 128-bin exponential mixture."""
    def __init__(self,scenario,assets,blind=False):
        self.s,self.blind = scenario,blind
        logs=np.log(assets.mu)
        edges=np.linspace(logs.min(),logs.max()+1e-12,129)
        bins=np.clip(np.searchsorted(edges,logs,side='right')-1,0,127)
        counts=np.bincount(bins,minlength=128)
        inverse=np.bincount(bins,weights=1/assets.mu,minlength=128)
        valid=counts>0
        self.nodes=counts[valid]/inverse[valid]
        self.prior=counts[valid]/counts.sum()
        self.cumulative=np.cumsum(self.prior)
        self.history={}

    def observe(self,obs):
        if not self.blind:return
        for r in obs.active:
            completed=r.rounds-int(r.status=='tx')
            n,total,old_gamma,_=self.history.get(r.request_id,(0,0.,0.,self.prior))
            if completed>n:
                # Every new round requires a control call, so no completed round is skipped.
                assert completed==n+1 and r.power>0
                total+=(r.gamma-old_gamma)*self.s.noise_w/r.power
                logw=np.log(self.prior)-completed*np.log(self.nodes)-total/self.nodes
                weights=np.exp(logw-logsumexp(logw))
                self.history[r.request_id]=(completed,total,r.gamma,weights)

    def weights(self,req):
        return self.history.get(req.request_id,(0,0.,0.,self.prior))[3]

    def success(self,req,power):
        residual=max(0.,self.s.threshold-req.gamma)*self.s.noise_w/power
        if self.blind:return float(np.dot(self.weights(req),np.exp(-residual/self.nodes)))
        return math.exp(-residual/req.mu)

    def reliable_power(self,req,q):
        return next((p for p in POWERS if self.success(req,p)>=q),POWERS[-1])

    def sample(self,req,rng,n):
        if not self.blind:return np.full(n,req.mu)
        return self.nodes[np.searchsorted(np.cumsum(self.weights(req)),rng.random(n)).clip(max=len(self.nodes)-1)]

    def sample_global(self,rng,shape):
        return self.nodes[np.searchsorted(self.cumulative,rng.random(shape)).clip(max=len(self.nodes)-1)]

    def inverse_mean(self,req):
        return float(np.dot(self.weights(req),1/self.nodes)) if self.blind else 1/req.mu


def reference_batch(t,queue,spec,tau):
    """Queue entries are (end-to-end deadline, cloud arrival time), in source order."""
    if not queue:return 0,math.inf
    ready=floor_batch(min(spec.batch,len(queue)))
    if spec.guard:
        safe=[b for b in BATCHES if b<=ready and t+tau[b]<=queue[0][0]+EPS]
        if not safe:return ready,math.inf
        ready=safe[-1]
        if ready<floor_batch(min(spec.batch,len(queue))):return ready,math.inf
    if len(queue)>=spec.batch:return ready,math.inf
    limit=min(r[1] for r in queue)+spec.wait_s
    if spec.guard:
        bigger=next((b for b in BATCHES if ready<b<=spec.batch),None)
        if bigger is not None:limit=min(limit,queue[0][0]-tau[bigger])
    return (ready,math.inf) if t+EPS>=limit else (0,limit)


class RuleController:
    def __init__(self,scenario,spec,assets):
        self.s,self.spec,self.assets=scenario,spec,assets
        self.belief=ChannelBelief(scenario,assets)
        self.times=[]

    def decide(self,obs):
        started=time.perf_counter();d=Decision()
        for r in obs.active:
            if r.status!='ready':continue
            if self.spec.name=='greedy':p=.2
            elif self.spec.name=='fixed':p=self.spec.power
            elif self.spec.guard and obs.t>=r.t_arr+self.s.slo_s:p=.2
            else:p=self.belief.reliable_power(r,self.spec.q)
            d.powers[r.slot]=p
        idle=[g for g in obs.gpus if not g.request_ids]
        queue=[(r.t_arr+self.s.slo_s,r.t_cl) for r in obs.cloud] if idle else []
        for g in idle:
            if self.spec.name=='greedy':b,w=(floor_batch(min(8,len(queue))),math.inf) if queue else (0,math.inf)
            else:b,w=reference_batch(obs.t,queue,self.spec,self.assets.tau)
            if b:d.batches[g.gpu_id]=b;del queue[:b]
            elif math.isfinite(w):d.wakes[g.gpu_id]=w
        self.times.append(time.perf_counter()-started)
        return d


class ObservedRule(RuleController):
    """Only the observation uses the imperfect CKM; propagation always uses true gains."""
    def __init__(self,s,spec,a,mean_gain):
        super().__init__(s,ControlSpec('ckm',q=spec.q,batch=spec.batch,wait_s=spec.wait_s,guard=spec.guard),a)
        self.mean_gain=mean_gain

    def decide(self,obs):
        if self.mean_gain is not None:
            obs=replace(obs,active=tuple(replace(r,mu=float(self.mean_gain[r.row,r.col])) for r in obs.active))
        return super().decide(obs)


class TimeoutPolicy:
    """Fixed-power, request-reserved FIFO policy for the motivation experiment."""
    def __init__(self, scenario, spec, assets):
        self.s, self.spec, self.assets = scenario, spec, assets

    def decide(self, obs):
        decision = Decision()
        queue = list(obs.cloud)
        for gpu in obs.gpus:
            if gpu.request_ids or not queue:
                continue
            ready = floor_batch(min(self.spec.batch, len(queue)))
            wake = min(r.t_cl for r in queue) + self.spec.wait_s
            if len(queue) >= self.spec.batch or obs.t + EPS >= wake:
                decision.batches[gpu.gpu_id] = ready
                del queue[:ready]
            else:
                decision.wakes[gpu.gpu_id] = wake
        for request in obs.active:
            if request.status == 'ready':
                decision.powers[request.slot] = self.spec.power
        return decision
