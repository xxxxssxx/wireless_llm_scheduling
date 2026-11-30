"""Causal round-level HARQ scheduling with retained SNR and no request dropping."""
import heapq
from .simulator import Simulator


class InterleavedSimulator(Simulator):
    def __init__(self,*args,discipline='round_robin',age_guard_s=2.,release_feedback=True,mean_gain=None,**kwargs):
        self.discipline,self.age_guard_s=discipline,age_guard_s
        self.release_feedback,self.mean_gain=release_feedback,mean_gain
        super().__init__(*args,**kwargs)

    def complete_tx(self,req):
        slot=req.slot
        super().complete_tx(req)
        if req.status=='feedback' and self.release_feedback:
            self.active[slot]=None
            req.slot=-1
            self.ul_queue.append(req)

    def feedback_complete(self,req):
        if not self.release_feedback:
            self.active[req.slot]=None
            req.slot=-1
            self.ul_queue.append(req)
        req.status='ready'

    def select(self,slot):
        eligible=[r for r in self.ul_queue if r.status!='feedback']
        if not eligible:return None
        if self.discipline=='round_robin':return eligible[0]
        if self.discipline=='fifo_ready':return min(eligible,key=lambda r:r.request_id)
        if self.discipline=='live_edf':
            return min(eligible,key=lambda r:(self.t+self.s.tx_s+min(self.assets.tau.values())>r.t_arr+self.s.slo_s,r.request_id))
        if slot==0 and self.age_guard_s is not None:
            old=[r for r in eligible if self.t-r.t_arr>=self.age_guard_s]
            if old:return min(old,key=lambda r:r.request_id)
        def expected(r):
            # The blind-ranking ablation removes only location information from ordering.
            mu=self.assets.harmonic_mu if self.discipline=='joint_blind' else (self.mean_gain[r.row,r.col] if self.mean_gain is not None else r.mu)
            remaining=max(0.,self.s.threshold-r.gamma)*self.s.noise_w/(.2*mu)
            return self.s.tx_s+(self.s.tx_s+self.s.feedback_s)*remaining
        if self.discipline=='srpt':return min(eligible,key=lambda r:(expected(r),r.request_id))
        free=min(max(0.,g.end-self.t) if g is not None else 0. for g in self.gpus)
        def key(r):
            work=expected(r);ahead=sum(q.request_id<r.request_id for q in self.cloud)
            completion=max(work,free)+ahead*self.assets.tau[8]/(8*self.s.n_gpu)+min(self.assets.tau.values())
            return self.t+completion>r.t_arr+self.s.slo_s,work,r.request_id
        return min(eligible,key=key)

    def _advance(self):
        while self.heap:
            event=heapq.heappop(self.heap);t,_,_,kind,entity=event
            if t>=self.stop_time:break
            if kind=='wake' and entity!=self.timer_generation:continue
            self.t=t;group=[event]
            while self.heap and self.heap[0][0]==t:group.append(heapq.heappop(self.heap))
            group.sort(key=lambda x:(x[1],x[2]));changed=False
            for _,_,_,kind,entity in group:
                if kind=='boundary':self.boundary(entity)
                elif kind=='wake':changed|=entity==self.timer_generation
                elif kind=='tx_end':self.complete_tx(entity);changed=True
                elif kind=='batch_end':self.complete_batch(entity);changed=True
                elif kind=='feedback_end':self.feedback_complete(entity);changed=True
                elif kind=='arrival':
                    req=self.arrivals[entity];self.requests.append(req);self.recent.append(req.t_arr)
                    self.by_id[req.request_id]=req;self.ul_queue.append(req)
                    self.log('arrival',req.request_id)
                    if entity+1<len(self.arrivals):self.push(self.arrivals[entity+1].t_arr,3,'arrival',entity+1)
                    changed=True
            if not changed:continue
            for slot,req in enumerate(self.active):
                if req is None:
                    selected=self.select(slot)
                    if selected is None:continue
                    self.ul_queue.remove(selected)
                    if selected.t_ul_start is None:selected.t_ul_start=t
                    selected.slot=slot;selected.status='ready';self.active[slot]=selected
            if not any(r is not None and r.status=='ready' for r in self.active) and not(self.cloud and any(g is None for g in self.gpus)):
                continue
            return self.observe()
        self.t=self.stop_time;self.truncated=True;self.boundary('final')
        return self.observe()
