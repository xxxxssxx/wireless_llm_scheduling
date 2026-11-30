"""Time-weighted queues, regional outcomes, and seed-level intervals."""
import math
from dataclasses import asdict
import numpy as np
from scipy.stats import t as student_t
from .model import EPS
from .metrics import summarize
from .simulator import EVENT_FIELDS

def weighted_quantile(values,weights,q):
    order=np.argsort(values)
    values=np.asarray(values)[order];weights=np.asarray(weights)[order]
    return float(values[np.searchsorted(np.cumsum(weights),q*np.sum(weights),side='left')])


def mechanism_metrics(result,latent,assets):
    s=result.scenario
    lo,hi=s.warmup_s,s.window_end
    upstream=cloud=busy=0
    last=0.;levels=[];durations=[];starved=0.;idle_area=0.;up_area=0.
    def interval(end):
        nonlocal last,starved,idle_area,up_area
        duration=max(0.,min(end,hi)-max(last,lo))
        if duration:
            levels.append(cloud);durations.append(duration)
            starved+=duration*(busy==0 and upstream>0)
            idle_area+=duration*(s.n_gpu-busy)
            up_area+=duration*upstream
        last=end
    for event in result.events:
        t,kind,rid,bid,resource,power,size,*_=event
        if t>hi:
            interval(hi)
            break
        interval(t)
        if kind=='arrival':upstream+=1
        elif kind=='upload_complete':upstream-=1;cloud+=1
        elif kind=='batch_start':cloud-=size;busy+=1
        elif kind=='batch_end':busy-=1
        assert upstream>=0 and cloud>=0 and 0<=busy<=s.n_gpu
    else:interval(hi)
    cloud_times=sorted(r.t_cl for r in result.requests if r.t_cl is not None and lo<=r.t_cl<hi)
    gaps=np.diff(cloud_times)
    cohort=[r for r in latent if lo<=r['t_arr']<hi]
    service=np.array([r['required_service_s'] for r in cohort])
    rounds=np.array([r['required_rounds'] for r in cohort])
    stats={'cloud_queue_time_mean':float(np.average(levels,weights=durations)),
           'cloud_queue_time_p95':weighted_quantile(levels,durations,.95),
           'cloud_queue_max':int(max(levels)), 'uplink_pending_time_mean':up_area/s.measure_s,
           'gpu_all_idle_upstream_pending_fraction':starved/s.measure_s,
           'gpu_idle_fraction':idle_area/(s.measure_s*s.n_gpu),
           'cloud_interarrival_cv':float(np.std(gaps)/np.mean(gaps)),
           'cohort_required_service_mean_s':float(service.mean()),
           'cohort_required_service_p95_s':float(np.quantile(service,.95)),
           'cohort_required_service_p99_s':float(np.quantile(service,.99)),
           'cohort_required_service_cv2':float(service.var()/service.mean()**2),
           'cohort_required_rounds_mean':float(rounds.mean()),
           'cohort_retransmission_fraction':float(np.mean(rounds>1))}
    for width in (.1,.5,1.):
        counts,_=np.histogram(cloud_times,bins=np.arange(lo,hi+width/2,width))
        stats[f'cloud_arrival_fano_{width:g}s']=float(counts.var(ddof=1)/counts.mean())
    return stats


def interval(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    half=float(student_t.ppf(.975,len(values)-1)*values.std(ddof=1)/math.sqrt(len(values))) if len(values)>1 else 0.
    return {'mean':mean,'low':mean-half,'high':mean+half,'min':float(values.min()),'max':float(values.max()),'n':len(values)}


def summarize_result(result, marks, assets):
    """Use the same arrival/completion cohorts and queue integrals as the paper."""
    requests = [asdict(r) for r in result.requests]
    batches = [asdict(b) for b in result.batches]
    events = [dict(zip(EVENT_FIELDS, e)) for e in result.events]
    stats = summarize(requests, batches, events, result.boundaries, result.scenario, assets.energy[1])
    queue = mechanism_metrics(result, marks, assets)
    stats.update(queue)
    stats['cloud_queue_mean'] = queue['cloud_queue_time_mean']
    stats['cloud_queue_p95'] = queue['cloud_queue_time_p95']
    s = result.scenario
    cohort = [r for r in result.requests if s.warmup_s <= r.t_arr < s.window_end]
    regional = {}
    for index, name in enumerate(assets.scene['region_names']):
        group = [r for r in cohort if marks[r.request_id]['region'] == index]
        completed = [r for r in group if r.t_fin is not None]
        times = [r.t_fin-r.t_arr for r in completed]
        regional[name] = {
            'arrivals': len(group),
            'slo_ratio': sum(t <= s.slo_s+EPS for t in times)/len(group) if group else None,
            'unfinished': len(group)-len(completed),
            'completed_ttft_p99_s': float(np.quantile(times, .99)) if times else None,
            'completed_ttft_mean_s': float(np.mean(times)) if times else None,
        }
    stats['regional'] = regional
    if abs(stats['ul_balance_residual_j']) >= 1e-7 or abs(stats['pf_balance_residual_j']) >= 1e-6:
        raise AssertionError('Energy accounting mismatch')
    return stats


def timeline(result):
    """The first 32 seconds after warmup, sampled every 250 ms (Fig. 3)."""
    s = result.scenario
    times = np.arange(s.warmup_s, min(s.warmup_s+32, s.window_end), .25)
    arrivals = np.array([r.t_arr for r in result.requests])
    uploads = np.array([r.t_cl if r.t_cl is not None else np.inf for r in result.requests])
    starts = np.array([r.t_pf_start if r.t_pf_start is not None else np.inf for r in result.requests])
    counts, _ = np.histogram(uploads[np.isfinite(uploads)], bins=np.r_[times, times[-1]+.25])
    return [dict(time_s=float(t), cloud_arrivals_250ms=int(n),
                 upstream_pending=int(np.sum((arrivals <= t) & (uploads > t))),
                 cloud_waiting=int(np.sum((uploads <= t) & (starts > t))),
                 busy_gpus=sum(b.start <= t < b.end for b in result.batches))
            for t, n in zip(times, counts)]


def audit_result(result, marks, gain_draw):
    """Reconstruct radio occupancy, combining, feedback timing and cloud FIFO."""
    s = result.scenario
    radio, rounds, gamma, ready, running = {}, {}, {}, {}, {}
    cloud, finished, seen = [], set(), set()
    batches = {b.batch_id: b for b in result.batches}
    for event in result.events:
        t, kind, rid, bid, resource, power, size, ul, pf, value = event
        if kind == 'arrival':
            assert rid not in seen and abs(t-marks[rid]['t_arr']) < 1e-10
            seen.add(rid)
        elif kind == 'tx_start':
            assert resource not in radio and rid not in [r[0] for r in radio.values()]
            assert t+1e-10 >= ready.get(rid, 0.)
            rounds[rid] = rounds.get(rid, 0)+1
            assert rounds[rid] == value
            radio[resource] = rid, t, power
        elif kind == 'tx_end':
            previous, start, used_power = radio.pop(resource)
            assert previous == rid and abs(t-start-s.tx_s) < 1e-9
            gamma[rid] = gamma.get(rid, 0.)+used_power*gain_draw(rid, rounds[rid])/s.noise_w
            assert math.isclose(gamma[rid], value, rel_tol=1e-8, abs_tol=1e-8)
            assert abs(ul-used_power*s.tx_s) < 1e-12
            ready[rid] = t+s.feedback_s
        elif kind == 'upload_complete':
            assert gamma[rid] >= s.threshold and rid not in cloud
            cloud.append(rid)
            cloud.sort()
        elif kind == 'batch_start':
            ids = list(batches[bid].request_ids)
            assert resource not in running and ids == cloud[:size]
            del cloud[:size]
            running[resource] = bid
        elif kind == 'request_complete':
            assert rid not in finished and running[resource] == bid
            finished.add(rid)
        elif kind == 'batch_end':
            assert running.pop(resource) == bid
    for request in result.requests:
        assert request.rounds == rounds.get(request.request_id, 0)
        assert (request.t_fin is not None) == (request.request_id in finished)
    return {'events': len(result.events), 'rounds': sum(rounds.values()), 'passed': True}
