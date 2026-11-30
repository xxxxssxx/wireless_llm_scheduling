"""Controlled urban channel field and fixed-power Rayleigh CC-HARQ traces."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq

from .model import BATCHES, PROJECT, ROOT, Request, Scenario
from .io import write_json

OUTPUT = PROJECT/'data'/'scenes'/'base'
POWER = .20
SCENE_SEED = 20261123


def rectangle_intersects(bs, x, y, rectangle):
    """Segment/rectangle intersection; building interiors are excluded separately."""
    lower, upper = np.zeros_like(x), np.ones_like(x)
    for origin, endpoint, bounds in ((bs[0], x, rectangle[:2]), (bs[1], y, rectangle[2:])):
        delta = endpoint-origin
        moving = np.abs(delta)>1e-12
        safe = np.where(moving, delta, 1.)
        a, b = (bounds[0]-origin)/safe, (bounds[1]-origin)/safe
        lower = np.maximum(lower, np.where(moving, np.minimum(a,b), -np.inf))
        upper = np.minimum(upper, np.where(moving, np.maximum(a,b), np.inf))
        outside = ~moving & ((origin<bounds[0]) | (origin>bounds[1]))
        upper[outside] = -np.inf
    return (lower<=upper) & (upper>0.) & (lower<1.)


def generate(output=OUTPUT, seed=SCENE_SEED, overrides=None):
    output = Path(output)
    data = output
    data.mkdir(parents=True, exist_ok=True)
    config = {
        'seed': seed, 'size_m': 400., 'grid_size': 161,
        'base_station_xy_m': [35.,200.], 'bs_height_m': 10., 'ue_height_m': 1.5,
        'carrier_ghz': 3.5, 'path_loss_exponent': 3., 'blockage_loss_db': 18.,
        'shadow_std_db': 3., 'shadow_gaussian_kernel_sigma_m': 15.,
        'buildings_xmin_xmax_ymin_ymax_m': [[125.,175.,130.,270.], [245.,295.,45.,135.], [275.,325.,275.,365.]],
        'large_scale_model': 'FSPL at 1 m + log-distance loss + one blockage penalty + correlated shadowing',
        'small_scale_model': 'independent unit-mean exponential power fading in every HARQ round (Rayleigh)',
        'antenna_gain_db': 0., 'coverage_gain_cutoff': None,
        'qualification': 'controlled synthetic propagation model; not measured data or a 3GPP conformance simulation',
    }
    config.update(overrides or {})
    if (data/'scene.json').exists():
        return json.loads((data/'scene.json').read_text())
    axis = np.linspace(0.,config['size_m'],config['grid_size'])
    x,y = np.meshgrid(axis,axis)
    indoors = np.zeros_like(x,dtype=bool)
    blocked = np.zeros_like(x,dtype=bool)
    for rectangle in config['buildings_xmin_xmax_ymin_ymax_m']:
        xmin,xmax,ymin,ymax = rectangle
        indoors |= (x>=xmin)&(x<=xmax)&(y>=ymin)&(y<=ymax)
        blocked |= rectangle_intersects(config['base_station_xy_m'],x,y,rectangle)
    valid = ~indoors
    distance = np.sqrt((x-config['base_station_xy_m'][0])**2+(y-config['base_station_xy_m'][1])**2+
                       (config['bs_height_m']-config['ue_height_m'])**2)
    rng = np.random.default_rng(seed)
    shadow = gaussian_filter(rng.standard_normal(x.shape),
                             config['shadow_gaussian_kernel_sigma_m']/(axis[1]-axis[0]),mode='reflect')
    shadow = (shadow-shadow[valid].mean())/shadow[valid].std()*config['shadow_std_db']
    free_space_1m = 20*math.log10(4*math.pi*config['carrier_ghz']*1e9/299792458.)
    loss = free_space_1m+10*config['path_loss_exponent']*np.log10(distance)+config['blockage_loss_db']*blocked+shadow
    # Geographical demand classes, not classes selected using future fades.
    region = np.where(~blocked,0,np.where(x<250.,1,2)).astype(np.int16)
    region[~valid] = -1
    gain = -loss
    gain[~valid] = np.nan
    np.savez_compressed(data/'channel_field.npz',x=x,y=y,valid=valid,blocked=blocked,
                        gain_db=gain,shadow_db=shadow,region=region)
    config.update(free_space_loss_1m_db=free_space_1m,valid_locations=int(valid.sum()),
                  total_grid_cells=int(valid.size),region_names=['unblocked','blocked_near','blocked_far'],
                  gain_db_quantiles=dict(zip(('min','p10','p50','p90','max'),np.quantile(gain[valid],[0,.1,.5,.9,1]).tolist())))
    write_json(data/'scene.json',config)
    print(json.dumps(config,indent=2),flush=True)
    return config


class SyntheticAssets:
    def __init__(self, output=OUTPUT):
        self.root = Path(output)
        self.scene = json.loads((self.root/'scene.json').read_text())
        with np.load(self.root/'channel_field.npz') as data:
            self.maps = {k:data[k].copy() for k in data.files}
        valid = self.maps['valid']
        self.coords = np.argwhere(valid)
        self.mu = 10**(self.maps['gain_db'][valid]/10)
        self.cv2 = np.ones_like(self.mu)
        self.region = self.maps['region'][valid]
        self.harmonic_mu = float(1/np.mean(1/self.mu))
        profile = ROOT/'data/prefill_profile.csv'
        self.tau, self.energy = {}, {}
        with profile.open(encoding='utf-8') as stream:
            for r in csv.DictReader(stream):
                b = int(r['batch_size'])
                if int(r['prompt_length'])==256 and b in BATCHES:
                    self.tau[b] = float(r['latency_mean_ms'])/1000
                    self.energy[b] = float(r['energy_mean_j'])
        self.sources = [f'scenes/{self.root.name}/scene.json', f'scenes/{self.root.name}/channel_field.npz', 'prefill_profile.csv']


def analytic_channel(s, assets):
    a = s.threshold*s.noise_w/(POWER*assets.mu)
    mean_a = float(a.mean())
    return {'mean_rounds':1+mean_a,'mean_service_s':s.tx_s+(s.tx_s+s.feedback_s)*mean_a,
            'spatial_round_variance':mean_a+float(a.var()),'homogeneous_round_variance':mean_a,
            'between_location_round_variance':float(a.var()),
            'one_round_success':float(np.exp(-a).mean()),
            'harmonic_mean_gain_db':10*math.log10(assets.harmonic_mu),
            'mean_rounds_quantiles':np.quantile(1+a,[0,.1,.5,.9,.95,.99,1]).tolist()}


def calibrate(output=OUTPUT):
    output = Path(output)
    assets = SyntheticAssets(output)
    gpu_capacity = 2*max(b/assets.tau[b] for b in BATCHES)
    rows, selected = [], None
    for slots in (2,4,8):
        for bw in (150000.,250000.,350000.,500000.,750000.,1000000.,1500000.,2000000.):
            s = Scenario(n_uplink=slots,bandwidth_hz=bw,spectral_efficiency=2.,gain_db=0.)
            stats = analytic_channel(s,assets)
            rows.append({'n_uplink':slots,'bandwidth_hz':bw,**stats,
                         'uplink_capacity':slots/stats['mean_service_s'],'gpu_capacity':gpu_capacity})
        grid = np.geomspace(150000.,2000000.,80)
        def gap(bw):
            s = Scenario(n_uplink=slots,bandwidth_hz=bw,spectral_efficiency=2.,gain_db=0.)
            return slots/analytic_channel(s,assets)['mean_service_s']-gpu_capacity
        for lo,hi in zip(grid[:-1],grid[1:]):
            if gap(lo)<=0<=gap(hi):
                bw = brentq(gap,lo,hi)
                s = Scenario(n_uplink=slots,bandwidth_hz=bw,spectral_efficiency=2.,gain_db=0.)
                stats = analytic_channel(s,assets)
                selected={'n_uplink':slots,'bandwidth_hz':bw,'spectral_efficiency':2.,'gain_db':0.,
                          'reference_capacity':gpu_capacity,
                          'ul_energy_reference':POWER*s.tx_s*stats['mean_rounds']}
                break
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError('No capacity-balanced point in the declared resource range; inspect calibration.json alternatives')
    s = Scenario(**selected)
    write_json(output/'calibration.json',{'criterion':'smallest number of uplink slots admitting the GPU reference capacity within 0.15--2 MHz; lower bandwidth root',
               'power_w':POWER,'gpu_capacity':gpu_capacity,'scenario_config':selected,
               'selected_statistics':analytic_channel(s,assets),'candidates':rows})
    print(json.dumps({'scenario_config':selected,'statistics':analytic_channel(s,assets)},indent=2),flush=True)
    return selected


class RayleighDraws:
    """Counter-indexed marks keep a request's entire fading path when traffic is reordered."""
    def __init__(self,seed,n):
        self.seed,self.n = seed,n
        self.cache = {}

    def round(self,index):
        if index not in self.cache:
            self.cache[index] = np.random.default_rng(np.random.SeedSequence([self.seed,index,17])).exponential(size=self.n)
        return self.cache[index]

    def rounds_to_success(self,a):
        remaining = np.asarray(a,dtype=float).copy()
        result = np.zeros(len(a),dtype=np.int32)
        index = 0
        while np.any(result==0):
            index += 1
            remaining -= self.round(index)
            finished = (result==0)&(remaining<=0)
            result[finished] = index
        return result


def make_workload(s,seed,assets,case):
    arrival_rng = np.random.default_rng(np.random.SeedSequence([seed,0]))
    times=[]
    t=0.
    while True:
        t += float(arrival_rng.exponential(1/s.arrival_rate))
        if t>=s.end:break
        times.append(t)
    times=np.asarray(times)
    index=np.random.default_rng(np.random.SeedSequence([seed,1])).integers(len(assets.mu),size=len(times))
    mu=assets.mu[index]
    region=assets.region[index]
    mark=np.arange(len(times))
    if case.startswith('cluster'):
        period=float(case.removeprefix('cluster'))
        for start in np.arange(s.warmup_s,s.window_end,period):
            ids=np.flatnonzero((times>=start)&(times<min(start+period,s.window_end)))
            # Alternate geographical sweep direction; preserve the complete location/fade multiset.
            block=int(round((start-s.warmup_s)/period))
            order=np.argsort(region[ids] if block%2==0 else -region[ids],kind='stable')
            mark[ids]=ids[order]
    selected_mu=np.full(len(times),assets.harmonic_mu) if case=='homogeneous' else mu[mark]
    selected_region=region[mark]
    coords=assets.coords[index[mark]]
    requests=[Request(i,float(t),int(coords[i,0]),int(coords[i,1]),float(selected_mu[i]),1.) for i,t in enumerate(times)]
    draws=RayleighDraws(seed,len(times))
    a=s.threshold*s.noise_w/(POWER*(np.full(len(times),assets.harmonic_mu) if case=='homogeneous' else mu))
    required=draws.rounds_to_success(a)[mark]
    def gain_draw(request_id,round_index):
        return selected_mu[request_id]*draws.round(round_index)[mark[request_id]]
    latent=[{'request_id':i,'mark_id':int(mark[i]),'region':int(selected_region[i]),'t_arr':float(times[i]),
             'mu':float(selected_mu[i]),'required_rounds':int(required[i]),
             'required_service_s':float(required[i]*s.tx_s+(required[i]-1)*s.feedback_s)} for i in range(len(times))]
    return requests,gain_draw,latent
