"""Generate the current paper's numerical tables and experimental figures."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Rectangle
import numpy as np

from .analysis import interval
from .experiments import MAIN_METHODS, assets, scenario
from .io import write_json
from .model import PROJECT

LABELS={'fifo_reserved_rule':'Request-reserved reference','fifo_ready_rule':'Round FIFO',
        'rr_rule':'Round robin','live_edf_rule':'Feasible EDF','joint_rule':'GPU-aware',
        'joint_blind_rule':'No-location ranking'}
COLORS={'fifo_reserved_rule':'C0','fifo_ready_rule':'C1','rr_rule':'C2',
        'live_edf_rule':'C3','joint_rule':'C5'}
METRICS=('slo_ratio','utility','cloud_queue_mean','cloud_queue_p95','mean_batch_size',
         'ul_energy_mean_j','pf_energy_mean_j','ttft_p99_s','cloud_wait_mean_s',
         'cohort_required_service_mean_s','cohort_unfinished_at_followup','backlog_change')


def save_figure(fig,output,name):
    fig.savefig(output/(name+'.pdf'),bbox_inches='tight',metadata={'Author':'Anonymous','CreationDate':None})
    fig.savefig(output/(name+'.png'),bbox_inches='tight',dpi=170)
    plt.close(fig)


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summarize_runs(rows):
    groups=defaultdict(list)
    fields=('phase','case','rho','method','map_name','rms_db')
    for row in rows:groups[tuple(row[k] for k in fields)].append(row)
    result=[]
    for key,group in sorted(groups.items()):
        item=dict(zip(fields,key))
        seeds=sorted({r['seed'] for r in group})
        # CKM error maps are averaged within a workload seed before intervals.
        for metric in METRICS:
            if all(r.get(metric) is not None for r in group):
                values=[np.mean([r[metric] for r in group if r['seed']==seed]) for seed in seeds]
                item[metric]=interval(values)
        if all('regional' in r for r in group):
            item['regional']={region:interval([np.mean([r['regional'][region]['slo_ratio']
                                     for r in group if r['seed']==seed]) for seed in seeds])
                              for region in ('unblocked','blocked_near','blocked_far')}
        result.append(item)
    return result


def select(stats,phase,method,case='cluster2',rho=.72,map_name='base',rms_db=0.):
    group=[r for r in stats if (r['phase'],r['method'],r['case'],r['rho'],r['map_name'],r['rms_db'])
           ==(phase,method,case,rho,map_name,rms_db)]
    if len(group)!=1:
        raise ValueError(f'Missing or duplicate result: {phase}, {method}, {case}, {rho}, {map_name}, {rms_db}')
    return group[0]


def channel_figure(output):
    a=assets();s=scenario(.75);maps=a.maps
    expected=1+s.threshold*s.noise_w/(.2*10**(maps['gain_db']/10))
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.5))
    panels=[(maps['gain_db'],'Mean channel power gain (dB)','viridis',None),
            (expected,'Expected HARQ rounds','magma',LogNorm(vmin=1,vmax=float(np.nanmax(expected)))),
            (np.where(maps['valid'],maps['region'],np.nan),'Geographical regions',ListedColormap(['#59a14f','#edc948','#e15759']),None)]
    for i,(ax,(values,title,cmap,norm)) in enumerate(zip(axes,panels)):
        im=ax.imshow(values,origin='lower',extent=(0,400,0,400),cmap=cmap,norm=norm,interpolation='nearest')
        for xmin,xmax,ymin,ymax in a.scene['buildings_xmin_xmax_ymin_ymax_m']:
            ax.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,facecolor='#bbbbbb',edgecolor='#555555',lw=.6))
        ax.plot(*a.scene['base_station_xy_m'],marker='*',color='cyan',markeredgecolor='black',markersize=10)
        ax.set(title=title,xlabel='x (m)',ylabel='y (m)')
        cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        if i==2:cb.set_ticks([0,1,2]);cb.set_ticklabels(['Open','Near','Far'])
    fig.tight_layout();save_figure(fig,output,'synthetic_channel')


def motivation_figure(timeline_file,output):
    with Path(timeline_file).open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(2,1,figsize=(7.2,4.15),sharex=True)
    for case,color,label in (('spatial_iid','#1f77b4','Spatial IID'),('cluster2','#e17c05','Spatial clustering, 2 s')):
        group=sorted([r for r in rows if r['case']==case],key=lambda r:float(r['time_s']))
        times=[float(r['time_s'])-60 for r in group]
        axes[0].step(times,[4*int(r['cloud_arrivals_250ms']) for r in group],where='post',label=label,color=color)
        axes[1].step(times,[int(r['cloud_waiting']) for r in group],where='post',color=color)
    axes[0].set_ylabel('Cloud arrivals (requests/s)');axes[1].set_ylabel('Cloud waiting requests')
    axes[1].set_xlabel('Time after warmup (s)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,fontsize=9,frameon=False)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout(rect=(0,0,1,.92));save_figure(fig,output,'motivation_trace')


def main_figure(stats,output):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    loads=(.65,.70,.72,.75)
    for name in MAIN_METHODS:
        group=[select(stats,'main',name,rho=rho) for rho in loads]
        mean=np.array([r['slo_ratio']['mean'] for r in group])*100
        low=np.array([r['slo_ratio']['low'] for r in group])*100
        axes[0].errorbar(loads,mean,yerr=mean-low,label=LABELS[name],color=COLORS[name],marker='o',capsize=2,linewidth=1.2)
    axes[0].axhline(90,color='grey',ls='--',lw=1)
    axes[0].set(xlabel='Reference load',ylabel='All-arrival SLO attainment (%)',
                title='2-second spatial clustering; 95% CI',xticks=loads)
    axes[0].grid(alpha=.2)
    regions=('unblocked','blocked_near','blocked_far')
    values=np.array([[select(stats,'main',name)['regional'][region]['mean']*100 for region in regions] for name in MAIN_METHODS])
    im=axes[1].imshow(values,vmin=0,vmax=100,cmap='viridis',aspect='auto')
    axes[1].set(xticks=range(3),xticklabels=('Unblocked','Blocked near','Blocked far'),
                yticks=range(5),yticklabels=[LABELS[name] for name in MAIN_METHODS],title='Regional SLO at load 0.72 (%)')
    for i in range(5):
        for j in range(3):axes[1].text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='black' if values[i,j]>65 else 'white',fontsize=8)
    fig.colorbar(im,ax=axes[1],shrink=.7)
    axes[0].legend(fontsize=7,loc='lower left')
    save_figure(fig,output,'heldout_slo')


def robustness_figure(stats,output):
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.2),layout='constrained')
    names=('rr_rule','live_edf_rule','joint_rule');labels=('RR','EDF','GPU-aware')
    colors={'rr_rule':'C0','live_edf_rule':'C1','joint_rule':'C3'}
    maps=('base','shadow_a','shadow_b','blockage12','blockage24')
    for name,label in zip(names,labels):
        group=[select(stats,'main',name) if m=='base' else select(stats,'transfer',name,map_name=m) for m in maps]
        means=np.array([r['slo_ratio']['mean'] for r in group])*100
        lows=np.array([r['slo_ratio']['low'] for r in group])*100
        axes[0].errorbar(range(5),means,yerr=means-lows,marker='o',capsize=2,label=label,color=colors[name])
        group=[select(stats,'main',name) if rms==0 else select(stats,'ckm',name,rms_db=rms) for rms in (0,3,6)]
        means=np.array([r['slo_ratio']['mean'] for r in group])*100
        lows=np.array([r['slo_ratio']['low'] for r in group])*100
        axes[1].errorbar((0,3,6),means,yerr=means-lows,marker='o',capsize=2,color=colors[name])
    axes[0].set(xticks=range(5),xticklabels=('Base','Shadow A','Shadow B','12dB','24dB'),ylabel='SLO attainment (%)',title='Channel conditions')
    axes[1].set(xlabel='CKM error RMS (dB)',ylabel='SLO attainment (%)',title='CKM accuracy')
    for ax in axes:ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,fontsize=8,frameon=False)
    save_figure(fig,output,'robustness')


def tables(stats,rows,output):
    main=[]
    for name in (*MAIN_METHODS,'joint_blind_rule'):
        row={'Rule':LABELS[name]}
        for rho in (.65,.70,.72,.75):
            row[f'{rho:.2f}']='--' if name=='joint_blind_rule' and rho not in (.70,.72) else f"{100*select(stats,'ablation' if name=='joint_blind_rule' else 'main',name,rho=rho)['slo_ratio']['mean']:.2f}"
        main.append(row)
    write_csv(output/'main_slo.csv',main)
    motivation=[]
    for case,label in [('homogeneous','Matched homogeneous'),('spatial_iid','Spatial IID'),('cluster2','Spatial clustering, 2 s'),('cluster8','Spatial clustering, 8 s')]:
        r=select(stats,'motivation','fixed_power_timeout',case,.75)
        motivation.append({'Input':label,'Upload service (ms)':f"{1000*r['cohort_required_service_mean_s']['mean']:.2f}",
                           'Mean Qc':f"{r['cloud_queue_mean']['mean']:.2f}",'Q95':f"{r['cloud_queue_p95']['mean']:.1f}"})
    write_csv(output/'motivation.csv',motivation)
    transfer=[]
    for m,label in [('base','Base'),('shadow_a','Shadow A'),('shadow_b','Shadow B'),('blockage12','Blockage 12 dB'),('blockage24','Blockage 24 dB')]:
        r={'Map':label}
        for name in ('rr_rule','live_edf_rule','joint_rule'):
            point=select(stats,'main',name) if m=='base' else select(stats,'transfer',name,map_name=m)
            r[LABELS[name]]=f"{100*point['slo_ratio']['mean']:.2f}"
        transfer.append(r)
    write_csv(output/'transfer.csv',transfer)
    effects=[]
    for rho in (.70,.72):
        full={r['seed']:r for r in rows if r['phase']=='main' and r['rho']==rho and r['case']=='cluster2' and r['method']=='joint_rule'}
        blind={r['seed']:r for r in rows if r['phase']=='ablation' and r['rho']==rho}
        for metric in ('slo_ratio','utility','cloud_queue_mean'):
            ci=interval([full[s][metric]-blind[s][metric] for s in sorted(full)])
            effects.append({'load':rho,'metric':metric,**ci})
    write_csv(output/'location_ablation.csv',effects)
    with (PROJECT/'data/prefill_profile.csv').open(encoding='utf-8',newline='') as stream:
        write_csv(output/'prefill_profile.csv',list(csv.DictReader(stream)))
    snippets=[]
    for name,table in [('motivation',motivation),('main_slo',main),('transfer',transfer)]:
        snippets.extend(['% '+name,r'\begin{tabular}{l'+'r'*(len(table[0])-1)+r'}\toprule',
                         ' & '.join(table[0])+r'\\\midrule'])
        snippets.extend(' & '.join(str(v) for v in row.values())+r'\\' for row in table)
        snippets.extend([r'\bottomrule\end{tabular}',''])
    (output/'paper_tables.tex').write_text('\n'.join(snippets),encoding='utf-8')


def generate(results,output,timeline_file=None):
    results=Path(results);output=Path(output)
    rows=json.loads(results.read_text(encoding='utf-8'))
    if any(r.get('measure_s',300.)!=300. or r.get('warmup_s',60.)!=60. for r in rows):
        raise ValueError('Paper figures require the full 60 s warmup and 300 s measurement; smoke results are shorter.')
    stats=summarize_runs(rows)
    figures=output/'figures';tables_dir=output/'tables'
    figures.mkdir(parents=True,exist_ok=True);tables_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    tables(stats,rows,tables_dir)
    channel_figure(figures)
    motivation_figure(timeline_file or results.parent/'timeline_seed900.csv',figures)
    main_figure(stats,figures)
    robustness_figure(stats,figures)
    write_json(output/'summary.json',stats)
    write_json(output/'reference_notes.json',{
        'base_and_zero_error':'Main comparison at load 0.72, ten workload seeds.',
        'changed_maps':'Five workload seeds per map.',
        'ckm_errors':'Two error maps averaged within each of five workload seeds before confidence intervals.',
        'intervals':'Two-sided 95% Student t intervals across workload seeds.'})
    print(f'Generated four experimental figures and numerical tables in {output}',flush=True)
