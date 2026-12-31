"""Read-only telemetry. No neural forward, identification, or repurposing of the V1 adapter."""
from boundary import (RUN, PIN, SCOPE, APPROVAL, CACHE, OLD, AB, BOTH, require, read,
                      rows, table, checkpoint, snapshot, match, verify_files, save, packed,
                      gate, sha)
from collections import defaultdict
from itertools import chain
import numpy as np
import d431 as d
import eth_ref_check as ref
from stats_v3b import scalar, avg, groups

BASELINES=('Raw',*AB,'B11.s1')
EB=(*BOTH,'W-EBP')
BANDS=('1.70','2.58','4.17','6.30','background')
FIELDS=('gamma','frac_zero','frac_one','input_power','effective_power','input_over_S',
        'effective_over_S','gain0','beta','change_energy','band_change_energy',
        'H1_abs_phase_deg','H1_amp_db','H1_abs_amp_db','H1_rel','gain0_n','beta_n','phase_n')
STEPS=('orders','orders_empty','candidates','tracks','short_tracks','debiased_rejected',
       'dedup_merged','retained_g3','in_band_g3','retained_g4','in_band_g4')


def npz(path,names):
    with np.load(path,allow_pickle=False) as t:
        return {k:t[k] for k in names}


def ratio(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)


def control_rows(i,x,obs,orig,logged):
    """Use archived complex H1 and pre-window energy, no replay of the S networks."""
    for m in BASELINES:
        a=d.ARMS.index(m)
        for j in range(8):
            yield ('S',m,j,x['S'][j],orig['gamma'][j],orig['H'][8*a+j],
                   logged['delta_energy'][a,j],logged['change_band_power'][a,j])
    for r,row in enumerate(read(CACHE/'fits'/f'T{i:02}.json')):
        v,m,j=row['variant'],row['method'],row['event']-1
        y=x['raw'][j,:6]
        delta=obs['changed'][r]-y
        require(d.fingerprint(obs['changed'][r])==row['response_hash'],'telemetry signature')
        change=ratio(np.sum(delta**2,axis=1),np.sum(y**2,axis=1))
        freq=np.fft.rfftfreq(2048,1/100)
        power=(abs(np.fft.rfft(delta,norm='ortho'))**2)[:,(freq>=.8)&(freq<=20)]
        yield v,m,j,x[v][j-int(v=='A')],obs['gamma'][r],obs['H'][r],change,power


def summaries(i):
    from v3_channel import entrance,single,eb
    key=f'T{i:02}'
    x=npz(CACHE/'inputs'/(key+'.npz'),('raw','S','A','B','half','double'))
    orig=npz(OLD/'fits'/(key+'_native.npz'),('H','held','gamma','f'))
    logged=npz(OLD/'fits'/(key+'_native.rows.npz'),('delta_energy','change_band_power','observation_band_power'))
    obs=npz(CACHE/'fits'/(key+'.npz'),('changed','H','gamma'))
    f=orig['f']
    idx=np.rint(f/ref.DF).astype(int)
    near=np.array([abs(f-a)<=2*ref.DF for a in ref.CENTERS])
    masks=[*near,~near.any(0)]
    require(np.all(np.sum(masks,axis=0)==1),'band coverage')
    base,details,summary=[],[],[]
    power_by_event={}
    for v,m,j,s,g,h,energy,dp in control_rows(i,x,obs,orig,logged):
        y=x['raw'][j,:6]
        q=x['S'][j]
        eb_on=m in EB
        if eb_on:
            require(np.array_equal(g,np.array([eb.gamma_calib(a[None],b[None]).item()
                    for a,b in zip(y,s,strict=True)])), ('gamma inputs',key,v,m,j))
            require(np.array_equal(g,power_by_event.setdefault((v,j),g)), ('shared gamma',key,v,j))
        actual=s*g[:,None] if eb_on else s
        keep=np.ones(6,bool) if not eb_on else g>0
        if eb_on:
            require(np.all(energy[~keep]==0),('bypass energy',key,v,m,j))
        beta=np.full((6,1025),np.nan)
        gain=np.full_like(beta,np.nan)
        for k in np.flatnonzero(keep):
            if m in (*BOTH,'B01.s0','W-EBP','SC-Tune.s0'):
                beta[k]=single.trust(single.local(y[k:k+1],actual[k,:,None,None]))
                require(np.isfinite(beta[k]).all() and (beta[k]>=0).all() and (beta[k]<=1).all(),'beta')
            if m in (*BOTH,'B01.s0'):
                gain[k]=entrance(y[k],actual[k])
                require(np.isfinite(gain[k]).all() and (gain[k]>=.05).all()
                        and (gain[k]<=1).all(),'entrance')
        raw=orig['held'][j]
        ok=(abs(raw)>0)&(abs(h)>0)
        amp=np.full_like(abs(raw),np.nan)
        phase=np.full_like(amp,np.nan)
        amp[ok]=20*np.log10(abs(h[ok])/abs(raw[ok]))
        phase[ok]=abs(np.angle(h[ok]/raw[ok],deg=True))
        keyrow=dict(test=i,event=j+1,variant=v,method=m)
        base.append(dict(**keyrow,gamma=float(g.mean()) if eb_on else None,
                         bypass_channels=int((~keep).sum()) if eb_on else None,
                         mean_change_energy=scalar(avg(energy))))
        feature=[]
        for mask in masks:
            ids=idx[mask]
            p=s[:,ids].mean(1)
            se=actual[:,ids].mean(1)
            p0=q[:,ids].mean(1)
            if m=='Raw':
                p=se=np.full(6,np.nan)
            gamma=g if eb_on else np.full(6,np.nan)
            stats=[gamma,(g==0) if eb_on else gamma,(g==1) if eb_on else gamma,
                   p,se,p/p0,se/p0,avg(gain[:,ids],1),avg(beta[:,ids],1),energy,
                   ratio(dp[:,mask].sum(1),logged['observation_band_power'][j][:,mask].sum(1)),
                   avg(phase[:,mask],1),avg(amp[:,mask],1),avg(abs(amp[:,mask]),1),
                   ratio(np.linalg.norm((h-raw)[:,mask],axis=1),np.linalg.norm(raw[:,mask],axis=1)),
                   np.isfinite(gain[:,ids]).sum(1),np.isfinite(beta[:,ids]).sum(1),ok[:,mask].sum(1)]
            feature.append(np.array(stats).T)
        values=np.stack(feature)
        require(values.shape==(5,6,len(FIELDS)) and not np.isinf(values).any(),('signal telemetry',keyrow))
        details.append(values)
        summary.append((v,m,j,avg(values,1)))
    require(len(details)==len(base)==163 and len(power_by_event)==39,'signal exposures')
    packed(CACHE/'signals'/(key+'.npz'),data=np.array(details),fields=np.array(FIELDS),
           bands=np.array(BANDS),methods=np.array([t['method'] for t in base]),
           variants=np.array([t['variant'] for t in base]),event=np.array([t['event'] for t in base]))
    table(CACHE/'fits'/(key+'.telemetry.csv'),base)
    return summary


def applies(g,v):
    return v in ('B','S') or (v=='A')==(g.population=='H2-8')


def main():
    lock=checkpoint('fits.json')
    init=checkpoint('run_manifest.json')
    match(CACHE/'fits/manifest.json',lock['manifest'])
    verify_files(CACHE/'inputs',init['inputs']['files'])
    require(not (CACHE/'signals').exists(),'fresh telemetry directory')
    (CACHE/'signals').mkdir()
    census=rows(CACHE/'inputs/events.csv')
    for r in census:
        r.update(test=int(r['test']),event=int(r['event']))
    masks=groups(census)
    arrays=defaultdict(lambda:np.full((256,5,len(FIELDS)),np.nan))
    tracks=defaultdict(lambda:np.full((256,4,len(STEPS)),np.nan))
    hashes={}
    for item in read(CACHE/'fits/manifest.json'):
        i=item['test']
        verify_files(CACHE/'fits',item['files'])
        verify_files(OLD/'fits',init['old_inputs'][str(i)]['fits'])
        for v,m,j,value in summaries(i):
            arrays[v,m][(i-1)*8+j]=value
        for row in rows(CACHE/'fits'/f'T{i:02}.tracks.csv'):
            b=BANDS.index('%.2f'%float(row['center_hz']))
            tracks[row['variant'],row['method']][(i-1)*8+int(row['event'])-1,b]=[int(row[k]) for k in STEPS]
        for p in (CACHE/'fits'/f'T{i:02}.telemetry.csv',CACHE/'signals'/f'T{i:02}.npz'):
            hashes[p.relative_to(CACHE).as_posix()]=sha(p)
        if i%8==0:
            print('Signal telemetry',i,flush=True)
    outputs,poles=[],[]
    for (v,m),data in sorted(arrays.items()):
        for group in masks.values():
            if not applies(group,v):
                continue
            label=dict(variant=v,method=m,**group.info)
            expected=group.n
            mean=group.means(data)
            for k,band in enumerate(BANDS):
                a=data[group.idx,k,:]
                require(np.isfinite(a[:,FIELDS.index('change_energy')]).sum()==expected,'event grid')
                row=dict(**label,band=band,n_channel_rows=expected*6)
                for col,name in enumerate(FIELDS):
                    if name.endswith('_n'):
                        row[name]=int(round(a[:,col].sum()*6))
                    else:
                        row[name]=scalar(mean[k,col])
                row['bypass_rows']=int(round(6*a[:,1].sum())) if m in EB else None
                row['unit_rows']=int(round(6*a[:,2].sum())) if m in EB else None
                row['all_six_bypassed_events']=int((a[:,1]==1).sum()) if m in EB else None
                if v!='S':
                    for name in ('effective_over_S','gain0','beta','change_energy','band_change_energy',
                                 'H1_abs_phase_deg','H1_abs_amp_db'):
                        l=FIELDS.index(name)
                        row['d_s_'+name]=scalar(group.means(data[:,k,l]-arrays['S',m][:,k,l]))
                else:
                    for name in ('effective_over_S','gain0','beta','change_energy','band_change_energy',
                                 'H1_abs_phase_deg','H1_abs_amp_db'):
                        row['d_s_'+name]=None
                outputs.append(row)
                if v!='S' and k<4:
                    q=tracks[v,m][group.idx,k,:]
                    require(np.isfinite(q).all() and (q[:,0]==17).all(),'poles census')
                    poles.append(dict(**label,band=band,**dict(zip(STEPS,q.sum(0).astype(int).tolist()))))
    require(not ref.CALLS,'zero extra solves')
    table(RUN/'telemetry.csv',outputs)
    table(RUN/'pole_tracks.csv',poles)
    save(CACHE/'signals/manifest.json',hashes)
    save(RUN/'signals.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,passed=True,
         sources=snapshot(['fits.json','signals.py','stats_v3b.py','v3_channel.py']),
         files=snapshot(['telemetry.csv','pole_tracks.csv']),
         external_manifest=sha(CACHE/'signals/manifest.json'),pLSCF=0,LSFD=0,network_calls=0,
         bands=BANDS,telemetry_rows=len(outputs),trace_rows=len(poles)))
    print('Telemetry locked',len(outputs),len(poles),flush=True)


if __name__=='__main__':
    gate('V3b.signal_telemetry',main)
