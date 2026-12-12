"""One-time, frozen EUCLID_14000 single/four-impact confirmation."""
from __future__ import annotations
import csv,json,math
from pathlib import Path
import numpy as np
import scipy.linalg as la
import audit as A

D=A.D;B=A.B;P=A.P;OLD=A.OLD;L=A.L
SEED=731266311
J=np.asarray(P.J,np.float64);N=P.N;FS=P.FS;JREF=P.JREF
DOMAINS=('NEW_ID','L2_CHAIN','L2_GRAPH','L2_NONPROP','L3_M7_10')
TAUS=np.r_[.1*JREF/np.abs(J), .1*JREF/np.sqrt(np.sum(J*J))]

def rng(purpose):return np.random.default_rng(np.random.SeedSequence([SEED,purpose]))
def seal():
    root=D/'SEALED_APPLICATION';root.mkdir(exist_ok=True)
    manifest={}
    law=B.O.B.P.Law();r=rng(30);theta=law.theta(r,32);h,detail=law.h(theta,r)
    x=(JREF*h/B.SCALE).astype(np.float32)
    assert np.all(x[:,0]==0)
    nr=rng(32).standard_normal((32,4,4,N)).astype(np.float32)
    y=(J[None,None,:,None]*(x[:,None,None,:].astype(np.float64)/JREF)+.1*nr.astype(np.float64)).astype(np.float32)
    B.save(root/'NEW_ID.npz',x=x,y=y,noise=nr,m=np.array([t['m'] for t in theta]),
        source=np.array([t['source'] for t in theta]),sample_id=np.array([f'NEW_ID_{i:03d}' for i in range(32)]),
        truth_json=np.array([json.dumps({'f':d['f'].tolist(),'zeta':d['zeta'].tolist(),'m':t['m']},allow_nan=False) for d,t in zip(detail,theta)]))
    manifest['NEW_ID']=A.sha(root/'NEW_ID.npz')
    for domain in DOMAINS[1:]:
        src=OLD/'SEALED_ID_AND_OOD_INPUTS'/f'{domain}.npz'
        old_manifest=B.read(OLD/'RNG_AND_CONDITION_PARENT_MANIFEST.json')
        assert A.sha(src)==old_manifest['sha256'][str(src.relative_to(OLD))]
        with np.load(src,allow_pickle=False) as q:
            if domain=='L3_M7_10':
                idx=np.concatenate([np.flatnonzero(q['m']==m)[:2] for m in (7,8,9,10)])
                assert len(idx)==8 and len(np.unique(idx))==8
            else:idx=np.arange(8)
            B.save(root/f'{domain}.npz',x=q['x'][idx],y=q['y'][idx],noise=q['noise'][idx],
                m=q['m'][idx],source=np.array(['public_OOD']*8),sample_id=q['sample_id'][idx],
                truth_json=q['truth_json'][idx],origin_index=idx)
        manifest[domain]=A.sha(root/f'{domain}.npz')
    # Seal development and separate prior confirmation before reading scores.
    for kind,count,sp,ep,rep in (('DEVELOPMENT',64,10,12,1),('PRIOR_CONFIRMATION',256,20,22,2)):
        rr=rng(sp);th=law.theta(rr,count);hh,_=law.h(th,rr)
        xx=(JREF*hh/B.SCALE).astype(np.float32)
        ee=rng(ep).standard_normal((count,rep,N)).astype(np.float32)
        assert np.all(xx[:,0]==0)
        B.save(root/f'{kind}.npz',x=xx,epsilon=ee,
            source=np.array([t['source'] for t in th]),m=np.array([t['m'] for t in th]),
            sample_id=np.array([f'{kind}_{i:03d}' for i in range(count)]))
        manifest[kind]=A.sha(root/f'{kind}.npz')
    B.write(D/'SEALED_SPLITS.json',{'root_seed':SEED,'source_hashes':manifest,
        'new_ID_structures':32,'public_OOD_structures_per_domain':8,'impacts_per_block':4,
        'blocks_per_structure':4,'prior_confirmation_clean':256,'prior_confirmation_noise_repeats':2,
        'development_clean':64,'development_noise_repeats':1,'all_data_sealed_before_corrected_application_inference':True,
        'mechanical_contract':'linear_ideal_impulse_zero_clean_background','no_per_record_normalization':True})
    return manifest

def infer():
    status=B.read(D/'EXECUTION_STATUS_AND_REUSE.json')
    assert status['branch']=='frozen_14000_validation_only'
    manifest=B.read(D/'SEALED_SPLITS.json')['source_hashes']
    out=D/'SINGLE_VS_FOUR_PREDICTIONS';out.mkdir(exist_ok=True)
    with np.load(L/'MOMENTS_32768.npz',allow_pickle=False) as a:
        mu=a['mu'].astype(np.float64);cov=a['cov'].astype(np.float64);sx=a['Sx'].astype(np.float64)
    fac=[la.cho_factor(cov+t*t*np.eye(N),lower=True) for t in TAUS]
    net=A.S.load();count=0;hashes={}
    for domain in DOMAINS:
        path=D/'SEALED_APPLICATION'/f'{domain}.npz';assert A.sha(path)==manifest[domain]
        with np.load(path,allow_pickle=False) as q:
            x=q['x'].copy();y=q['y'].copy();sample_id=q['sample_id'].copy();source=q['source'].copy();truth=q['truth_json'].copy();m=q['m'].copy()
        z=np.empty((len(x),4,5,N),np.float32)
        for j in range(4):z[:,:,j]=(JREF/J[j]*y[:,:,j].astype(np.float64)).astype(np.float32)
        z[:,:,4]=(JREF/float(J@J)*np.sum(J[None,None,:,None]*y.astype(np.float64),axis=2)).astype(np.float32)
        pred={'RAW':z}
        for label in ('W_PSD_ID','LMMSE_ID_32768','SCORE_EDM_14000'):pred[label]=np.empty_like(z)
        for j,tau in enumerate(TAUS):
            u=z[:,:,j].reshape(-1,N).astype(np.float64)
            v=la.cho_solve(fac[j],(u-mu).T)
            pred['LMMSE_ID_32768'][:,:,j]=(u-tau*tau*v.T).reshape(len(x),4,N).astype(np.float32)
            w=sx/(sx+N*tau*tau)
            pred['W_PSD_ID'][:,:,j]=(mu+np.fft.irfft(np.fft.rfft(u-mu,axis=-1)*w,n=N,axis=-1)).reshape(len(x),4,N).astype(np.float32)
            _,_,d,_=B.O.B.inference(net,u.astype(np.float32),float(tau),batch=16)
            pred['SCORE_EDM_14000'][:,:,j]=d.reshape(len(x),4,N).astype(np.float32)
            count+=len(u)
        outpath=out/f'{domain}.npz'
        B.save(outpath,x=x,y=y,z=z,tau=TAUS,source=source,sample_id=sample_id,truth_json=truth,m=m,**pred)
        hashes[domain]=A.sha(outpath)
        print(json.dumps({'application_domain':domain,'score_forwards_cumulative':count}),flush=True)
    assert count==1280
    acct=B.read(D/'COMPUTE_ACCOUNTING.json');acct['application_score_forward_records']=count
    acct['all_new_score_forward_records']=count+acct['total_noise_audit_score_forwards']
    assert acct['all_new_score_forward_records']<=18000
    B.write(D/'COMPUTE_ACCOUNTING.json',acct)
    status['application_inference']='complete';status['application_prediction_hashes']=hashes
    B.write(D/'EXECUTION_STATUS_AND_REUSE.json',status)

def score():
    hashes=B.read(D/'EXECUTION_STATUS_AND_REUSE.json')['application_prediction_hashes']
    freq=np.fft.rfftfreq(N,1/FS);mask=(freq>=10)&(freq<=220)
    rows=[]
    for domain in DOMAINS:
        path=D/'SINGLE_VS_FOUR_PREDICTIONS'/f'{domain}.npz';assert A.sha(path)==hashes[domain]
        with np.load(path,allow_pickle=False) as q:
            x=q['x'];z=q['z'];tau=q['tau'];ids=q['sample_id'];source=q['source'];truth=q['truth_json']
            for i in range(len(x)):
                href=np.fft.rfft(x[i].astype(np.float64))/FS/JREF
                tf=json.loads(str(truth[i]))['f']
                local=mask & np.any(np.abs(freq[:,None]-np.asarray(tf)[None,:])<=2.,axis=1)
                phase_valid=mask & (abs(href)>=.05*np.max(abs(href[mask])))
                for b in range(4):
                    for j in range(5):
                        for method in ('RAW','W_PSD_ID','LMMSE_ID_32768','SCORE_EDM_14000'):
                            p=q[method][i,b,j].astype(np.float64)
                            e=p-x[i].astype(np.float64)
                            h=np.fft.rfft(p)/FS/JREF
                            frf_num=float(np.sum(abs(h[mask]-href[mask])**2))
                            frf_den=float(np.sum(abs(href[mask])**2))
                            energy=float(np.sum(abs(href[mask])**2*abs(h[mask]-href[mask])**2)
                                         /np.sum(abs(href[mask])**4))
                            phase=float(np.mean(np.abs(np.angle(h[phase_valid]*np.conj(href[phase_valid])))))
                            local_num=float(np.sum(abs(h[local]-href[local])**2))
                            local_den=float(np.sum(abs(href[local])**2))
                            rows.append({'domain':domain,'sample_id':str(ids[i]),'source':str(source[i]),'structure_index':i,
                                'block':b,'impact_index':j if j<4 else None,'input_kind':'single' if j<4 else 'four_fused',
                                'J':float(J[j]) if j<4 else None,'tau':float(tau[j]),'sigma_passed':float(tau[j]) if method=='SCORE_EDM_14000' else None,
                                'method':method,'MSE':float(np.mean(e*e)),'MSE_ex_first':float(np.mean(e[1:]**2)),
                                'MSE_over_tau2':float(np.mean(e*e)/(tau[j]**2)),
                                'first_error':float(e[0]),
                                'FRF_relative_sq':frf_num/frf_den,'FRF_numerator_sq':frf_num,'FRF_denominator_sq':frf_den,
                                'FRF_energy_weighted_sq':energy,'FRF_phase_MAE_radian_valid':phase,
                                'FRF_phase_valid_bins':int(np.count_nonzero(phase_valid)),
                                'FRF_local_2Hz_relative_sq':local_num/local_den if local_den>0 else None,
                                'FRF_local_numerator_sq':local_num,'FRF_local_denominator_sq':local_den,
                                **{f'MSE_second_{k}':float(np.mean(e[k*512:(k+1)*512]**2)) for k in range(4)}})
    with (D/'PAIRED_APPLICATION_METRICS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    return rows

if __name__=='__main__':
    import sys
    phase=sys.argv[1]
    if phase=='seal':seal()
    elif phase=='infer':infer()
    elif phase=='score':score()
    else:raise SystemExit('phase must be seal|infer|score')
