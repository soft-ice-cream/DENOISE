"""Frozen non-SDE campaign evaluation. All data come from sealed arrays."""
from __future__ import annotations
import csv,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
import campaign as C
from torch.nn.attention import sdpa_kernel,SDPBackend
D=C.D;ROOT=C.ROOT;R=C.R;P=C.P;J=C.J;JREF=C.JREF
sys.path.insert(0,str(ROOT/'diagnostics/pure_v2_modal_identification'));import modal as M
sys.path.insert(0,str(ROOT/'diagnostics/frf_length_noise_tradeoff_v1'));import analyze as FR
LABELS=('R0_CONT_4000','R0_REF_4000','R0_CONT_10000','R0_REF_10000','R1_CONT_10000','R1_REF_10000')
def identity():
 z=C.read(D/'CHECKPOINT_MANIFEST.json');old=C.read(C.OLD/'SOURCE_AND_BRANCH_IDENTITIES.json')
 assert z['source']['source_3000']['sha256']==C.sha(R.SOURCE)
 for g in C.GROUPS:
  for b in C.BRANCHES:
   a=z['groups'][g][b];assert a['step']==10000 and a['state']=='completed_training' and C.sha(a['path'])==a['sha256']
 return z
def models():
 ids=identity();P.backend();out={}
 for label,b in (('R0_CONT_4000','CONTINUE_J'),('R0_REF_4000','REFERENCE_J')):
  ck,_=C.old_endpoint(b);out[label]=R.net(ck['ema']).eval()
 for g,gi in (('ALIGN_R0','R0'),('ALIGN_R1','R1')):
  for b,bi in (('CONTINUE_J','CONT'),('REFERENCE_J','REF')):
   ck=torch.load(ids['groups'][g][b]['path'],map_location='cpu',weights_only=False)
   assert ck['step']==10000 and len(ck['optimizer']['state'])==134 and all(int(v['step'])==10000 for v in ck['optimizer']['state'].values())
   assert all(torch.isfinite(x).all() for x in ck['model'].values()) and all(torch.isfinite(x).all() for x in ck['ema'].values())
   out[f'{gi}_{bi}_10000']=R.net(ck['ema']).eval()
 return out
def account(n=0,fits=0):
 a=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');a['non_SDE_forwards']+=n;a['modal_order_fits']+=fits
 assert a['non_SDE_forwards']<=a['non_SDE_cap'] and a['modal_order_fits']<=a['modal_fit_cap'];C.put(D/'GLOBAL_RESOURCE_LEDGER.json',a)
def infer(n,u,s,batch=4):
 u=np.asarray(u,np.float32);dd=[];qq=[];n.eval()
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for i in range(0,len(u),batch):
   x=torch.as_tensor(u[i:i+batch,None],device='cuda');ss=torch.full((len(x),),float(s),device='cuda');f=n.raw(x,ss);a=ss[:,None,None].square()+1.;q=-ss[:,None,None]*x/a+f/a.sqrt();d=x+ss[:,None,None]*q
   assert torch.isfinite(q).all() and torch.isfinite(d).all();qq.append(q[:,0].cpu().numpy());dd.append(d[:,0].cpu().numpy())
 account(len(u));return np.concatenate(dd),np.concatenate(qq)
def risk():
 nets=models();sealed=C.read(D/'SEALED_DATA_MANIFEST.json')['sha256'];rows=[]
 for kind,file,sig in [('REF','P_REF_TEST.npz',(.003,.01,.03,.05,.1,.3,1.)),('RAND','P_RAND_TEST.npz',(.05,.1))]:
  assert C.sha(D/file)==sealed['P_'+kind+'_TEST'];z=np.load(D/file,allow_pickle=False);x=z['x'];eps=z['epsilon']
  for s in sig:
   u=(x+np.float32(s)*eps).astype(np.float32);eff=(u-x)/np.float32(s);pred={};dout={}
   for label,n in nets.items():
    d,q=infer(n,u,s);pred[label]=q;dout[label]=d
    delta=np.mean(q.astype(np.float64)**2+2*q.astype(np.float64)*eff,axis=1)
    mse=np.mean((d.astype(np.float64)-x)**2,axis=1)
    for i in range(len(x)):rows.append({'dataset':kind,'record':i,'sigma':s,'model':label,'delta_DSM_vs_zero':float(delta[i]),'D_MSE':float(mse[i])})
   for i in range(len(x)):
    for a,b in (('R0_REF_10000','R0_CONT_10000'),('R1_REF_10000','R1_CONT_10000'),('R0_REF_4000','R0_CONT_4000')):
     qa=pred[a][i].astype(np.float64);qb=pred[b][i].astype(np.float64)
     rows.append({'dataset':kind,'record':i,'sigma':s,'model':a+'_minus_'+b,'paired_delta_DSM':float(np.mean((qa-qb)*(qa+qb+2*eff[i])))})
   C.save(D/'FULL_PREDICTIONS'/f'{kind}_sigma_{str(s).replace(".","p")}.npz',x=x,u=u,epsilon_drawn=eps,epsilon_effective=eff,**{label+'__D':dout[label] for label in LABELS},**{label+'__q':pred[label] for label in LABELS})
   if kind=='REF' and s==.05:
    C.save(D/'FULL_PREDICTIONS/P_REF_005_D.npz',x=x,u=u,epsilon=eps,**{k:v for k,v in dout.items()})
 C.csvsave(D/'SCORE_AND_D_BY_PAIR.csv',rows);print(json.dumps({'stage':'risk','forwards':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['non_SDE_forwards']}),flush=True)
def legacy_dev():
 nets=models();count=0
 for label in ('R0_CONT_4000','R0_REF_4000'):
  group='ALIGN_R0';branch='CONTINUE_J' if label=='R0_CONT_4000' else 'REFERENCE_J'
  count+=C.dev(nets[label],group,branch,4000)
 led=C.read(D/'GLOBAL_RESOURCE_LEDGER.json');led['non_SDE_forwards']+=count;assert led['non_SDE_forwards']<=led['non_SDE_cap'];C.put(D/'GLOBAL_RESOURCE_LEDGER.json',led)
 print(json.dumps({'stage':'legacy_dev','forwards':count}),flush=True)
def frf():
 nets=models();sealed=C.read(D/'SEALED_DATA_MANIFEST.json')['sha256'];assert C.sha(D/'FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz')==sealed['FRF']
 z=np.load(D/'FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz',allow_pickle=False);rows=[];wave={};spectra={};metadata=[];scale=C.source()['scale_v2']
 for si in range(64):
  m=int(z['m'][si]);f=z['f'][si,:m];ze=z['zeta'][si,:m]
  for ci,ch in enumerate(('CROSS','DRIVE','MIX')):
   if m==1 and ci>0:continue
   co=z['residue'][si,ci,:m];hc,hs,_,_=FR.frfs(f,ze,co,M.FREQ,512,2048);hc/=scale;hs/=scale
   for block in range(4):
    key=f'R{si}__{ch}__b{block}';y=z['y'][si,ci,block];u=z['z32'][si,ci,block];target=z['x_ref'][si,ci];hn=np.fft.rfft(target)/(512*JREF)
    yfft=np.fft.rfft(y.astype(np.float64),axis=-1);hraw=np.sum(J[:,None]*yfft,axis=0)/(512*float(J@J));pred={'RAW':u.astype(np.float64)};fr={'RAW':hraw}
    for label,n in nets.items():
     d,_=infer(n,u[None],.05,batch=1);pred[label]=d[0];fr[label]=np.fft.rfft(d[0].astype(np.float64))/(512*JREF)
    for method in ('RAW',*LABELS):
     h=fr[method];d=pred[method].astype(np.float64);diff=h[M.MASK]-hn[M.MASK]
     row={'domain':'new','structure':f'R{si}','channel':ch,'block':block,'method':method,'common_MSE':float(np.mean((d-target)**2)),'E2_H_N_clean':float(np.sum(abs(diff)**2)/np.sum(abs(hn[M.MASK])**2)),'E2_H_sampled':float(np.sum(abs(h[M.MASK]-hs[M.MASK])**2)/np.sum(abs(hs[M.MASK])**2)),'E2_H_cont':float(np.sum(abs(h[M.MASK]-hc[M.MASK])**2)/np.sum(abs(hc[M.MASK])**2))}
     rows.append(row);wave[key+'__'+method]=np.asarray(d,np.float32);spectra[key+'__'+method]=h
    for name,val in (('H_N_clean',hn),('H_sampled',hs),('H_cont',hc)):spectra[key+'__'+name]=val
    for jj in range(4):spectra[key+f'__RAW_J{jj}']=yfft[jj]/(512*J[jj])
    metadata.append({'key':key,'structure':f'R{si}','channel':ch,'block':block,'f':f.tolist(),'zeta':ze.tolist(),'m1_alias':False})
 C.save(D/'FRF_FULL_COMPLEX/new_waveforms.npz',**wave);C.save(D/'FRF_FULL_COMPLEX/new_complex.npz',**spectra)
 C.csvsave(D/'FRF_METRICS.csv',rows);C.put(D/'FRF_GROUPS.json',metadata)
 print(json.dumps({'stage':'frf','groups':len(metadata),'forwards':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['non_SDE_forwards']}),flush=True)
def sensitivity():
 nets=models();z=np.load(D/'OBSERVATION_INFORMATION_SENSITIVITY.npz',allow_pickle=False);f=np.load(D/'FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz',allow_pickle=False);main=np.load(D/'FRF_FULL_COMPLEX/new_waveforms.npz',allow_pickle=False);out={};rows=[]
 for ci,name in enumerate(z['condition']):
  s=float(z['eta_eff'][ci]);obs=z['z32'][ci];target=f['x_ref'][:16,0]
  for method in ('RAW',*LABELS):
   if str(name)=='L4':
    d=np.stack([[main[f'R{si}__CROSS__b{block}__{method}'] for block in range(4)] for si in range(16)])
    assert np.max(abs(d.astype(np.float64)-obs))<1e-5 if method=='RAW' else True
   else:d=obs if method=='RAW' else infer(nets[method],obs.reshape(-1,2048),s)[0].reshape(16,4,2048)
   out[str(name)+'__'+method]=d.astype(np.float32)
   for si in range(16):
    hn=np.fft.rfft(target[si])/(512*JREF)
    for b in range(4):
     h=np.fft.rfft(d[si,b].astype(np.float64))/(512*JREF)
     rows.append({'condition':str(name),'eta_eff':s,'structure':f'R{si}','block':b,'method':method,'common_MSE':float(np.mean((d[si,b].astype(np.float64)-target[si])**2)),'E2_H_N_clean':float(np.sum(abs(h[M.MASK]-hn[M.MASK])**2)/np.sum(abs(hn[M.MASK])**2))})
 C.save(D/'FRF_FULL_COMPLEX/sensitivity_D.npz',**out);C.csvsave(D/'INFORMATION_SENSITIVITY_METRICS.csv',rows)
 print(json.dumps({'stage':'sensitivity','forwards':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['non_SDE_forwards']}),flush=True)
def old_fixed():
 nets=models();joint=ROOT/'diagnostics/pure_v2_joint_impact_v1';z=np.load(joint/'FUSED_OBSERVATIONS.npz',allow_pickle=False);ids=z['group_id'];u=z['z32'];rows=[];wave={}
 for i,key in enumerate(ids):
  if not str(key).startswith('fixed__'):continue
  for label in ('R0_CONT_10000','R0_REF_10000','R1_CONT_10000','R1_REF_10000'):
   d,_=infer(nets[label],u[i:i+1],.05,batch=1);wave[str(key)+'__'+label]=d[0]
 C.save(D/'FRF_FULL_COMPLEX/old_fixed_new_waveforms.npz',**wave)
 print(json.dumps({'stage':'old_fixed','forwards':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['non_SDE_forwards']}),flush=True)
def modal():
 meta=C.read(D/'FRF_GROUPS.json');sp=np.load(D/'FRF_FULL_COMPLEX/new_complex.npz',allow_pickle=False);rows=[];failed=[]
 for g in meta:
  methods=('RAW',*LABELS,'H_N_clean','H_sampled') if g['block']==0 else ('RAW',*LABELS)
  for method in methods:
   key=g['key']+'__'+method;path=D/'MODAL_ALL_ORDERS'/f'{key}.json'
   if path.exists():item=C.read(path)
   else:
    account(fits=12)
    try:
     poles,fits=M.fit_curve(sp[key],key);chains=M.stable_chains(poles,key);error=None
    except Exception as exc:poles=[];fits=[];chains=[];error=type(exc).__name__+': '+str(exc);failed.append({'key':key,'error':error})
    item={'poles':poles,'fits':fits,'chains':chains,'error':error};C.put(path,item)
   scored=M.score_truth(item['chains'],g['f'],g['zeta'])
   rows.append({'domain':'new','structure':g['structure'],'channel':g['channel'],'block':g['block'],'method':method,'matched':sum(r['matched_chain'] is not None for r in scored),'missed':sum(r['matched_chain'] is None for r in scored),'extra':len(item['chains'])-sum(r['matched_chain'] is not None for r in scored),'empty':not item['chains'],'numeric_failure':item['error'] is not None,'truth_count':len(g['f'])})
   for r in scored:rows.append({'domain':'new','structure':g['structure'],'channel':g['channel'],'block':g['block'],'method':method,**r})
 C.csvsave(D/'MODAL_TRANSITIONS_AND_COMMON_ERRORS.csv',rows);C.put(D/'MODAL_FAILURES.json',failed)
 print(json.dumps({'stage':'modal','fits':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['modal_order_fits'],'failures':len(failed)}),flush=True)
def modal_sensitivity():
 data=np.load(D/'FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz',allow_pickle=False);z=np.load(D/'FRF_FULL_COMPLEX/sensitivity_D.npz',allow_pickle=False);rows=[];failure=[]
 for name in ('L1','L16','ETA05','ETA20'):
  for si in range(16):
   m=int(data['m'][si]);f=data['f'][si,:m].tolist();ze=data['zeta'][si,:m].tolist()
   for block in range(4):
    for method in ('RAW',*LABELS):
     curve=f'{name}__R{si}__b{block}__{method}';path=D/'MODAL_ALL_ORDERS'/f'{curve}.json'
     if path.exists():item=C.read(path)
     else:
      account(fits=12);wave=z[name+'__'+method][si,block];h=np.fft.rfft(wave.astype(np.float64))/(512*JREF)
      try:poles,fits,chains=(*M.fit_curve(h,curve),None);chains=M.stable_chains(poles,curve);error=None
      except Exception as exc:poles=[];fits=[];chains=[];error=type(exc).__name__+': '+str(exc);failure.append({'curve':curve,'error':error})
      item={'poles':poles,'fits':fits,'chains':chains,'error':error};C.put(path,item)
     scored=M.score_truth(item['chains'],f,ze)
     rows.append({'condition':name,'structure':f'R{si}','block':block,'method':method,'matched':sum(r['matched_chain'] is not None for r in scored),'missed':sum(r['matched_chain'] is None for r in scored),'extra':len(item['chains'])-sum(r['matched_chain'] is not None for r in scored),'empty':not item['chains'],'numeric_failure':item['error'] is not None})
     for r in scored:rows.append({'condition':name,'structure':f'R{si}','block':block,'method':method,**r})
 C.csvsave(D/'SENSITIVITY_MODAL.csv',rows);C.put(D/'SENSITIVITY_MODAL_FAILURES.json',failure)
 print(json.dumps({'stage':'sensitivity_modal','fits':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['modal_order_fits'],'failures':len(failure)}),flush=True)
def old_modal():
 data=np.load(ROOT/'diagnostics/pure_v2_4s_pilot/V2_FRF_CONFIRMATION.npz',allow_pickle=False);z=np.load(D/'FRF_FULL_COMPLEX/old_fixed_new_waveforms.npz',allow_pickle=False);rows=[];frf=[];failure=[];complexout={}
 for si,(name,f,ze,_) in enumerate(M.fixed_systems()):
  x=JREF*data['fixed_clean'][si,0].astype(np.float64)/J[0];hn=np.fft.rfft(x)/(512*JREF)
  for block in range(4):
   key=f'fixed__{name}__fixed__b{block}'
   for method in ('R0_CONT_10000','R0_REF_10000','R1_CONT_10000','R1_REF_10000'):
    curve=key+'__'+method;d=z[curve];h=np.fft.rfft(d.astype(np.float64))/(512*JREF);complexout[curve]=h
    frf.append({'structure':name,'block':block,'method':method,'common_MSE':float(np.mean((d.astype(np.float64)-x)**2)),'E2_H_N_clean':float(np.sum(abs(h[M.MASK]-hn[M.MASK])**2)/np.sum(abs(hn[M.MASK])**2))})
    path=D/'MODAL_ALL_ORDERS'/f'{curve}.json';account(fits=12)
    try:poles,fits=M.fit_curve(h,curve);chains=M.stable_chains(poles,curve);error=None
    except Exception as exc:poles=[];fits=[];chains=[];error=type(exc).__name__+': '+str(exc);failure.append({'curve':curve,'error':error})
    item={'poles':poles,'fits':fits,'chains':chains,'error':error};C.put(path,item)
    score=M.score_truth(chains,f,ze)
    rows.append({'structure':name,'block':block,'method':method,'matched':sum(r['matched_chain'] is not None for r in score),'missed':sum(r['matched_chain'] is None for r in score),'extra':len(chains)-sum(r['matched_chain'] is not None for r in score),'empty':not chains,'numeric_failure':error is not None})
    for r in score:rows.append({'structure':name,'block':block,'method':method,**r})
 C.save(D/'FRF_FULL_COMPLEX/old_fixed_new_complex.npz',**complexout);C.csvsave(D/'OLD_FIXED_FRF.csv',frf);C.csvsave(D/'OLD_FIXED_MODAL.csv',rows);C.put(D/'OLD_FIXED_MODAL_FAILURES.json',failure)
 print(json.dumps({'stage':'old_modal','fits':C.read(D/'GLOBAL_RESOURCE_LEDGER.json')['modal_order_fits'],'failures':len(failure)}),flush=True)
if __name__=='__main__':
 cmd=sys.argv[1]
 try:{'legacy_dev':legacy_dev,'risk':risk,'frf':frf,'sensitivity':sensitivity,'old':old_fixed,'modal':modal,'sensitivity_modal':modal_sensitivity,'old_modal':old_modal}[cmd]()
 except Exception as exc:
  with (D/'ERRORS.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'stage':'evaluation_'+cmd,'type':type(exc).__name__,'message':str(exc),'time':time.time()})+'\n')
  raise
