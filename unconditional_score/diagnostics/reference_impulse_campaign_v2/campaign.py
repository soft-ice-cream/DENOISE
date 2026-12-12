"""Presealed paired V2 reference-impulse campaign; simulation only."""
from __future__ import annotations
import copy,csv,hashlib,json,math,os,sys,time,uuid
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'diagnostics/reference_impulse_paired_v1'));import run as R
P=R.P; J=R.J; JREF=R.JREF; N=2048; SEED=731262011
OLD=R.D;GROUPS=('ALIGN_R0','ALIGN_R1');BRANCHES=R.BRANCHES
def rng(k):return np.random.default_rng(np.random.SeedSequence([SEED,k]))
def read(p):return R.read(p)
def put(p,z):R.put(p,z)
def sha(p):return R.sha(p)
def save(p,**kw):return R.save_npz(p,**kw)
def csvsave(p,rows):R.csv_save(p,rows)
def old_endpoint(b):
 meta=read(OLD/'CHECKPOINTS'/b/'latest.json');assert meta['step']==4000 and sha(meta['path'])==meta['sha256']
 z=torch.load(meta['path'],map_location='cpu',weights_only=False)
 assert z['step']==4000 and z['stream']['updates']==1000 and z['branch']==b and len(z['optimizer']['state'])==134
 return z,meta
def source():
 z=R.source();assert z['step']==3000 and len(z['optimizer']['state'])==134;return z
class Stream(R.Stream):
 def __init__(self,law,scale):
  self.law=law;self.scale=scale;self.r=rng(10);self.j=rng(11);self.s=rng(12);self.e=rng(13);self.updates=0
def pure(law,scale,count,purpose):
 r=rng(purpose);theta=law.theta(r,count);h,details=law.h(theta,r);return theta,h/scale,details,r
def prepare():
 assert not (D/'CAMPAIGN_PROTOCOL.json').exists(), 'campaign already prepared'
 src=source();r0={b:old_endpoint(b) for b in BRANCHES};assert r0[BRANCHES[0]][0]['stream']==r0[BRANCHES[1]][0]['stream']
 assert src['scale_v2']==r0[BRANCHES[0]][0]['scale_v2']==r0[BRANCHES[1]][0]['scale_v2']
 assert abs(P.G-1022.0828063074888)<1e-9 and abs(src['scale_v2']-.46501877117266288)<1e-15
 law=P.Law();scale=src['scale_v2'];scale_id=sha(ROOT/'diagnostics/pure_v2_4s_pilot/SCALE_V2_CALIBRATION.json')
 # 128 reference and 128 random-J development examples. Both use the frozen law.
 dr=rng(20);dt_ref=law.theta(dr,128);dh_ref,_=law.h(dt_ref,dr);dt_rand=law.theta(dr,128);dh_rand,_=law.h(dt_rand,dr);djr=P.drawJ(dr,128)
 dx=np.concatenate(((JREF*dh_ref/scale).astype(np.float32),(djr[:,None]*dh_rand/scale).astype(np.float32)))
 de=rng(21).standard_normal((3,256,N)).astype(np.float32)
 pth,ph,_,_=pure(law,scale,512,30);pref=(JREF*ph).astype(np.float32);pe=rng(31).standard_normal((512,N)).astype(np.float32)
 qth,qh,_,qr=pure(law,scale,256,32);qj=P.drawJ(qr,256);prand=(qj[:,None]*qh).astype(np.float32);qe=rng(33).standard_normal((256,N)).astype(np.float32)
 theta,h,details,_=pure(law,scale,64,40);clean=np.zeros((64,3,N),np.float64);mode=np.zeros(64,np.int32);freq=np.zeros((64,6));damp=np.zeros((64,6));coeff=np.zeros((64,3,6));t=np.arange(N)/512
 for i,row in enumerate(details):
  m=len(row['f']);mode[i]=m;freq[i,:m]=row['f'];damp[i,:m]=row['zeta'];Q=row['Q'];mass=row['mass'];beta=row['beta'];om=2*np.pi*row['f'];ze=row['zeta'];wd=om*np.sqrt(1-ze*ze)
  for ci in range(3):
   c=np.eye(m)[0] if ci==0 else np.eye(m)[-1] if ci==1 else ((np.eye(m)[0]+np.eye(m)[-1])/math.sqrt(2) if m>1 else np.eye(m)[0])
   co=(Q.T@(c/np.sqrt(mass)))*beta;coeff[i,ci,:m]=co
   clean[i,ci]=P.G/scale*np.sum((co/wd)[None]*np.exp(-t[:,None]*(ze*om)[None])*np.sin(t[:,None]*wd[None]),axis=1)
 assert np.max(abs(clean[:,0]-h))<1e-10
 e=rng(41).standard_normal((64,4,4,N)).astype(np.float32)
 y=(J[None,None,None,:,None]*clean[:,:,None,None,:]+.1*e[:,None]).astype(np.float32)
 z64=(JREF/float(J@J))*np.sum(J[None,None,None,:,None]*y.astype(np.float64),axis=3);z32=z64.astype(np.float32)
 # First 16 CROSS structures: nested L1/L4/L16 and eta=.05/.1/.2 conditions.
 extra=rng(42).standard_normal((16,4,12,N)).astype(np.float32)
 sens_z=[];sens_ref=[];sens_names=[]
 for name,jj,eta,ee in [('L1',J[:1],.1,e[:16,:,:1]),('L4',J,.1,e[:16]),('L16',np.tile(J,4),.1,np.concatenate([e[:16],extra],axis=2)),('ETA05',J,.05,e[:16]),('ETA20',J,.2,e[:16])]:
  sj=float(jj@jj);v=(jj[None,None,:,None]*clean[:16,0,None,None,:]+eta*ee).astype(np.float32);zz=(JREF/sj)*np.sum(jj[None,None,:,None]*v.astype(np.float64),axis=2)
  sens_z.append(zz.astype(np.float32));sens_ref.append(float(eta*JREF/math.sqrt(sj)));sens_names.append(name)
 paths={}
 paths['development']=save(D/'DEVELOPMENT.npz',x=dx,epsilon=de,kind=np.array(['REF']*128+['RAND']*128))
 paths['P_REF_TEST']=save(D/'P_REF_TEST.npz',x=pref,epsilon=pe,m=np.array([x['m'] for x in pth]))
 paths['P_RAND_TEST']=save(D/'P_RAND_TEST.npz',x=prand,epsilon=qe,J=qj,m=np.array([x['m'] for x in qth]))
 paths['FRF']=save(D/'FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz',clean=clean,x_ref=JREF*clean,y=y,sensor_epsilon=e,z64=z64,z32=z32,m=mode,f=freq,zeta=damp,residue=coeff,J=J,J_ref=np.array(JREF))
 paths['sensitivity']=save(D/'OBSERVATION_INFORMATION_SENSITIVITY.npz',condition=np.array(sens_names),z32=np.stack(sens_z),eta_eff=np.array(sens_ref),extra_epsilon=extra)
 srcids={'source_3000':{'path':str(R.SOURCE),'sha256':sha(R.SOURCE),'step':3000,'raw_sha256':R.parameter_hash(src['model']),'ema_sha256':R.parameter_hash(src['ema'])},'source_4000':{b:{'path':v[1]['path'],'sha256':v[1]['sha256'],'raw_sha256':R.parameter_hash(v[0]['model']),'ema_sha256':R.parameter_hash(v[0]['ema'])} for b,v in r0.items()},'scale_v2':scale,'scale_asset_sha256':scale_id,'modal_evaluator_sha256':sha(ROOT/'diagnostics/pure_v2_modal_identification/modal.py'),'legacy_report_sha256':sha(OLD/'REFERENCE_PRIOR_ALIGNMENT_REPORT.md')}
 assert srcids['legacy_report_sha256']=='ee49be02dcb1efb79e21e843be099bdecabe20613fdc10c6b8fff4c5e02d9cd1'
 put(D/'SOURCE_AND_ENDPOINT_IDENTITIES.json',srcids)
 protocol={'scope':'simulation_only','source':srcids,'root_seed':SEED,'source_steps':{'ALIGN_R0':4000,'ALIGN_R1':3000},'target_step':10000,'added_paired_updates':{'ALIGN_R0':6000,'ALIGN_R1':7000},'total_branch_updates_cap':26000,'train_wall_cap_seconds':10800,'global_wall_cap_seconds':28800,'report_reserve_seconds':1800,'network_inputs':['u','sigma'],'J_ref':JREF,'N':N,'fs':512,'scale_v2':scale,'sigma_data':1.,'training_sigma_support':[.003,1.],'development_steps':[4000,7000,10000],'P_REF_sigma':[.003,.01,.03,.05,.1,.3,1.],'P_RAND_sigma':[.05,.1],'no_SDE_until_numeric_gate':True,'posterior_calibration_status':'not_established'}
 put(D/'CAMPAIGN_PROTOCOL.json',protocol);put(D/'RNG_STREAM_MANIFEST.json',{'root_seed':SEED,'scheme':'numpy.default_rng(SeedSequence([root,purpose])), PCG64','purposes':{'10':'R1 structure/Q','11':'R1 J','12':'R1 sigma','13':'R1 epsilon','20':'development','21':'development epsilon','30':'P_REF','31':'P_REF epsilon','32':'P_RAND','33':'P_RAND epsilon','40':'FRF structures','41':'sensor epsilon','42':'sensitivity extra impacts','50':'SDE Brownian','51':'Brownian bridge','52':'Gaussian control','60':'bootstrap'},'R0':'restore saved stream from step4000'})
 put(D/'SEALED_DATA_MANIFEST.json',{'sha256':paths,'sealed_before_new_training':True})
 put(D/'GLOBAL_RESOURCE_LEDGER.json',{'start_time':time.time(),'paired_updates':{'ALIGN_R0':0,'ALIGN_R1':0},'branch_updates':0,'training_instances':0,'training_wall_seconds':0.,'non_SDE_forwards':0,'non_SDE_cap':50000,'pilot_score_forwards':0,'pilot_cap':229376,'formal_SDE_score_forwards':0,'formal_SDE_cap':4194304,'endpoint_D_forwards':0,'endpoint_D_cap':8192,'modal_order_fits':0,'modal_fit_cap':110000,'SDE_wall_seconds':0.,'SDE_wall_cap_seconds':10800})
 put(D/'CHECKPOINT_MANIFEST.json',{'source':srcids,'groups':{'ALIGN_R0':{},'ALIGN_R1':{}}})
 (D/'TARGET_AND_SIMULATION_CONTRACT.md').write_text(f'# 目标与模拟合同\n\n纯模拟理想冲量位移，N=2048，fs=512Hz，固定scale_v2={scale:.17g}，J_ref={JREF:.17g}。REF clean=J_ref*h，CONT clean=有符号log-uniform J*h；不加入clean白背景。网络仅输入u与sigma，标准DSM标签与原EDM转换不变。传感器噪声仅在外部观测，似然按已知J融合。\n',encoding='utf8')
 (D/'TRAINING_GENERATOR_EXPORT.json').write_text(json.dumps({'old_law_export_sha256':sha(ROOT/'diagnostics/pure_v2_4s_pilot/STRUCTURE_LAW_EXPORT.json'),'pilot_py_sha256':sha(ROOT/'diagnostics/pure_v2_4s_pilot/pilot.py'),'paired_v1_run_py_sha256':sha(OLD/'run.py'),'mixture':[.5,.5],'train_channel':'CROSS','source_scale':scale,'no_clean_jitter':True},indent=2)+'\n',encoding='utf8')
 # The legacy interval used per-structure means, while its point estimate was a total.
 leg=read(OLD/'OUTCOME_SUMMARY.json')['paired_new'];text=['# 旧表单位及别名复核','']
 for ch,v in leg.items():
  total=v['reference_minus_continue_detected'];n=v['structures'];lo,hi=v['detection_diff_bootstrap95']
  text.append(f'- {ch}: 总检出差 {total} 项；每结构均值差 {total/n:.6g} 项/结构；原bootstrap区间 [{lo:.6g},{hi:.6g}] 项/结构，乘以{n}后总数单位区间 [{lo*n:.6g},{hi*n:.6g}] 项。')
 text+=['','原主应用表按16结构显式复用m=1通道别名；原H/B²/V表DRIVE/MIX按15唯一计算结构。不同分母不得直接相减。旧报告和原CSV只读。','', '旧R0 torch全局RNG并非原3000状态；源配置dropout=0，注意力dropout_p=0。R0继续使用实际保存状态，不回写历史。']
 (D/'LEGACY_SUMMARY_UNITS_RECONCILIATION.md').write_text('\n'.join(text)+'\n',encoding='utf8')
 put(D/'status.json',{'state':'prepared','time':time.time(),'sealed':paths})
 print(json.dumps({'stage':'prepared','source':srcids['source_3000']['sha256'],'sealed':paths}),flush=True)
def dev(n,group,branch,step):
 with np.load(D/'DEVELOPMENT.npz',allow_pickle=False) as z:x=z['x'];e=z['epsilon']
 rows=[]
 for si,s in enumerate((.01,.05,.1)):
  u=(x+np.float32(s)*e[si]).astype(np.float32);_,q=P.d_predict(n,u,s,batch=4);eff=(u-x)/np.float32(s)
  for kind,sl in (('REF',slice(0,128)),('RAND',slice(128,256))):rows.append({'group':group,'branch':branch,'step':step,'kind':kind,'sigma':s,'delta_DSM_vs_zero':float(np.mean(q[sl]**2+2*q[sl]*eff[sl]))})
 csvsave(D/'DEVELOPMENT.csv',(list(csv.DictReader((D/'DEVELOPMENT.csv').open(encoding='utf-8-sig'))) if (D/'DEVELOPMENT.csv').exists() else [])+rows)
 return 768
def checkpoint(group,k,nets,emas,opts,stream,wall,state):
 start=4000 if group=='ALIGN_R0' else 3000;step=start+k;man=read(D/'CHECKPOINT_MANIFEST.json')
 for b in BRANCHES:
  z={'group':group,'branch':b,'step':step,'new_step':k,'seen':step*8,'model':nets[b].state_dict(),'ema':emas[b].state_dict(),'optimizer':opts[b].state_dict(),'stream':stream.state_dict(),'rng':P.state(),'source_sha256':man['source']['source_4000'][b]['sha256'] if group=='ALIGN_R0' else man['source']['source_3000']['sha256'],'scale_v2':stream.scale,'protocol_sha256':sha(D/'CAMPAIGN_PROTOCOL.json'),'training_wall_seconds':wall,'state':state}
  path=D/'CHECKPOINTS'/group/b/f'checkpoint_{step:05d}.pt';path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(z,temp);os.replace(temp,path)
  zz=torch.load(path,map_location='cpu',weights_only=False);assert zz['step']==step and zz['stream']['updates']==(1000+k if group=='ALIGN_R0' else k) and all(int(v['step'])==step for v in zz['optimizer']['state'].values())
  man['groups'][group][b]={'step':step,'new_step':k,'path':str(path),'sha256':sha(path),'state':state,'raw_sha256':R.parameter_hash(z['model']),'ema_sha256':R.parameter_hash(z['ema'])}
 put(D/'CHECKPOINT_MANIFEST.json',man)
def train_group(group):
 P.backend();proto=read(D/'CAMPAIGN_PROTOCOL.json');seals=read(D/'SEALED_DATA_MANIFEST.json')['sha256']
 for key,name in (('development','DEVELOPMENT.npz'),('P_REF_TEST','P_REF_TEST.npz'),('P_RAND_TEST','P_RAND_TEST.npz'),('FRF','FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz'),('sensitivity','OBSERVATION_INFORMATION_SENSITIVITY.npz')):assert sha(D/name)==seals[key]
 src=source();r0={b:old_endpoint(b)[0] for b in BRANCHES};start=proto['source_steps'][group];target=10000;law=P.Law();scale=src['scale_v2'];stream=Stream(law,scale)
 if group=='ALIGN_R0':
  assert r0[BRANCHES[0]]['stream']==r0[BRANCHES[1]]['stream'];stream.load(r0[BRANCHES[0]]['stream']);initial=r0
 else:initial={b:src for b in BRANCHES}
 assert not read(D/'CHECKPOINT_MANIFEST.json')['groups'][group], 'existing output; no automatic restart'
 nets={b:R.net(initial[b]['model']).train() for b in BRANCHES};emas={b:R.net(initial[b]['ema']).eval().requires_grad_(False) for b in BRANCHES}
 opts={b:torch.optim.AdamW(nets[b].parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0) for b in BRANCHES}
 for b in BRANCHES:opts[b].load_state_dict(copy.deepcopy(initial[b]['optimizer']))
 P.restore(initial[BRANCHES[0]]['rng']);assert stream.updates==(1000 if group=='ALIGN_R0' else 0)
 ledger=read(D/'GLOBAL_RESOURCE_LEDGER.json');used=ledger['training_wall_seconds'];begin=time.perf_counter();rows=[]
 checkpoint(group,0,nets,emas,opts,stream,used,'running')
 if group=='ALIGN_R1':ledger['non_SDE_forwards']+=dev(emas[BRANCHES[0]],group,'COMMON',3000);put(D/'GLOBAL_RESOURCE_LEDGER.json',ledger)
 try:
  with sdpa_kernel(SDPBackend.MATH):
   for k in range(1,target-start+1):
    if used+time.perf_counter()-begin>=10800 or time.time()>=ledger['start_time']+27000:break
    v0,v1,s,e,u0,u1,j=stream.draw();losses={}
    for b,v,u in ((BRANCHES[0],v0,u0),(BRANCHES[1],v1,u1)):
     n=nets[b];n.train();opt=opts[b];opt.zero_grad(set_to_none=True);ls=[]
     for i in range(0,8,2):
      vv,ss,ee,uu=P.tensors(v[i:i+2],s[i:i+2],e[i:i+2],u[i:i+2]);loss,_,_=P.loss_batch(n,vv,ss,ee,uu)
      if not torch.isfinite(loss):raise FloatingPointError('nonfinite '+b)
      (loss/4).backward();ls.append(float(loss))
     norm=float(torch.nn.utils.clip_grad_norm_(n.parameters(),1.))
     if not math.isfinite(norm):raise FloatingPointError('nonfinite gradient '+b)
     opt.step()
     with torch.no_grad():
      for a,p in zip(emas[b].parameters(),n.parameters()):a.lerp_(p,.005)
     losses[b]=(float(np.mean(ls)),norm)
    rows.append({'group':group,'new_step':k,'step':start+k,'shared_structures':8,'shared_J_sha256':hashlib.sha256(j.tobytes()).hexdigest() if k<=2 or k%100==0 else '', 'shared_sigma_sha256':hashlib.sha256(s.tobytes()).hexdigest() if k<=2 or k%100==0 else '', 'shared_epsilon_sha256':hashlib.sha256(e.tobytes()).hexdigest() if k<=2 or k%100==0 else '', 'input_cont_sha256':hashlib.sha256(u0.tobytes()).hexdigest() if k<=2 or k%100==0 else '', 'input_ref_sha256':hashlib.sha256(u1.tobytes()).hexdigest() if k<=2 or k%100==0 else '', 'loss_cont':losses[BRANCHES[0]][0],'loss_ref':losses[BRANCHES[1]][0],'grad_cont':losses[BRANCHES[0]][1],'grad_ref':losses[BRANCHES[1]][1],'lr':opts[BRANCHES[0]].param_groups[0]['lr']})
    if k%100==0:
     wall=used+time.perf_counter()-begin;ledger=read(D/'GLOBAL_RESOURCE_LEDGER.json');ledger['paired_updates'][group]=k;ledger['branch_updates']=2*sum(ledger['paired_updates'].values());ledger['training_instances']=16*sum(ledger['paired_updates'].values());ledger['training_wall_seconds']=wall;put(D/'GLOBAL_RESOURCE_LEDGER.json',ledger)
     csvsave(D/'TRAINING_BY_PAIR.csv',(list(csv.DictReader((D/'TRAINING_BY_PAIR.csv').open(encoding='utf-8-sig'))) if (D/'TRAINING_BY_PAIR.csv').exists() else [])+rows);rows=[]
     checkpoint(group,k,nets,emas,opts,stream,wall,'completed_training' if start+k==10000 else 'running')
     if start+k in (7000,10000):
      for b in BRANCHES:ledger['non_SDE_forwards']+=dev(emas[b],group,b,start+k)
      assert ledger['non_SDE_forwards']<=ledger['non_SDE_cap'];put(D/'GLOBAL_RESOURCE_LEDGER.json',ledger)
     print(json.dumps({'group':group,'step':start+k,'wall':round(wall,2)}),flush=True)
  if start+k<target:
   checkpoint(group,k,nets,emas,opts,stream,used+time.perf_counter()-begin,'resource_limited')
   put(D/'status.json',{'state':'resource_limited','group':group,'step':start+k,'time':time.time()})
  else:put(D/'status.json',{'state':'training_group_complete','group':group,'step':10000,'time':time.time()})
 except Exception as exc:
  p=D/'ERRORS.jsonl'
  with p.open('a',encoding='utf8') as f:f.write(json.dumps({'group':group,'step_attempted':start+k,'type':type(exc).__name__,'message':str(exc),'time':time.time()})+'\n')
  put(D/'status.json',{'state':'failed','group':group,'step_attempted':start+k,'time':time.time()});raise
def derive_sealed_truth():
 # Deterministic replay of already sealed P_REF structures, solely for later modal scoring.
 z=np.load(D/'P_REF_TEST.npz',allow_pickle=False);assert sha(D/'P_REF_TEST.npz')==read(D/'SEALED_DATA_MANIFEST.json')['sha256']['P_REF_TEST']
 law=P.Law();theta,h,_,_=pure(law,source()['scale_v2'],512,30)
 assert np.array_equal((JREF*h).astype(np.float32),z['x'])
 put(D/'P_REF_TRUTH_PARAMETERS.json',{'provenance':'deterministic_replay_of_sealed_seed_30','sealed_P_REF_sha256':sha(D/'P_REF_TEST.npz'),'exact_FP32_x_match':True,'records':[{'record':i,'source':t['source'],'m':t['m'],'f_Hz':np.asarray(t['f'][:t['m']]).tolist(),'zeta':np.asarray(t['zeta'][:t['m']]).tolist()} for i,t in enumerate(theta)]})
 print(json.dumps({'state':'truth_metadata_verified','records':512}),flush=True)
if __name__=='__main__':
 cmd=sys.argv[1] if len(sys.argv)>1 else ''
 if cmd=='prepare':prepare()
 elif cmd=='train_r0':train_group('ALIGN_R0')
 elif cmd=='train_r1':train_group('ALIGN_R1')
 elif cmd=='derive_truth':derive_sealed_truth()
 else:raise SystemExit('prepare|train_r0|train_r1')
