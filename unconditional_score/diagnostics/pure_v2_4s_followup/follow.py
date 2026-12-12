"""One continuation of the frozen pure-v N2048 pilot, with sealed coupled-output holdout."""
import os,sys,json,csv,math,time,copy,hashlib,uuid,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'diagnostics/pure_v2_4s_pilot';sys.path.insert(0,str(SOURCE));import pilot as P
sys.path.insert(0,str(ROOT/'diagnostics/frf_length_noise_tradeoff_v1'));import analyze as FR
SEED=731261205;N=2048;ETA=.1;J=P.J4;SIG=P.SIG;CAP=4200
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return P.sha(p)
def put(name,z):
 p=HERE/name;t=HERE/(name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');os.replace(t,p)
def archive(name,**items):
 p=HERE/name;t=HERE/(name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**items)
 os.replace(t,p);return sha(p)
def csvwrite(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def csvread(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rgen(k):return np.random.default_rng(np.random.SeedSequence([SEED,k]))
def source():
 manifest=read(SOURCE/'CHECKPOINT_MANIFEST.json')['checkpoints'];final=next(x for x in manifest if x['step']==1000);assert sha(final['path'])==final['sha256']
 ck=torch.load(final['path'],map_location='cpu',weights_only=False);assert ck['step']==ck['seen']//8==ck['stream']['updates']==1000 and ck['state']=='completed_training';assert ck['config']==read(SOURCE/'V2_PROTOCOL.json')
 assert all(int(x['step'])==1000 for x in ck['optimizer']['state'].values())
 s=read(SOURCE/'SCALE_V2_CALIBRATION.json')['scale_v2'];assert ck['scale_v2']==s
 report=SOURCE/'PURE_V2_4S_PILOT_REPORT.md';assert sha(report)=='3fa6215497b4fd39714169e69e13ccf2e3316dac26f76a5b8fdbac3c9f885310'
 return ck,final
def model(weights):
 net=P.core.PreconditionedScore(P.MODELCFG,1.).cuda().eval();net.load_state_dict(weights,strict=True);assert all(torch.isfinite(q).all() for q in net.state_dict().values());return net
def account(add):
 z=read(HERE/'COMPUTE_ACCOUNTING.json');z['evaluation_forward_equivalent']+=add;assert z['evaluation_forward_equivalent']<=CAP;put('COMPUTE_ACCOUNTING.json',z)
def reconciliation(ck):
 p=np.load(SOURCE/'V2_MATCHED_CONFIRMATION.npz');sidx=int(np.where(SIG==.1)[0][0]);risk=p['epsilon_risk'][sidx];meas=p['epsilon_meas'];assert risk.shape==meas.shape==(128,N)
 net=model(ck['ema']);v=p['v'].astype(np.float32);u=(v+ETA*meas).astype(np.float32);D,q=P.d_predict(net,u,ETA);account(128)
 ep_eff=(u-v)/ETA;lhs=np.mean((D-v)**2-(u-v)**2,axis=1)/ETA**2;rhs=np.mean(q*q+2*q*ep_eff,axis=1);delta=lhs-rhs
 old=csvread(SOURCE/'SCORE_AND_D_METRICS.csv');old_d=np.array([float(x['MSE_v']) for x in old if x.get('method')=='D']);assert len(old_d)==128
 actual_d=np.mean((D-v)**2,axis=1);max_old=float(np.max(abs(actual_d-old_d)));assert max_old<3e-6 and float(np.max(abs(delta)))<5e-5
 oldrisk=np.array([float(x['value']) for x in old if x.get('metric')=='delta_risk_vs_q0' and float(x['sigma'])==.1]);assert len(oldrisk)==128
 info={'source_risk_epsilon_sha':hashlib.sha256(risk.tobytes()).hexdigest(),'source_D_epsilon_sha':hashlib.sha256(meas.tobytes()).hexdigest(),'different_noise_arrays':not np.array_equal(risk,meas),'risk_epsilon_vs_measurement_max_abs':float(np.max(abs(risk-meas))),'FP32_epsilon_eff_vs_measurement_max_abs':float(np.max(abs(ep_eff-meas))),'same_input_identity_max_abs':float(np.max(abs(delta))),'same_input_identity_mean_lhs':float(lhs.mean()),'same_input_identity_mean_rhs':float(rhs.mean()),'old_separate_input_risk_mean':float(oldrisk.mean()),'old_D_MSE_reproduction_max_abs':max_old,'model':'step1000 EMA','new_forward_equivalent':128,'conclusion':'Historical risk and D rows used different epsilon; same-input algebra is consistent.'}
 put('SAME_INPUT_RECONCILIATION.json',info)
 (HERE/'SAME_INPUT_SCORE_D_RECONCILIATION.md').write_text('# 同输入DSM风险与D恒等式\n\n旧σ=.1风险使用epsilon_risk，D使用独立epsilon_meas，故旧汇总数不能逐值相等。固定1000步EMA对相同128条D输入新增一次前向，同时取F导出的稳定q和D；逐条恒等式最大残差'+f'{info["same_input_identity_max_abs"]:.6g}'+',旧D逐条MSE复现最大差'+f'{max_old:.6g}'+'。FP32实际epsilon_eff=(u-v)/.1与生成epsilon分列见JSON。未改旧报告或权重。\n',encoding='utf8')
 return info
def theta_records(law,r,n,scale):
 theta=law.theta(r,n);h,details=law.h(theta,r);j=P.drawJ(r,n);v=(j[:,None]*h/scale).astype(np.float32)
 f=np.stack([z['f'] for z in theta]);ze=np.stack([z['zeta'] for z in theta]);m=np.array([z['m'] for z in theta]);latent=np.array([json.dumps(z['latent']) for z in theta]);H=np.zeros((n,N,6),dtype=np.float32);q=np.zeros((n,6,6));coeff=np.zeros((n,6))
 for i,row in enumerate(details):
  mm=m[i];H[i,:,:mm]=row['basis']/scale;q[i,:mm,:mm]=row['Q'];coeff[i,:mm]=row['beta']*row['gamma']
 return {'theta':theta,'details':details,'v':v,'J':j,'f':f,'zeta':ze,'m':m,'latent':latent,'H':H,'Q':q,'coeff':coeff}
def seal(ck):
 law=P.Law();scale=ck['scale_v2'];r=rgen(10);p=theta_records(law,r,128,scale);eps=rgen(11).standard_normal((128,N)).astype(np.float32);us=np.stack([(p['v']+np.float32(s)*eps).astype(np.float32) for s in SIG]);assert np.array_equal(us[3],(p['v']+np.float32(ETA)*eps).astype(np.float32))
 psha=archive('NEW_MATCHED_P2.npz',v=p['v'],u=us,epsilon_reference=eps,H=p['H'],Q=p['Q'],f=p['f'],zeta=p['zeta'],m=p['m'],J=p['J'],source=np.array([z['source'] for z in p['theta']]),latent=p['latent'],sigma=SIG)
 r=rgen(20);z=theta_records(law,r,8,scale);noise=rgen(21).standard_normal((8,4,4,N)).astype(np.float32);clean=np.zeros((8,3,4,N),dtype=np.float32);observed=np.zeros((8,3,4,4,N),dtype=np.float32);residue=np.zeros((8,3,6));alias=[];support=[]
 for i,row in enumerate(z['details']):
  mm=z['m'][i];q=row['Q'];mass=row['mass'];beta=row['beta'];f=row['f'];ze=row['zeta'];omega=2*np.pi*f;alpha=ze*omega;wd=omega*np.sqrt(1-ze*ze);t=np.arange(N)/512
  couts=[np.eye(mm)[0],np.eye(mm)[-1],(np.eye(mm)[0]+np.eye(mm)[-1])/math.sqrt(2) if mm>1 else np.eye(mm)[0]]
  for k,c in enumerate(couts):
   gamma=q.T@(c/np.sqrt(mass));coef=gamma*beta;residue[i,k,:mm]=coef;h=P.G/scale*np.sum((coef/wd)[None,:]*np.exp(-alpha[None,:]*t[:,None])*np.sin(wd[None,:]*t[:,None]),axis=1)
   clean[i,k]=J[:,None]*h[None];observed[i,k]=(clean[i,k][None]+ETA*noise[i]).astype(np.float32)
   cm=float(c@(np.eye(mm)[-1]/mass));ss=float(coef.sum());assert abs(cm-ss)<1e-12
   support.append({'family':'heldout','record_id':i,'coupling':['CROSS','DRIVE','MIX'][k],'m':int(mm),'M_diagonal':mass.tolist(),'b':np.eye(mm)[-1].tolist(),'c':c.tolist(),'sum_residues':ss,'cTMinvb':cm,'initial_output_velocity_per_J':P.G/scale*ss,'coordinate_scale':scale,'output_RMS_unit_J':float(np.sqrt(np.mean(h*h))),'alias_m1':bool(mm==1)})
  if mm==1:assert np.array_equal(observed[i,0],observed[i,1]) and np.array_equal(observed[i,0],observed[i,2]);alias.append(i)
 csha=archive('NEW_COUPLING_FRF.npz',clean=clean,observed=observed,noise=noise,residue=residue,m=z['m'],f=z['f'],zeta=z['zeta'],Q=z['Q'],latent=z['latent'],J=J,alias_m1=np.array(alias))
 oldf=SOURCE/'V2_FRF_CONFIRMATION.npz';fsha=sha(oldf)
 csvwrite('COUPLING_SUPPORT.csv',support)
 put('FOLLOWUP_DATA_MANIFEST.json',{'root_seed_eval':SEED,'generator':'NumPy PCG64 SeedSequence([731261205,purpose])','software':{'numpy':np.__version__,'torch':torch.__version__},'purposes':{'10':'matched theta,Q,J','11':'shared P2 epsilon','20':'8 coupled theta,Q','21':'shared sensor epsilon','30':'cluster bootstrap'},'new_P2_sha':psha,'new_coupling_sha':csha,'old_fixed_FRF_sha':fsha,'m1_alias_records':alias,'sealed_before_new_updates':True,'sample_count':{'P2':128,'new_structures':8,'max_coupling_observations':384,'old_fixed_observations':96}})
 (HERE/'SIMULATION_GENERATION_AND_SCALING.md').write_text(f'# 新确认数据\n\n根种子{SEED}，独立purpose映射与SHA见manifest。纯机械clean=J×解析冲量响应/旧固定scale_v2={scale:.12g}；G={P.G}，eta_model=.1，eta_raw={.1*scale:.12g}。匹配P2为128独立结构，六尺度复用同一个FP32 epsilon；挑战域为8个新结构，每结构CROSS/DRIVE/MIX三测量通道、四J、四独立噪声block，通道共享同一次epsilon。m=1时三通道精确别名。固定六系统只读复用旧观测。没有逐记录归一化。\n',encoding='utf8')
 return p,support
def coupling_audit(ck,p,support):
 rows=[];scale=ck['scale_v2']
 for i in range(128):
  m=int(p['m'][i]);q=p['Q'][i,:m,:m];mass=1+.2*np.arange(m);beta=q.T@(np.eye(m)[-1]/np.sqrt(mass));gamma=q.T@(np.eye(m)[0]/np.sqrt(mass));res=beta*gamma;cm=float(np.eye(m)[0]@(np.eye(m)[-1]/mass));assert abs(res.sum()-cm)<1e-5
  H=p['H'][i,:,:m].astype(np.float64);sv=np.linalg.svd(H,compute_uv=False);tol=max(H.shape)*np.finfo(np.float32).eps*sv[0]
  rows.append({'family':'matched_P2','record_id':i,'m':m,'M_diagonal':mass.tolist(),'b':np.eye(m)[-1].tolist(),'c':np.eye(m)[0].tolist(),'sum_residues':float(res.sum()),'cTMinvb':cm,'analytic_initial_output_velocity':float(P.G/scale*p['J'][i]*cm),'rank_H':int((sv>tol).sum()),'rank_threshold':float(tol),'H_columns':'damped sine modal impulse terms gamma_j beta_j exp(-alpha_j t)sin(wd_j t)/wd_j; no cosine columns','coordinate_scale':scale})
 for i,(name,f,z,c) in enumerate(FR.SYSTEMS):
  mm=len(f);cm=float(sum(c));rows.append({'family':'fixed_development','record_id':name,'m':mm,'M_diagonal':[1.]*mm,'b':[1.]*mm,'c':c,'sum_residues':cm,'cTMinvb':cm,'analytic_initial_output_velocity':P.G/scale*cm,'rank_H':None,'rank_threshold':None,'coordinate_scale':scale})
 csvwrite('MEASUREMENT_COUPLING_SUPPORT.csv',rows+support)
 (HERE/'MEASUREMENT_COUPLING_SUPPORT.md').write_text('# 输入输出耦合覆盖\n\n训练与匹配P2的m>1：M对角、b=e_last、c=e_first，因此sum(beta*gamma)=cᵀM⁻¹b=0，解析初始输出速度为0；m=1非零。固定F4使用b=ones、c=[1,.6,-.4]，残量和=1.2，属于不同测量合同。挑战留出对同一8个结构固定CROSS/DRIVE/MIX；同位与混合通道并未加入训练。该差异不单独证明模型失败根因，因为输出能量和SNR也改变。逐记录b,c,M、残量、rank及阈值见CSV。\n',encoding='utf8')

def prepare():
 P.backend();ck,src=source()
 if not (HERE/'COMPUTE_ACCOUNTING.json').exists():put('COMPUTE_ACCOUNTING.json',{'state':'preparing','evaluation_forward_equivalent':0,'evaluation_forward_cap':CAP,'new_training_updates':0,'new_training_instances':0,'new_SDE_paths':0,'new_modal_fits':0})
 recon=read(HERE/'SAME_INPUT_RECONCILIATION.json') if (HERE/'SAME_INPUT_RECONCILIATION.json').exists() else reconciliation(ck)
 assert read(HERE/'COMPUTE_ACCOUNTING.json')['evaluation_forward_equivalent']==128
 p,support=seal(ck);coupling_audit(ck,p,support)
 files={str(q):sha(q) for q in [SOURCE/'checkpoint_1000.pt',SOURCE/'V2_PROTOCOL.json',SOURCE/'SCALE_V2_CALIBRATION.json',SOURCE/'V2_DEVELOPMENT.npz',SOURCE/'V2_MATCHED_CONFIRMATION.npz',SOURCE/'V2_FRF_CONFIRMATION.npz',SOURCE/'PURE_V2_4S_PILOT_REPORT.md',SOURCE/'FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz',SOURCE/'FRF_REFERENCE_AND_GAIN_PHASE_METRICS.csv',ROOT/'train_score.py',ROOT/'experiments/continuous_modal_local_v1/data_continuous.py',ROOT/'experiments/continuous_modal_broad_v1_controlled/data_law.py']}
 put('SOURCE_AND_CHECKPOINT_IDENTITIES.json',{'files':files,'source_checkpoint_sha':src['sha256'],'source_step':1000,'raw_param_count':len(ck['model']),'ema_param_count':len(ck['ema']),'optimizer_slots':len(ck['optimizer']['state']),'stream_updates':ck['stream']['updates'],'old_report_matches_uploaded_sha':True,'new_training_from_old_exact_state':True})
 put('FOLLOWUP_PROTOCOL.json',{'science':'pure_v force response, no sensor background in clean','N':N,'fs':512,'eta':ETA,'source_step':1000,'target_step':3000,'new_updates_cap':2000,'new_train_instances_cap':16000,'new_train_wall_cap_seconds':900,'development_steps':[2000,3000],'EMA_decay':.995,'old_config_sha':sha(SOURCE/'V2_PROTOCOL.json'),'source_checkpoint_sha':src['sha256'],'new_root_seed_eval':SEED,'matched_P2_records':128,'coupling_structures':8,'fixed_systems_old_data_only':6,'SDE_paths':0,'new_branches':0,'new_training_distribution':'none; exact saved RNG stream continuation'})
 (HERE/'ALL_CASES_AND_COSTS.md').write_text('# 预算和案例账\n\n新匹配P2 128独立结构；耦合留出8独立结构×三通道，m=1通道别名；旧固定六系统只读复用。正式新更新≤2000、训练墙钟≤900秒。正式之外模型前向≤4200条等价记录，已包含同输入核对128。完整使用量见COMPUTE_ACCOUNTING.json。无新SDE、模态拟合或旧训练重跑。\n',encoding='utf8')
 put('status.json',{'state':'prepared','source_step':1000,'same_input_explained':recon['different_noise_arrays'],'data_sealed':True,'time':time.time()})
 print(json.dumps({'state':'prepared','same_input_max_residual':recon['same_input_identity_max_abs'],'new_data_sha':read(HERE/'FOLLOWUP_DATA_MANIFEST.json')['new_coupling_sha']}),flush=True)
def dev_score(net,step):
 src=read(SOURCE/'RNG_STREAM_MANIFEST.json')['data_sha'];assert sha(SOURCE/'V2_DEVELOPMENT.npz')==src['development'];d=np.load(SOURCE/'V2_DEVELOPMENT.npz');rows=[]
 for si,s in enumerate(SIG):
  u=(d['v']+np.float32(s)*d['epsilon'][si]).astype(np.float32);_,q=P.d_predict(net,u,s);account(128);eps=(u-d['v'])/np.float32(s);delta=np.mean(q*q+2*q*eps,axis=1)
  rows.append({'step':step,'sigma':float(s),'delta_risk_vs_q0':float(np.mean(delta)),'records':128,'same_development_sha':src['development']})
 csvwrite(f'DEVELOPMENT_{step}.csv',rows);return rows
def checkpoint(step,net,ema,opt,stream,elapsed,state):
 ck={'step':step,'seen':step*8,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'stream':stream.state_dict(),'rng':P.state(),'source_step1000_sha':read(HERE/'SOURCE_AND_CHECKPOINT_IDENTITIES.json')['source_checkpoint_sha'],'scale_v2':stream.scale,'new_train_wall_seconds':elapsed,'protocol':read(HERE/'FOLLOWUP_PROTOCOL.json'),'state':state}
 path=HERE/f'checkpoint_{step:04d}.pt';tmp=HERE/(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(ck,tmp);os.replace(tmp,path);z=torch.load(path,map_location='cpu',weights_only=False)
 assert z['step']==z['stream']['updates']==step and z['seen']==step*8 and all(torch.isfinite(v).all() for v in z['model'].values()) and all(torch.isfinite(v).all() for v in z['ema'].values())
 assert all(int(x['step'])==step for x in z['optimizer']['state'].values())
 manifest=read(HERE/'CHECKPOINT_MANIFEST.json') if (HERE/'CHECKPOINT_MANIFEST.json').exists() else {'source':str(SOURCE/'checkpoint_1000.pt'),'source_sha':ck['source_step1000_sha'],'checkpoints':[]}
 manifest['checkpoints'].append({'step':step,'sha':sha(path),'path':str(path),'seen':step*8,'all_rng_saved':True,'optimizer_EMA_raw_valid':True,'state':state});put('CHECKPOINT_MANIFEST.json',manifest)
 put('status.json',{'state':state,'step':step,'new_updates':step-1000,'seen_total':step*8,'latest_checkpoint':str(path),'pid':os.getpid(),'time':time.time()});return path
def continue_train(resume=False):
 P.backend();ck,ident=source();manifest=read(HERE/'FOLLOWUP_DATA_MANIFEST.json');assert sha(HERE/'NEW_MATCHED_P2.npz')==manifest['new_P2_sha'] and sha(HERE/'NEW_COUPLING_FRF.npz')==manifest['new_coupling_sha'] and sha(SOURCE/'V2_FRF_CONFIRMATION.npz')==manifest['old_fixed_FRF_sha']
 assert read(HERE/'SAME_INPUT_RECONCILIATION.json')['same_input_identity_max_abs']<5e-5
 if resume:
  last=read(HERE/'CHECKPOINT_MANIFEST.json')['checkpoints'][-1];assert sha(last['path'])==last['sha'];ck2=torch.load(last['path'],map_location='cpu',weights_only=False);assert ck2['protocol']==read(HERE/'FOLLOWUP_PROTOCOL.json') and ck2['source_step1000_sha']==ident['sha256'];start=ck2['step'];elapsed0=ck2['new_train_wall_seconds'];z=ck2
 else:
  assert not (HERE/'CHECKPOINT_MANIFEST.json').exists();start=1000;elapsed0=0.;z=ck
 law=P.Law();net=model(z['model']).train();ema=model(z['ema']).eval().requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0);opt.load_state_dict(z['optimizer']);stream=P.Stream(law,ck['scale_v2']);stream.load(z['stream']);P.restore(z['rng']);assert stream.updates==start
 previous=csvread(HERE/'TRAINING_1000_TO_3000.csv') if (HERE/'TRAINING_1000_TO_3000.csv').exists() else [];t0=time.time()
 with sdpa_kernel(SDPBackend.MATH):
  for step in range(start+1,3001):
   if elapsed0+time.time()-t0>=900:
    checkpoint(step-1,net,ema,opt,stream,elapsed0+time.time()-t0,'resource_limited');return step-1
   v,s,e,u=stream.draw();opt.zero_grad(set_to_none=True);losses=[];old=[p.detach().clone() for p in net.parameters()]
   for j in range(0,8,2):
    vv,ss,ee,uu=P.tensors(v[j:j+2],s[j:j+2],e[j:j+2],u[j:j+2]);loss,_,_=P.loss_batch(net,vv,ss,ee,uu);assert torch.isfinite(loss);(loss/4).backward();losses.append(float(loss))
   norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.));assert math.isfinite(norm);opt.step()
   with torch.no_grad():
    for a,b in zip(ema.parameters(),net.parameters()):a.lerp_(b,.005)
   den=math.sqrt(sum(float(torch.sum(x*x)) for x in old));upd=math.sqrt(sum(float(torch.sum((a.detach()-b)**2)) for a,b in zip(net.parameters(),old)))/max(den,1e-30)
   previous.append({'step':step,'new_step':step-1000,'seen_total':step*8,'loss':float(np.mean(losses)),'lr':float(opt.param_groups[0]['lr']),'grad_preclip':norm,'clip_coefficient':min(1,1/(norm+1e-6)),'parameter_update_relative_norm':upd,'input_sha':hashlib.sha256(u.tobytes()).hexdigest() if step<=1002 or step%100==0 else '', 'wall_seconds_new':elapsed0+time.time()-t0})
   if step%100==0:
    csvwrite('TRAINING_1000_TO_3000.csv',previous);checkpoint(step,net,ema,opt,stream,elapsed0+time.time()-t0,'running' if step<3000 else 'completed_training')
    q=read(HERE/'COMPUTE_ACCOUNTING.json');q['new_training_updates']=step-1000;q['new_training_instances']=(step-1000)*8;put('COMPUTE_ACCOUNTING.json',q)
    if step in [2000,3000]:dev_score(ema,step)
    print(json.dumps({'step':step,'new_updates':step-1000,'wall':elapsed0+time.time()-t0}),flush=True)
 return 3000

def score_p2(weights):
 p=np.load(HERE/'NEW_MATCHED_P2.npz');v=p['v'].astype(np.float32);epsilon=p['epsilon_reference'];results=[];pred={}
 for label,state in weights.items():
  net=model(state);q_by_sigma=[];d_by_sigma=[]
  for si,s in enumerate(SIG):
   u=p['u'][si];D,q=P.d_predict(net,u,s);account(128);q_by_sigma.append(q);d_by_sigma.append(D);eff=(u-v)/np.float32(s)
   for k in range(128):
    risk=float(np.mean(q[k]*q[k]+2*q[k]*eff[k]));results.append({'group':'P2','record':k,'model':label,'sigma':float(s),'metric':'delta_vs_q0','value':risk,'u_sha':hashlib.sha256(u[k].tobytes()).hexdigest(),'epsilon_eff_vs_reference_max':float(np.max(abs(eff[k]-epsilon[k])))})
   if abs(s-.1)<1e-12:
    for method,array in [('observed',u),('D',D)]:
     if method=='observed' and label=='3000':continue
     for k in range(128):
      H=p['H'][k,:,:int(p['m'][k])].astype(np.float64);U,sv,_=np.linalg.svd(H,full_matrices=False);tol=max(H.shape)*np.finfo(np.float32).eps*sv[0];rank=int((sv>tol).sum());U=U[:,:int(p['m'][k])];error=array[k].astype(float)-v[k].astype(float);proj=(error@U)@U.T;energy=float(np.mean(v[k].astype(float)**2));mse=float(np.mean(error*error));results.append({'group':'P2','record':k,'model':label,'sigma':float(s),'metric':method+'_MSE_v','value':mse,'NRMSE_v':math.sqrt(mse/energy) if energy else None,'SNR_dB':10*math.log10(energy/mse) if mse else None,'H_MSE_over_N':float(np.mean(proj*proj)),'normal_MSE_over_N':float(np.mean((error-proj)**2)),'H_rank':rank,'H_rank_threshold':float(tol),'v_RMS':math.sqrt(energy)})
  pred[label]=np.stack(q_by_sigma)
 # exact paired DSM difference on same actual FP32 inputs
 for si,s in enumerate(SIG):
  u=p['u'][si];eff=(u-v)/np.float32(s);qa=pred['1000'][si];qb=pred['3000'][si];diff=np.mean((qb-qa)*(qb+qa+2*eff),axis=1)
  for k,x in enumerate(diff):results.append({'group':'P2','record':k,'model':'3000_minus_1000','sigma':float(s),'metric':'paired_delta_risk','value':float(x)})
 csvwrite('P2_PAIRED_SCORE_AND_POINT_RISK.csv',results)
 return results

def frf_metric(h,ref,freq,fn):
 mask=(freq>=10)&(freq<=220);a=h[mask];b=ref[mask];den=float(np.sum(abs(b)**2));e2=float(np.sum(abs(a-b)**2)/den);mag=float(np.sum((abs(a)-abs(b))**2)/den)
 valid=mask&(abs(ref)>=.001*np.max(abs(ref)));phase=np.angle(h[valid]*np.conj(ref[valid]));bounds=FR.regions(np.asarray(fn));local=[]
 for i in range(len(fn)):
  m=mask&(freq>=bounds[i])&(freq<(bounds[i+1] if i<len(fn)-1 else bounds[i+1]+1e-9));local.append({'mode':i,'points':int(m.sum()),'E2':FR.e2native(h[m],ref[m]) if m.any() else None})
 return {'E2':e2,'E1':math.sqrt(e2),'absolute_complex_MSE':float(np.mean(abs(a-b)**2)),'magnitude_E2':mag,'phase_RMS_rad':float(np.sqrt(np.mean(phase*phase))) if len(phase) else None,'phase_valid_points':int(valid.sum()),'phase_excluded_points':int(mask.sum()-valid.sum()),'Voronoi_equal_E2':float(np.mean([x['E2'] for x in local if x['E2'] is not None])),'Voronoi_json':json.dumps(local)}

def score_frf(weights,scale):
 saved=np.load(HERE/'NEW_COUPLING_FRF.npz');old=np.load(SOURCE/'V2_FRF_CONFIRMATION.npz');oldpred=np.load(SOURCE/'FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz');metrics=[];bias=[];perj=[];all_h=[];count=0
 for domain,n in [('challenge',8),('fixed',6)]:
  for i in range(n):
   name=f'R{i}' if domain=='challenge' else FR.SYSTEMS[i][0]
   if domain=='challenge':
    cclean=saved['clean'][i].astype(np.float64);obs=saved['observed'][i];m=int(saved['m'][i]);f=saved['f'][i,:m];z=saved['zeta'][i,:m];coeff=saved['residue'][i,:,:m];alias=bool(m==1)
   else:
    cclean=old['fixed_clean'][i:i+1].astype(np.float64);obs=(cclean[0][None]+ETA*old['fixed_noise'][i]).astype(np.float32)[None];m=len(FR.SYSTEMS[i][1]);f=np.array(FR.SYSTEMS[i][1]);z=np.array(FR.SYSTEMS[i][2]);coeff=np.array(FR.SYSTEMS[i][3])[None];alias=False
   for channel in range(len(cclean)):
    channel_name=['CROSS','DRIVE','MIX'][channel] if domain=='challenge' else 'fixed'
    clean=cclean[channel];y=obs[channel];dsets={'observed':y.astype(np.float64)}
    for label,state in weights.items():
     if domain=='fixed' and label=='1000':dsets[label]=oldpred['fixed_D'][i].astype(np.float64);continue
     if alias and channel>0:dsets[label]=prior[label];continue
     net=model(state);D,_=P.d_predict(net,y.reshape(16,N),ETA);account(16);count+=16;dsets[label]=D.reshape(4,4,N).astype(np.float64)
    if alias:prior={label:dsets[label] for label in weights}
    freq=np.fft.rfftfreq(N,1/512);hc,hs,_,_=FR.frfs(f,z,coeff[channel],freq,512,N);hc/=scale;hs/=scale;hn=np.fft.rfft(clean[0])*J[0]**-1/512
    assert np.max(abs(hn-FR.frfs(f,z,coeff[channel],freq,512,N)[2]/scale))<1e-5*max(1.,np.max(abs(hn)))
    H={method:[] for method in dsets};F=J*512.;den=float(np.sum(F*F));refmap={'finite_clean':hn,'sampled_infinite':hs,'continuous':hc}
    for method,arr in dsets.items():
     for b in range(4):
      h=np.sum(F[:,None]*np.fft.rfft(arr[b].astype(np.float64),axis=-1),axis=0)/den;H[method].append(h)
      err=arr[b]-clean;wave=float(np.mean(err*err));energy=float(np.mean(clean*clean))
      for rname,ref in refmap.items():
       zmet=frf_metric(h,ref,freq,f);metrics.append({'domain':domain,'structure':name,'channel':channel_name,'block':b,'model':method,'reference':rname,'output_RMS':math.sqrt(energy),'wave_MSE_v':wave,'wave_NRMSE_v':math.sqrt(wave/energy) if energy else None,'sum_residues':float(np.sum(coeff[channel])),**zmet})
       if rname!='finite_clean':
        mask=(freq>=10)&(freq<=220);a=h-hn;bb=hn-ref;de=float(np.sum(abs(ref[mask])**2));bias.append({'domain':domain,'structure':name,'channel':channel_name,'block':b,'model':method,'reference':rname,'cross_term':float(2*np.real(np.vdot(bb[mask],a[mask]))/de),'E2_pred_minus_HN_same_den':float(np.sum(abs(a[mask])**2)/de),'E2_HN_minus_ref_same_den':float(np.sum(abs(bb[mask])**2)/de),'E2_total':float(np.sum(abs((a+bb)[mask])**2)/de)})
      for j in range(4):
       hj=np.fft.rfft(arr[b,j].astype(np.float64))/512/J[j];mask=(freq>=10)&(freq<=220);perj.append({'domain':domain,'structure':name,'channel':channel_name,'block':b,'model':method,'J':float(J[j]),'unit_response_RMS':float(np.sqrt(np.mean((arr[b,j]/J[j])**2))),'unit_FRF_E2_to_HN':FR.e2native(hj[mask],hn[mask])})
    for method,frfs in H.items():
     aa=np.stack(frfs)[:,(freq>=10)&(freq<=220)];ref=hn[(freq>=10)&(freq<=220)];bar=aa.mean(0);de=np.sum(abs(ref)**2);B2=float(np.sum(abs(bar-ref)**2)/de);V=float(np.mean(np.sum(abs(aa-bar)**2,axis=1))/de);R=float(np.mean(np.sum(abs(aa-ref)**2,axis=1))/de);assert abs(R-B2-V)<1e-10
     bias.append({'domain':domain,'structure':name,'channel':channel_name,'model':method,'reference':'finite_clean','B2_4block':B2,'V_4block':V,'R_4block':R,'finite_block_only':True})
    all_h.append({'domain':domain,'structure':name,'channel':channel_name,'H':{k:np.stack(v) for k,v in H.items()},'H_clean':hn,'H_sampled':hs,'H_cont':hc})
 csvwrite('FRF_GAIN_PHASE_LOCAL_AND_REFERENCES.csv',metrics+perj);csvwrite('FRF_COUPLING_PER_STRUCTURE_BLOCK.csv',metrics);csvwrite('FRF_BIAS_VARIANCE_AND_CROSS_TERM.csv',bias)
 return metrics,bias,count

def analyze():
 P.backend();ck,source_id=source();manifest=read(HERE/'CHECKPOINT_MANIFEST.json')['checkpoints'];last=manifest[-1];assert last['step']==3000 and sha(last['path'])==last['sha'];end=torch.load(last['path'],map_location='cpu',weights_only=False)
 assert end['step']==end['stream']['updates']==3000 and end['seen']==24000 and end['source_step1000_sha']==source_id['sha256'] and end['scale_v2']==ck['scale_v2']
 assert all(int(x['step'])==3000 for x in end['optimizer']['state'].values());assert end['protocol']==read(HERE/'FOLLOWUP_PROTOCOL.json')
 sourcefiles=read(HERE/'SOURCE_AND_CHECKPOINT_IDENTITIES.json')['files'];assert all(sha(p)==h for p,h in sourcefiles.items())
 d=read(HERE/'FOLLOWUP_DATA_MANIFEST.json');assert sha(HERE/'NEW_MATCHED_P2.npz')==d['new_P2_sha'] and sha(HERE/'NEW_COUPLING_FRF.npz')==d['new_coupling_sha']
 weights={'1000':ck['ema'],'3000':end['ema']};p2=score_p2(weights);frf,bias,newcount=score_frf(weights,ck['scale_v2']);q=read(HERE/'COMPUTE_ACCOUNTING.json');assert q['evaluation_forward_equivalent']<=CAP and q['new_training_updates']==2000
 def meanmetric(s,method,ref,domain='challenge',channel='CROSS'):
  a=[x['E2'] for x in frf if x['domain']==domain and x['channel']==channel and x['model']==method and x['reference']==ref and (s is None or x['structure']==s)];return float(np.mean(a)) if a else None
 pair=[]
 for channel in ['CROSS','DRIVE','MIX']:
  for i in range(8):
   name=f'R{i}';a=meanmetric(name,'observed','finite_clean',channel=channel);b=meanmetric(name,'1000','finite_clean',channel=channel);c=meanmetric(name,'3000','finite_clean',channel=channel)
   pair.append({'channel':channel,'structure':name,'raw_E2':a,'step1000_E2':b,'step3000_E2':c,'step3000_minus_1000':c-b,'step3000_minus_raw':c-a})
 csvwrite('FRF_COUPLING_PER_STRUCTURE_SUMMARY.csv',pair)
 intervals={};rng=rgen(30);draws=rng.integers(0,8,(2000,8))
 for channel in ['CROSS','DRIVE','MIX']:
  x=np.array([z['step3000_minus_1000'] for z in pair if z['channel']==channel]);ci=np.quantile(x[draws].mean(1),[.025,.975]);intervals[channel]={'mean_3000_minus_1000':float(x.mean()),'description_interval':[float(ci[0]),float(ci[1])],'structures':8,'bootstrap_draws':2000,'m1_alias_reused':d['m1_alias_records']}
 put('FRF_COUPLING_PAIRED_DESCRIPTION.json',intervals)
 risk=[]
 for s in SIG:
  z=[x for x in p2 if x['metric']=='paired_delta_risk' and x['sigma']==float(s)];risk.append((float(s),float(np.mean([x['value'] for x in z]))))
 def p2mean(label,metric,key='value'):
  z=[float(x[key]) for x in p2 if x['model']==label and x['metric']==metric and x.get('sigma')==.1];return float(np.mean(z))
 scale=ck['scale_v2'];lines=['# 纯机械V2：1000→3000步学习与FRF耦合留出','',f'**目标仍为纯力响应v；从完整1000步raw/EMA/AdamW/随机流状态续至3000步，新增2000有效更新和16000实例，新增训练墙钟{end["new_train_wall_seconds"]:.2f}秒（上限900）。** 标准DSM用于非高斯J；无新分支、SDE或模态辨识。','',f'全局scale_v2={scale:.9g}；η_model=.1对应原模拟位移坐标标准差{.1*scale:.9g}。四秒窗仍未覆盖慢衰减F4完整尾段。质量验收标记未改。','', '## 同输入核对','',f'旧风险与旧D使用独立噪声数组。相同128条实际FP32输入重新核对的逐记录恒等式最大残差{read(HERE/"SAME_INPUT_RECONCILIATION.json")["same_input_identity_max_abs"]:.3g}；旧D MSE复现最大差{read(HERE/"SAME_INPUT_RECONCILIATION.json")["old_D_MSE_reproduction_max_abs"]:.3g}。差值来自输入身份，未发现此项接口/符号缺陷。','', '## 新匹配P2：配对DSM风险','', '|σ|3000−1000风险差，负为改善|','|---:|---:|']
 for s,value in risk:lines.append(f'|{s:g}|{value:.6g}|')
 lines+=['','同一新128条结构、同一实际u/sigma、实际epsilon_eff计算；这些是有限样本DSM配对估计，不是解析边缘Score逐条真值。','', '|方法|MSE_v|NRMSE_v均值|真H误差/N|正交补误差/N|','|---|---:|---:|---:|---:|']
 for label,method in [('raw','observed_MSE_v'),('1000 D','D_MSE_v'),('3000 D','D_MSE_v')]:
  key='1000' if label=='raw' else label.split()[0];lines.append(f"|{label}|{p2mean(key,method):.6g}|{p2mean(key,method,'NRMSE_v'):.6g}|{p2mean(key,method,'H_MSE_over_N'):.6g}|{p2mean(key,method,'normal_MSE_over_N'):.6g}|")
 lines+=['','真实H沿用原2048×m阻尼正弦冲量列，SVD阈值按FP32存档精度保存；没有新增余弦列或从预测中投影修正。','', '## 新FRF耦合留出：原生4秒0.25Hz、相对有限窗clean','', '|通道|原始H1 E2|1000 D E2|3000 D E2|3000−1000描述区间|','|---|---:|---:|---:|---|']
 for channel in ['CROSS','DRIVE','MIX']:
  vals=[x for x in pair if x['channel']==channel];it=intervals[channel]['description_interval'];lines.append(f"|{channel}|{np.mean([x['raw_E2'] for x in vals]):.6g}|{np.mean([x['step1000_E2'] for x in vals]):.6g}|{np.mean([x['step3000_E2'] for x in vals]):.6g}|[{it[0]:.6g},{it[1]:.6g}]|")
 lines+=['','8独立结构各有4个噪声block，先在结构内平均再配对；m=1的三通道输入完全相同并复用模型输出，不计为三种独立结构。DRIVE/MIX的输出能量、残量和原始H1风险不同，通道差异不能唯一归因于训练覆盖。个例、幅值、相位、Voronoi局部频段和各J结果见CSV。','', '## 固定六系统开发诊断','', '|系统|原始H1 E2|1000 D E2|3000 D E2|','|---|---:|---:|---:|']
 for name,_,_,_ in FR.SYSTEMS:lines.append(f"|{name}|{meanmetric(name,'observed','finite_clean',domain='fixed',channel='fixed'):.6g}|{meanmetric(name,'1000','finite_clean',domain='fixed',channel='fixed'):.6g}|{meanmetric(name,'3000','finite_clean',domain='fixed',channel='fixed'):.6g}|")
 lines+=['','F4不并入随机结构区间。相对H_sampled与H_cont以及同一分母下的截断交叉项、四block B²+V另见FRF_GAIN_PHASE_LOCAL_AND_REFERENCES.csv和FRF_BIAS_VARIANCE_AND_CROSS_TERM.csv；不能把四秒有限窗收益直接称完整FRF恢复。','',f'## 资源与边界\n\n新增正式更新2000、训练实例16000、开发+确认等价前向{q["evaluation_forward_equivalent"]}/{CAP}，新SDE/SMC/流/后验路径与模态拟合均为0。仅一个训练种子和8结构。无后验样本，不能报告CRPS或覆盖率；无模态识别，不能宣布频率、阻尼、振型恢复。']
 (HERE/'PURE_V2_LEARNING_AND_FRF_SUPPORT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 (HERE/'REVIEW_SUMMARY.md').write_text('\n'.join(lines[:9])+'\n\n完整结果见PURE_V2_LEARNING_AND_FRF_SUPPORT_REPORT.md。\n',encoding='utf8')
 q['state']='completed';q['evaluation_breakdown']={'same_input':128,'development_2000_3000':1536,'new_P2_two_checkpoints':1536,'FRF_new_recomputed':newcount,'fixed_step1000_reused':96};q['training_wall_seconds']=end['new_train_wall_seconds'];q['new_SDE_paths']=0;put('COMPUTE_ACCOUNTING.json',q)
 put('status.json',{'state':'completed','step':3000,'new_updates':2000,'latest_checkpoint':last['path'],'report':str(HERE/'PURE_V2_LEARNING_AND_FRF_SUPPORT_REPORT.md'),'quality_accepted':'unchanged','time':time.time()})
 print(json.dumps({'state':'completed','step':3000,'evaluation_forwards':q['evaluation_forward_equivalent'],'report':str(HERE/'PURE_V2_LEARNING_AND_FRF_SUPPORT_REPORT.md')}),flush=True)
if __name__=='__main__':
 try:
  if sys.argv[1:]==['prepare']:prepare()
  elif sys.argv[1:]==['train']:continue_train(False)
  elif sys.argv[1:]==['resume']:continue_train(True)
  elif sys.argv[1:]==['analyze']:analyze()
  else:raise ValueError('Available phases: prepare, train, resume, analyze')
 except Exception as e:
  put('ERROR.json',{'state':'failed','phase':sys.argv[1:],'error':repr(e),'traceback':traceback.format_exc(),'time':time.time(),'no_automatic_restart':True});raise
