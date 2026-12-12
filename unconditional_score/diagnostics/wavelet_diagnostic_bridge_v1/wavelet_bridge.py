"""Read-only, bounded wavelet coordinates for the frozen time-domain DSM models.

The local db4 filter is pinned below because PyWavelets is unavailable in the
project environment. Its circular phase convention is explicit and tested as a
finite orthogonal operator; it is not claimed byte-compatible with pywt.wavedec.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
EXP=ROOT/'experiments/dsm_vs_flow_matching_mechanical_v1'
sys.path.insert(0,str(EXP))
import run_experiment as E
N=2048
SIGMAS=(.003,.01,.05,.1,.3,1.)
PRIMARY=(.003,.01,.05)
BANDS=('A5','D5','D4','D3','D2','D1')
DB4=np.array([-.010597401785069032,.0328830116668852,.030841381835560763,
 -.18703481171888114,-.027983769416859854,.6308807679298587,
 .7148465705529154,.2303778133088965],np.float64)
HAAR=np.array([1/math.sqrt(2),1/math.sqrt(2)],np.float64)
FILTERS={'db4':DB4,'haar':HAAR}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(name,obj):
 p=D/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(name):return json.loads((D/name).read_text(encoding='utf8'))
def rowsout(name,rows):
 p=D/name
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  keys=list(dict.fromkeys(k for r in rows for k in r))
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def rowsin(name):
 with (D/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wave(x,kind='db4'):
 """Orthogonal periodic analysis; last axis is time, output [A5,D5,...,D1]."""
 h=FILTERS[kind].astype(np.asarray(x).dtype);g=(-1.)**np.arange(len(h))*h[::-1]
 a=np.asarray(x);details=[]
 for _ in range(5):
  ix=(2*np.arange(a.shape[-1]//2)[:,None]+np.arange(len(h))[None,:])%a.shape[-1]
  z=a[...,ix]
  low=np.einsum('...kl,l->...k',z,h,optimize=True)
  high=np.einsum('...kl,l->...k',z,g,optimize=True)
  details.append(high);a=low
 return np.concatenate([a]+details[::-1],axis=-1)
def wave_t(x,kind='db4'):
 h=FILTERS[kind].astype(np.float32);g=(-1.)**np.arange(len(h))*h[::-1]
 a=x;details=[]
 for _ in range(5):
  ix=(2*np.arange(a.shape[-1]//2)[:,None]+np.arange(len(h))[None,:])%a.shape[-1]
  z=a[...,torch.as_tensor(ix.reshape(-1),device=a.device)].reshape(*a.shape[:-1],a.shape[-1]//2,len(h))
  low=(z*torch.as_tensor(h,device=a.device)).sum(-1)
  high=(z*torch.as_tensor(g,device=a.device)).sum(-1)
  details.append(high);a=low
 return torch.cat([a]+details[::-1],dim=-1)
def band_slices():
 widths=(64,64,128,256,512,1024);out={};k=0
 for b,w in zip(BANDS,widths):out[b]=np.arange(k,k+w);k+=w
 assert k==N
 return out
def ckpath(arm):
 if arm=='BASE20':return Path(E.SOURCE)
 return E.ckpath('DSM_MATCHED',int(arm[-1]),8000)
def getnet(arm,raw=False):
 p=ckpath(arm);z=torch.load(p,map_location='cpu',weights_only=False)
 if arm=='BASE20':
  assert z['step']==20000 and sha(p)==E.SOURCE_SHA
  net=E.C.model(z['ema'],device='cuda')
 else:
  assert z['arm']=='DSM_MATCHED' and z['step']==8000 and z['seen']==64000 and z['state']=='completed'
  net=E.model('DSM_MATCHED',int(arm[-1])).cuda()
  net.load_state_dict(z['model' if raw else 'ema'],strict=True)
 return net,z
def seal():
 assert not (D/'PROTOCOL.json').exists(),'use an explicit new version directory'
 D.mkdir(parents=True,exist_ok=True)
 old=E.read('PROTOCOL.json');ident=E.read('MODEL_AND_DATA_IDENTITIES.json')
 assert old['panels_sha256']['TEST']==sha(EXP/'TEST_PANEL.npz')
 assert old['panels_sha256']['DEV']==sha(EXP/'DEV_PANEL.npz')
 assert ident['scale']==.4650187711726629
 sources={a:sha(ckpath(a)) for a in ('BASE20','DSM0','DSM1')}
 assert sources=={'BASE20':E.SOURCE_SHA,'DSM0':'cc0b4c4b87fdce43b90cca12a6fbb83b6c81878dd777f6c7ee816b4a63a06736','DSM1':'16cdb32da448ce5b3915ea83213973674d5a6ba4d1f86e7ee0eaa683626e6e02'}
 dump('SOURCE_IDENTITIES.json',{'repo':str(ROOT),'sources_sha256':sources,'source_ema_parameter_sha256':E.EMA_SHA,
  'test_panel_sha256':sha(EXP/'TEST_PANEL.npz'),'dev_panel_sha256':sha(EXP/'DEV_PANEL.npz'),
  'global_scale':ident['scale'],'original_protocol_sha256':sha(EXP/'PROTOCOL.json')})
 dump('PROTOCOL.json',{'state':'sealed','wavelet':'db4 8-tap orthogonal circular DWT level5; explicit phase x[2k+j]; PyWavelets package unavailable',
  'sensitivity':'Haar same phase and levels','bands':list(BANDS),'sigmas':SIGMAS,'primary_sigmas':PRIMARY,
  'primary_B_family':'BASE20, 6 full bands x 3 primary sigmas =18; stratified parent max-|t| bootstrap 10000, seed 731270801',
  'test_parent':512,'perturbations_per_parent':4,'dev_parent':128,'focus':'signed risk, balance, input-dependence and original DSM gradients',
  'probes':{'z':'(Wu_i-mu_DEV_i)/sqrt(var_DEV_i+sigma^2)',
   'self':'tanh(z_i)','local':'mean tanh(z_neighbor) for nearest nonboundary same-band neighbors',
   'cross':'tanh(z_i)*tanh((a_parent^2-mu_DEV_parentenergy)/sd_DEV_parentenergy)',
   'long':'tanh(z_i)*tanh((early_same_band_mean(a^2)-mu_DEV_earlyenergy)/sd_DEV_earlyenergy)',
   'context':'only visible noisy u; no clean/epsilon in features; parent fixed by closest atom centroid'},
  'gradient_batches':'8 disjoint DEV batches of 4 local+4 global; fixed .003,.01,.05,.3 and original loguniform mixture; raw DSM seed0/1',
  'limits':{'optimizer_updates':0,'ordinary_forward_record_equiv':40000,'backward_record_equiv':8000,'new_paths':0,'new_FM_forward':0}})
 dump('COMPUTE_ACCOUNTING.json',{'ordinary_forward_record_equiv':0,'backward_record_equiv':0,'autograd_calls':0,'optimizer_updates':0,'new_paths':0,'new_FM_forward':0})
 print('sealed',sources,flush=True)
def operator():
 assert (D/'PROTOCOL.json').exists()
 t0=time.time();W=wave(np.eye(N,dtype=np.float64)).T
 I=np.eye(N)
 err1=float(np.max(np.abs(W.T@W-I)));err2=float(np.max(np.abs(W@W.T-I)))
 rg=np.random.default_rng(731270802);v=rg.standard_normal(N);wv=wave(v)
 parseval=float(abs(np.dot(v,v)-np.dot(wv,wv))/np.dot(v,v))
 pulse=float(np.max(abs(W@I[:,71]-wave(I[71]))))
 reconstruct=float(np.max(abs(W.T@wv-v)))
 assert max(err1,err2,parseval,pulse,reconstruct)<1e-10
 row=[];groups=band_slices();freq=np.fft.rfftfreq(N,1/512)
 for b,ii in groups.items():
  for i in ii:
   v=W[i];sq=v*v;support=np.flatnonzero(sq>sq.max()*1e-12)
   wrap=bool(np.diff(support).max()>1 and support[0]<64 and support[-1]>=N-64)
   boundary=bool(np.any(support<64) or np.any(support>=N-64))
   zones=np.unique(np.digitize(support/512,[.5,2.]))
   zone='boundary' if boundary else ('mixed' if len(zones)>1 else ('early' if zones[0]==0 else 'middle' if zones[0]==1 else 'late'))
   p=np.abs(np.fft.rfft(v))**2;p=p/p.sum();cs=np.cumsum(p)
   row.append({'index':i,'band':b,'position':zone,'boundary':boundary,'wrap':wrap,
    'support_min':int(support[0]),'support_max':int(support[-1]),'support_width':len(support),
    'centroid_sample':float(np.dot(np.arange(N),sq)),'nominal_Hz':{'A5':'0-8','D5':'8-16','D4':'16-32','D3':'32-64','D2':'64-128','D1':'128-256'}[b],
    'frequency_05_Hz':float(freq[np.searchsorted(cs,.05)]),'frequency_95_Hz':float(freq[np.searchsorted(cs,.95)])})
 rowsout('WAVELET_ATOM_METADATA.csv',row)
 Wh=wave(np.eye(N,dtype=np.float64),'haar').T
 haar_err=float(np.max(abs(Wh.T@Wh-I)))
 assert haar_err<1e-10
 # Explicit algebraic and finite Gaussian controls, with no mechanical oracle claim.
 x=rg.standard_normal((32,N));e=rg.standard_normal((32,N));s=.05;u=x+s*e;q=-s*u/(1+s*s)
 rw=wave(q+e);aw=wave(u);eta=wave(e)
 gaussian_balance=float(np.mean(aw*rw)/s)
 id1=float(np.max(abs(wave(u)-wave(x)-s*eta)))
 id2=float(np.max(abs(np.sum((q+e)**2,axis=1)-np.sum(rw*rw,axis=1))))
 id3=float(np.max(abs(wave(u+s*q-x)-s*rw)))
 # For the exact N(0,I) marginal score, mean E[u*r] is zero, not each realization.
 dump('WAVELET_OPERATOR_CHECKS.json',{'db4_max_WtW':err1,'db4_max_WWt':err2,'haar_max_WtW':haar_err,
  'parseval_relative':parseval,'unit_pulse_max':pulse,'reconstruction_max':reconstruct,'noisy_identity_max':id1,
  'residual_parseval_max':id2,'D_minus_x_identity_max':id3,'gaussian_finite_sample_B':gaussian_balance,
  'gaussian_expected_B':0,'covariance_rotation_eigenvalues':'orthogonal similarity, exact algebra',
  'wavelet_implementation':'local pinned db4 filters; PyWavelets absent','operator_seconds':time.time()-t0})
 np.save(D/'WAVELET_MATRIX.npy',W.astype(np.float32))
 print('operator passed',err1,err2,flush=True)

def groups_from_meta():
 meta=rowsin('WAVELET_ATOM_METADATA.csv');groups={'full':np.arange(N)}
 for b in BANDS:
  groups[b]=np.array([int(r['index']) for r in meta if r['band']==b])
  for pos in ('early','middle','late','boundary','mixed'):
   ids=np.array([int(r['index']) for r in meta if r['band']==b and r['position']==pos],dtype=int)
   if len(ids):groups[b+'_'+pos]=ids
 return groups,meta
def make_probes(a,rw,dev_a,meta,sigma):
 """Return per-atom visible-input features, with DEV-only standardizers."""
 dm=dev_a.mean(0);dv=dev_a.var(0,ddof=1);z=(a-dm)/np.sqrt(dv+sigma*sigma)
 phi={'self':np.tanh(z)};n=a.shape[-1]
 loc=np.full(n,-1,dtype=int);parent=np.full(n,-1,dtype=int)
 byband={b:np.array([i for i,m in enumerate(meta) if m['band']==b and m['position'] not in ('boundary','mixed')],int) for b in BANDS}
 centroid=np.array([float(m['centroid_sample']) for m in meta])
 for b in BANDS:
  ids=byband[b]
  for j,i in enumerate(ids):
   nbr=[]
   if j:nbr.append(ids[j-1])
   if j+1<len(ids):nbr.append(ids[j+1])
   if nbr:loc[i]=nbr[np.argmin(abs(centroid[nbr]-centroid[i]))]
   bi=BANDS.index(b)
   if bi:
    coarse=byband[BANDS[bi-1]]
    if len(coarse):parent[i]=coarse[np.argmin(abs(centroid[coarse]-centroid[i]))]
 local=np.full_like(a,np.nan)
 ok=loc>=0;local[...,ok]=np.tanh(z[...,loc[ok]])
 phi['local']=local
 cross=np.full_like(a,np.nan)
 ok=parent>=0
 if ok.any():
  pd=parent[ok];mu=(dev_a[:,pd]**2).mean(0);sd=(dev_a[:,pd]**2).std(0,ddof=1)
  cross[...,ok]=np.tanh(z[...,ok])*np.tanh((a[...,pd]**2-mu)/np.maximum(sd,1e-12))
 phi['cross']=cross
 long=np.full_like(a,np.nan)
 for b in BANDS:
  early=np.array([i for i,m in enumerate(meta) if m['band']==b and m['position']=='early'],int)
  targets=np.array([i for i,m in enumerate(meta) if m['band']==b and m['position'] in ('middle','late')],int)
  if not len(early) or not len(targets):continue
  context=(a[...,early]**2).mean(-1);dc=(dev_a[:,early]**2).mean(-1)
  zz=np.tanh((context-dc.mean())/max(dc.std(ddof=1),1e-12))
  long[...,targets]=np.tanh(z[...,targets])*zz[...,None]
 phi['long']=long
 return phi,{'local_defined':int((loc>=0).sum()),'cross_defined':int((parent>=0).sum()),
  'long_defined':int(np.isfinite(long[0,0]).sum())}

def inference():
 assert read('WAVELET_OPERATOR_CHECKS.json')['db4_max_WtW']<1e-10
 account=read('COMPUTE_ACCOUNTING.json');assert account['ordinary_forward_record_equiv']==12288
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available()
 panel=np.load(EXP/'TEST_PANEL.npz',allow_pickle=False);dev=np.load(EXP/'DEV_PANEL.npz',allow_pickle=False)
 assert sha(EXP/'TEST_PANEL.npz')==read('SOURCE_IDENTITIES.json')['test_panel_sha256']
 xfull=panel['x'];efull=panel['epsilon_pair'];branchfull=panel['branch'];assert xfull.shape==(512,N) and efull.shape==(512,2,N)
 groups,meta=groups_from_meta()
 t0=time.time();probes=[];parent_rows=[];checks=[];probe_def={};total_fw=0
 for arm in ('BASE20','DSM0','DSM1'):
  net,ck=getnet(arm);net.eval().requires_grad_(False)
  original=[v.detach().cpu().clone() for v in net.state_dict().values()]
  for sigma in SIGMAS:
   parent_ids=np.arange(512) if sigma in PRIMARY else np.r_[np.arange(120),256+np.arange(120)]
   x=xfull[parent_ids];e0=efull[parent_ids];branch=branchfull[parent_ids];nparent=len(x)
   eps=np.stack([e0[:,0],-e0[:,0],e0[:,1],-e0[:,1]],axis=1)
   x4=np.broadcast_to(x[:,None,:],eps.shape);clean_c=wave(x.astype(np.float64))
   u=(x4+np.float32(sigma)*eps).astype(np.float32)
   flat=u.reshape(-1,N);q=[]
   with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
    for j in range(0,len(flat),16):
     inp=torch.from_numpy(flat[j:j+16,None]).cuda();ss=torch.full((len(inp),),sigma,device='cuda')
     pred=E.q_model(net,'DSM_MATCHED',inp,ss).squeeze(1)
     assert bool(torch.isfinite(pred).all())
     q.append(pred.cpu().numpy());total_fw+=len(inp)
   q=np.concatenate(q).reshape(nparent,4,N).astype(np.float64)
   a=wave(u.astype(np.float64));qw=wave(q);rw=qw+wave(eps.astype(np.float64))
   if not np.isfinite(rw).all():raise FloatingPointError('nonfinite wavelet residual')
   fullrisk=float(np.mean((q+eps)**2));wave_risk=float(np.mean(rw**2))
   checks.append({'arm':arm,'sigma':sigma,'risk_time':fullrisk,'risk_wavelet':wave_risk,
    'risk_abs_difference':abs(fullrisk-wave_risk),'q_identity_max':float(np.max(abs(wave(u.astype(np.float64)+sigma*q-x4.astype(np.float64))-sigma*rw)))})
   assert abs(fullrisk-wave_risk)<1e-10
   for name,ix in groups.items():
    risk=np.mean(rw[...,ix]**2,axis=(1,2));bdsm=np.mean(a[...,ix]*rw[...,ix],axis=(1,2))/sigma
    borig=1+np.mean(a[...,ix]*qw[...,ix],axis=(1,2))/sigma
    signal_energy=np.mean(clean_c[:,ix]**2,axis=1)
    for i in range(nparent):
     parent_rows.append({'arm':arm,'sigma':sigma,'group':name,'band':name.split('_')[0],
      'parent':int(parent_ids[i]),'branch':str(branch[i]),'d':len(ix),'risk':float(risk[i]),'B_DSM':float(bdsm[i]),
      'B_original':float(borig[i]),'B_original_minus_DSM':float(borig[i]-bdsm[i]),
      'sigma2_B':float(sigma*sigma*bdsm[i]),'clean_coefficient_energy':float(signal_energy[i])})
   if sigma in PRIMARY:
    dev_e=dev['epsilon_pair'][:,0];dev_u=(dev['x']+np.float32(sigma)*dev_e).astype(np.float64)
    phi,defined=make_probes(a,rw,wave(dev_u),meta,sigma);probe_def[str(sigma)]=defined
    for family,v in phi.items():
     for name in BANDS:
      ix=groups[name]
      valid=np.isfinite(v[0,0,ix]);ix2=ix[valid]
      if not len(ix2):continue
      values=np.mean(rw[...,ix2]*v[...,ix2],axis=(1,2))
      for i in range(nparent):probes.append({'arm':arm,'sigma':sigma,'family':family,'group':name,
       'parent':int(parent_ids[i]),'branch':str(branch[i]),'d_valid':len(ix2),'moment':float(values[i])})
   print(json.dumps({'arm':arm,'sigma':sigma,'new_forward_equiv':total_fw,'seconds':round(time.time()-t0,1)}),flush=True)
  assert all(torch.equal(a,b.detach().cpu()) for a,b in zip(original,net.state_dict().values()))
  del net;torch.cuda.empty_cache()
 account['ordinary_forward_record_equiv']+=total_fw;account['inference_seconds']=time.time()-t0
 account['peak_gpu_bytes']=int(torch.cuda.max_memory_allocated())
 assert total_fw<=40000
 dump('COMPUTE_ACCOUNTING.json',account);rowsout('WAVELET_PARENT_METRICS.csv',parent_rows)
 rowsout('RESIDUAL_DEPENDENCY_PROBES.csv',probes);dump('INFERENCE_CHECKS.json',{'checks':checks,'probe_atom_counts':probe_def,
  'source_parameters_unchanged':True,'new_forward_record_equiv':total_fw,'panel':'sealed historical TEST, not new blind test',
  'parent_count_primary':512,'parent_count_context':240})

def proposed_adam(g,ck,net):
 """Counterfactual next step at saved raw moments; never an actual historical step."""
 opt=ck['optimizer'];ids=opt['param_groups'][0]['params'];state=opt['state'];beta1,beta2=opt['param_groups'][0]['betas']
 lr=float(opt['param_groups'][0]['lr']);eps=float(opt['param_groups'][0]['eps']);wd=float(opt['param_groups'][0]['weight_decay'])
 chunks=[];off=0
 for pid,p in zip(ids,net.parameters()):
  n=p.numel();gg=g[off:off+n].reshape(p.shape);st=state[pid];step=int(st['step'])+1
  m=beta1*st['exp_avg'].numpy()+(1-beta1)*gg
  v=beta2*st['exp_avg_sq'].numpy()+(1-beta2)*gg*gg
  direction=-lr*(m/(1-beta1**step))/(np.sqrt(v/(1-beta2**step))+eps)-lr*wd*p.detach().cpu().numpy()
  chunks.append(direction.reshape(-1));off+=n
 assert off==len(g)
 return np.concatenate(chunks).astype(np.float64)
def flatgrad(values):return np.concatenate([v.detach().cpu().numpy().reshape(-1) for v in values]).astype(np.float64)
def cosine(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den) if den>0 else None
def gradient():
 assert (D/'INFERENCE_CHECKS.json').exists()
 account=read('COMPUTE_ACCOUNTING.json');assert account['backward_record_equiv']==0
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 groups=band_slices();dev=np.load(EXP/'DEV_PANEL.npz',allow_pickle=False)
 assert sha(EXP/'DEV_PANEL.npz')==read('SOURCE_IDENTITIES.json')['dev_panel_sha256']
 ix=np.array([j for k in range(8) for j in (4*k,64+4*k,4*k+1,64+4*k+1,4*k+2,64+4*k+2,4*k+3,64+4*k+3)])
 assert len(ix)==64 and len(np.unique(ix))==64
 x=dev['x'][ix].reshape(8,8,N);eps=dev['epsilon_pair'][ix,0].reshape(8,8,N)
 gradrows=[];cosrows=[];optrows=[];layerrows=[];checks=[];forward=0;backward=0;calls=0;t0=time.time()
 for arm in ('DSM0','DSM1'):
  net,ck=getnet(arm,raw=True);net.train();params=list(net.parameters());start=[v.detach().cpu().clone() for v in net.state_dict().values()]
  for ib in range(8):
   by_sigma={}
   for sigma in (*PRIMARY,.3,'mixed'):
    if sigma=='mixed':
     rr=np.random.default_rng(np.random.SeedSequence([731270803,int(arm[-1]),ib]))
     ss=np.exp(rr.uniform(math.log(.003),0,8)).astype(np.float32)
    else:ss=np.full(8,sigma,np.float32)
    xx=torch.from_numpy(x[ib,:,None]).cuda();ee=torch.from_numpy(eps[ib,:,None]).cuda()
    st=torch.from_numpy(ss).cuda();uu=xx+st[:,None,None]*ee
    with sdpa_kernel(SDPBackend.MATH):
     f=net.raw(uu,st);a=st[:,None,None].square()+1;target=(st[:,None,None]*xx-ee)/a.sqrt()
     L=((f-target).square()/a).mean()
     q=-st[:,None,None]*uu/a+f/a.sqrt();r=q+ee;rw=wave_t(r.squeeze(1))
     band_losses={b:rw[:,idx].square().sum()/(8*N) for b,idx in groups.items()}
     G={}
     for b in BANDS:
      vals=torch.autograd.grad(band_losses[b],params,retain_graph=True)
      G[b]=flatgrad(vals);calls+=1;backward+=8
     vals=torch.autograd.grad(L,params)
     G['full']=flatgrad(vals);calls+=1;backward+=8;forward+=8
    wave_loss=float(sum(float(band_losses[b]) for b in BANDS))
    loss=float(L);recon=sum(G[b] for b in BANDS)
    rel=float(np.linalg.norm(recon-G['full'])/max(np.linalg.norm(G['full']),1e-30))
    checks.append({'arm':arm,'batch':ib,'sigma':sigma,'original_loss':loss,'wave_loss':wave_loss,
     'loss_abs_diff':abs(loss-wave_loss),'gradient_relative_diff':rel})
    if rel>1e-3 or abs(loss-wave_loss)>1e-5:raise AssertionError(f'gradient reconstruction failed: {checks[-1]}')
    g=G['full'];ng=np.linalg.norm(g);clip=min(1,1/max(ng,1e-30));d=proposed_adam(g*clip,ck,net)
    for b in (*BANDS,'full'):
     gb=G[b];norm=float(np.linalg.norm(gb));dim=len(groups[b]) if b!='full' else N
     gradrows.append({'arm':arm,'batch':ib,'sigma':sigma,'band':b,'band_dimensions':dim,
      'loss_contribution':float(band_losses[b]) if b!='full' else loss,'gradient_norm':norm,
      'gradient_norm_per_sqrt_dimension':norm/math.sqrt(dim),'full_gradient_norm':float(ng),'global_clip_scale':clip,
      'proposed_adam_dot_gradient':float(np.dot(gb,d))})
    for i,b in enumerate(BANDS):
     for c in BANDS[i+1:]:cosrows.append({'arm':arm,'batch':ib,'sigma_A':sigma,'band_A':b,
      'sigma_B':sigma,'band_B':c,'cosine':cosine(G[b],G[c]),'kind':'within_sigma'})
    optrows.append({'arm':arm,'batch':ib,'sigma':sigma,'gradient_norm':float(ng),'clip_scale':clip,
     'proposed_adam_norm':float(np.linalg.norm(d)),'g_dot_d':float(np.dot(g,d)),
     'proposed_not_actual':'counterfactual next step using saved raw Adam moments and current diagnostic gradient',
     'saved_optimizer_lr':float(ck['optimizer']['param_groups'][0]['lr']),
     'clip_threshold':1.0,'weight_decay':float(ck['optimizer']['param_groups'][0]['weight_decay'])})
    by_sigma[str(sigma)]=G
    # At the saved raw position, key-layer scale is a snapshot, not training history.
    off=0
    for name,p in net.named_parameters():
     n=p.numel()
     if name in ('backbone.stem.weight','backbone.embedding.net.0.weight','backbone.mid.conv1.weight','backbone.attn.qkv.weight','backbone.final.weight'):
      wnorm=float(torch.linalg.vector_norm(p.detach()).cpu());gnorm=float(np.linalg.norm(g[off:off+n]))
      layerrows.append({'arm':arm,'batch':ib,'sigma':sigma,'layer':name,'weight_norm':wnorm,'gradient_norm':gnorm,
       'gradient_to_weight':gnorm/wnorm if wnorm>0 else None})
     off+=n
   sigs=list(by_sigma)
   for ia,s1 in enumerate(sigs):
    for s2 in sigs[ia+1:]:
     for b in (*BANDS,'full'):
      cosrows.append({'arm':arm,'batch':ib,'sigma_A':s1,'band_A':b,'sigma_B':s2,'band_B':b,
       'cosine':cosine(by_sigma[s1][b],by_sigma[s2][b]),'kind':'across_sigma'})
   print(json.dumps({'gradient_arm':arm,'batch':ib,'autograd_calls':calls,'backward_equiv':backward,'seconds':round(time.time()-t0,1)}),flush=True)
  assert all(torch.equal(a,b.detach().cpu()) for a,b in zip(start,net.state_dict().values()))
  del net;torch.cuda.empty_cache()
 account.update({'ordinary_forward_record_equiv':account['ordinary_forward_record_equiv']+forward,
  'backward_record_equiv':backward,'autograd_calls':calls,'gradient_seconds':time.time()-t0,
  'optimizer_updates':0})
 assert account['ordinary_forward_record_equiv']<=40000 and backward<=8000
 dump('COMPUTE_ACCOUNTING.json',account);dump('GRADIENT_RECONSTRUCTION_CHECKS.json',{'checks':checks,
  'max_loss_abs_diff':max(z['loss_abs_diff'] for z in checks),
  'max_gradient_relative_diff':max(z['gradient_relative_diff'] for z in checks),'raw_parameter_buffers_unchanged':True})
 rowsout('GRADIENT_TASK_DECOMPOSITION.csv',gradrows);rowsout('GRADIENT_COSINES.csv',cosrows)
 rowsout('OPTIMIZER_SCALE_AUDIT.csv',optrows);rowsout('LAYER_SCALE_AUDIT.csv',layerrows)

def report():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 assert (D/'GRADIENT_RECONSTRUCTION_CHECKS.json').exists()
 t0=time.time();data={};branch={};dims={}
 with (D/'WAVELET_PARENT_METRICS.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   key=(r['arm'],float(r['sigma']),r['group']);i=int(r['parent'])
   if key not in data:data[key]={};dims[key]=int(r['d'])
   data[key][i]={k:float(r[k]) for k in ('risk','B_DSM','B_original','B_original_minus_DSM','sigma2_B','clean_coefficient_energy')}
   branch[i]=r['branch']
 summary=[];influence=[]
 for key,vals in data.items():
  arm,sigma,group=key;ids=sorted(vals);d=dims[key]
  for metric in ('risk','B_DSM','B_original','B_original_minus_DSM','sigma2_B','clean_coefficient_energy'):
   v=np.array([vals[i][metric] for i in ids]);lo=np.array([vals[i][metric] for i in ids if branch[i]=='local']);hi=np.array([vals[i][metric] for i in ids if branch[i]=='global'])
   assert len(lo)==len(hi)
   se=math.sqrt(lo.var(ddof=1)/(4*len(lo))+hi.var(ddof=1)/(4*len(hi)))
   summary.append({'arm':arm,'sigma':sigma,'group':group,'d':d,'n_parent':len(ids),'metric':metric,
    'mean':float(v.mean()),'se_parent_stratified':se,'CI95_exploratory_low':float(v.mean()-1.96*se),
    'CI95_exploratory_high':float(v.mean()+1.96*se),'local_mean':float(lo.mean()),'global_mean':float(hi.mean())})
   if arm=='BASE20' and sigma in PRIMARY and group in BANDS and metric=='B_DSM':
    loo=(v.sum()-v)/(len(v)-1)
    influence.append({'sigma':sigma,'band':group,'mean':float(v.mean()),'median_parent':float(np.median(v)),
     'loo_min':float(loo.min()),'loo_max':float(loo.max()),'top5_abs_parent_values_sum_over_total_abs':float(np.sort(abs(v))[-5:].sum()/abs(v).sum()),
     'top5_parent_ids':','.join(str(ids[j]) for j in np.argsort(abs(v))[-5:][::-1])})
 # Principal fixed family: 18 BASE20 signed balances, stratified centered bootstrap max-|t|.
 keys=[('BASE20',s,b) for s in PRIMARY for b in BANDS]
 X=np.array([[data[key][i]['B_DSM'] for key in keys] for i in range(512)],np.float64)
 obs=X.mean(0);se=np.sqrt(X[:256].var(0,ddof=1)/(4*256)+X[256:].var(0,ddof=1)/(4*256))
 floor=1e-12;se=np.maximum(se,floor);rg=np.random.default_rng(731270801);max_t=[]
 for _ in range(20):
  il=rg.integers(0,256,(500,256));ig=rg.integers(256,512,(500,256))
  bm=(X[il].sum(1)+X[ig].sum(1))/512
  max_t.extend(np.max(abs((bm-obs)/se),axis=1).tolist())
 crit=float(np.quantile(max_t,.95))
 for j,(arm,s,b) in enumerate(keys):
  for row in summary:
   if row['arm']==arm and row['sigma']==s and row['group']==b and row['metric']=='B_DSM':
    row['CI95_familywise_low']=float(obs[j]-crit*se[j]);row['CI95_familywise_high']=float(obs[j]+crit*se[j])
 rowsout('WAVELET_BALANCE_SUMMARY.csv',summary);rowsout('PARENT_INFLUENCE.csv',influence)
 dump('PRIMARY_BOOTSTRAP.json',{'family':'BASE20 six bands x three primary sigmas','reps':10000,
  'seed':731270801,'strata':'256 local + 256 global resampled separately','centered_at':'observed stratum-balanced mean',
  'statistic':'max absolute (bootstrap mean-observed mean)/fixed stratified parent SE',
  'se_floor':floor,'critical_95':crit,'n_parent':512})
 # Explicit additive checks, including noncommutation with a time-domain mask.
 recon=[]
 for arm in ('BASE20','DSM0','DSM1'):
  for s in SIGMAS:
   allv=data[(arm,s,'full')];parts=[data[(arm,s,b)] for b in BANDS]
   for metric in ('risk','B_DSM'):
    v=np.array([allv[i][metric]-sum(dims[(arm,s,b)]*p[i][metric] for b,p in zip(BANDS,parts))/N for i in allv])
    recon.append({'arm':arm,'sigma':s,'metric':metric,'max_parent_abs_residual':float(max(abs(v)))})
 assert max(r['max_parent_abs_residual'] for r in recon)<1e-9
 W=np.load(D/'WAVELET_MATRIX.npy').astype(np.float64);rg=np.random.default_rng(731270804)
 uu=rg.standard_normal(N);rr=rg.standard_normal(N);mask=np.ones(N);mask[0]=0
 mask_identity=float(abs(np.dot(uu*mask,rr)-np.dot(wave(uu*mask),wave(rr))))
 comm=float(np.linalg.norm(wave(uu*mask)-wave(uu)*mask))
 dump('ADDITIVE_CHECKS.json',{'reconstruction':recon,'max_parent_abs_residual':max(r['max_parent_abs_residual'] for r in recon),
  'time_mask_wavelet_identity_abs':mask_identity,'time_mask_and_wavelet_noncommutation_L2':comm})
 # Parent-level visible-input probes; these are exploratory and get unadjusted intervals.
 probe_data={}
 with (D/'RESIDUAL_DEPENDENCY_PROBES.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   k=(r['arm'],float(r['sigma']),r['family'],r['group']);probe_data.setdefault(k,[]).append((int(r['parent']),float(r['moment'])))
 ps=[]
 for (arm,s,fam,group),vv in probe_data.items():
  vals=dict(vv);ids=sorted(vals);v=np.array([vals[i] for i in ids]);lo=np.array([vals[i] for i in ids if branch[i]=='local']);hi=np.array([vals[i] for i in ids if branch[i]=='global'])
  se=math.sqrt(lo.var(ddof=1)/(4*len(lo))+hi.var(ddof=1)/(4*len(hi)))
  ps.append({'arm':arm,'sigma':s,'family':fam,'band':group,'n_parent':len(ids),'mean':float(v.mean()),
   'se_parent_stratified':se,'CI95_exploratory_low':float(v.mean()-1.96*se),'CI95_exploratory_high':float(v.mean()+1.96*se)})
 rowsout('PROBE_SUMMARY.csv',ps)
 grad=rowsin('GRADIENT_TASK_DECOMPOSITION.csv');cos=rowsin('GRADIENT_COSINES.csv');opt=rowsin('OPTIMIZER_SCALE_AUDIT.csv')
 gc={}
 for r in cos:
  k=(r['kind'],r['sigma_A'],r['sigma_B'],r['band_A'],r['band_B'])
  if r['cosine']!='':gc.setdefault(k,[]).append(float(r['cosine']))
 gsum=[{'kind':k[0],'sigma_A':k[1],'sigma_B':k[2],'band_A':k[3],'band_B':k[4],
  'median_cosine':float(np.median(v)),'negative_fraction':float(np.mean(np.array(v)<0)),'n':len(v)} for k,v in gc.items()]
 rowsout('GRADIENT_COSINE_SUMMARY.csv',gsum)
 # DEV-only clean descriptor, with centered variance distinguished from mean square.
 dev=np.load(EXP/'DEV_PANEL.npz',allow_pickle=False);c=wave(dev['x'].astype(np.float64));groups,_=groups_from_meta();desc=[]
 for s in SIGMAS:
  for name,idx in groups.items():
   v=c[:,idx].reshape(-1);desc.append({'sigma':s,'group':name,'d':len(idx),'clean_mean':float(v.mean()),
    'clean_centered_variance':float(v.var(ddof=1)),'clean_mean_square':float(np.mean(v*v)),
    'mean_square_over_sigma2':float(np.mean(v*v)/s**2),'variance_over_sigma2':float(v.var(ddof=1)/s**2),
    'p05':float(np.quantile(v,.05)),'p95':float(np.quantile(v,.95))})
 rowsout('CLEAN_WAVELET_DESCRIPTIVE.csv',desc)
 # Visuals: signed balance remains signed, time support metadata stays in CSV.
 def matrix(metric,arm='BASE20'):
  return np.array([[next(z['mean'] for z in summary if z['arm']==arm and z['sigma']==s and z['group']==b and z['metric']==metric) for b in BANDS] for s in SIGMAS])
 fig,ax=plt.subplots(1,2,figsize=(11,4));r=matrix('risk');b=matrix('B_DSM')
 for a,v,title,cmap in zip(ax,(r,b),('DSM residual risk','Signed balance B'),('viridis','coolwarm')):
  im=a.imshow(v,aspect='auto',cmap=cmap);a.set_xticks(range(6),BANDS);a.set_yticks(range(6),[str(s) for s in SIGMAS]);a.set_xlabel('orthogonal wavelet band');a.set_ylabel('sigma');a.set_title(title);fig.colorbar(im,ax=a)
 fig.tight_layout();fig.savefig(D/'sigma_wavelet_risk_balance.png',dpi=170);plt.close(fig)
 positions=('early','middle','late','boundary','mixed');h=np.array([[next((z['mean'] for z in summary if z['arm']=='BASE20' and z['sigma']==.003 and z['group']==b+'_'+p and z['metric']=='B_DSM'),np.nan) for p in positions] for b in BANDS])
 fig,ax=plt.subplots(figsize=(8,5));im=ax.imshow(h,aspect='auto',cmap='coolwarm',vmin=-np.nanmax(abs(h)),vmax=np.nanmax(abs(h)));ax.set_xticks(range(len(positions)),positions);ax.set_yticks(range(6),BANDS);ax.set_title('BASE20 signed B at sigma=.003; boundary/mixed separate');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(D/'physical_time_wavelet_balance.png',dpi=170);plt.close(fig)
 families=('self','local','cross','long');pv=np.array([[next((z['mean'] for z in ps if z['arm']=='BASE20' and z['sigma']==.003 and z['family']==f and z['band']==b),np.nan) for b in BANDS] for f in families])
 fig,ax=plt.subplots(figsize=(8,4));im=ax.imshow(pv,aspect='auto',cmap='coolwarm',vmin=-np.nanmax(abs(pv)),vmax=np.nanmax(abs(pv)));ax.set_xticks(range(6),BANDS);ax.set_yticks(range(4),families);ax.set_title('Visible-input residual moments, BASE20 sigma=.003');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(D/'residual_dependency.png',dpi=170);plt.close(fig)
 sigs=('0.003','0.01','0.05','0.3','mixed');gm=np.full((5,5),np.nan)
 for row in gsum:
  if row['kind']=='across_sigma' and row['band_A']==row['band_B']=='full':
   i=sigs.index(row['sigma_A']);j=sigs.index(row['sigma_B']);gm[i,j]=gm[j,i]=row['median_cosine']
 np.fill_diagonal(gm,1)
 fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(gm,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(5),sigs);ax.set_yticks(range(5),sigs);ax.set_title('Raw DSM full-gradient median cosine, 16 batch-seed snapshots');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(D/'gradient_task_interaction.png',dpi=170);plt.close(fig)
 acc=read('COMPUTE_ACCOUNTING.json');acc['report_seconds']=time.time()-t0;acc['wavelet_matrix_peak_bytes']=int(W.nbytes);dump('COMPUTE_ACCOUNTING.json',acc)
 print(json.dumps({'reported':True,'primary_critical':crit,'max_additive_error':max(r['max_parent_abs_residual'] for r in recon),'seconds':round(time.time()-t0,1)}),flush=True)


def main():
 a=argparse.ArgumentParser();a.add_argument('phase',choices=('seal','operator','inference','gradient','report'));z=a.parse_args()
 globals()[z.phase]()
if __name__=='__main__':main()
