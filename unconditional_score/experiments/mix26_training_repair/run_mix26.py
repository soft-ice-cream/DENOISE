"""Frozen-source MIX26 sigma-sampling pilot. Never calls posterior code."""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
sys.path.insert(0,str(ROOT/'experiments/v16_prior_preserving_mixture_run01'))
from v16_common import model,sha,atomic_json,atomic_pt,append_jsonl,state_digest
C=json.loads((H/'config.json').read_text(encoding='utf-8'))
SIGMAS=tuple(float(s) for s in C['evaluation_sigmas'])
N=2048;B=8

def backend():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no long CPU fallback')
    return {'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'free_bytes':torch.cuda.mem_get_info()[0]}

def verify_data():
    p=H/'DATA/manifest.json'
    if sha(p)!=C['data_manifest_sha256']:raise RuntimeError('DATA_MANIFEST_SHA_MISMATCH')
    m=json.loads(p.read_text(encoding='utf-8'))
    for row in m['sets']:
        if sha(H/row['npz'])!=row['npz_sha256']:raise RuntimeError('DATA_SHA_MISMATCH '+row['name'])
    return m

def load_parent(seed):
    p=ROOT/f'experiments/v16_prior_preserving_mixture_run01/TRAIN/checkpoints/MIX25_{seed}/last.pt'
    if sha(p)!=C['parent_sha256'][str(seed)]:raise RuntimeError('PARENT_SHA_MISMATCH')
    z=torch.load(p,map_location='cpu',weights_only=False)
    if z['step']!=4000 or z['arm']!='MIX25' or z['seed']!=seed or z['seen']!=32000:raise RuntimeError('PARENT_IDENTITY_MISMATCH')
    if state_digest(z['ema'])!=z['ema_hash']:raise RuntimeError('PARENT_EMA_HASH_MISMATCH')
    return z

def make_model(seed,train):
    z=load_parent(seed);net=model(False)
    net.load_state_dict(z['ema'],strict=True)
    net.requires_grad_(train);net.train(train)
    return net

def data(name):
    with np.load(H/'DATA'/f'{name}.npz',allow_pickle=False) as z:
        x=np.asarray(z['x'],np.float32);e=np.asarray(z['epsilon'],np.float32);ids=np.asarray(z['sample_id'])
    meta=[json.loads(s) for s in (H/'DATA'/f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(x)!=len(meta) or len(x)!=len(ids):raise RuntimeError('data length mismatch')
    return x,e,ids,meta

def sample_step(seed,step,arm,x):
    ix=np.random.default_rng(np.random.SeedSequence([seed,step,101])).integers(0,len(x),B)
    eps=np.random.default_rng(np.random.SeedSequence([seed,step,102])).standard_normal((B,N),dtype=np.float32)
    r=np.random.default_rng(np.random.SeedSequence([seed,step,103]))
    if arm=='T0':s=np.exp(r.uniform(math.log(.003),0.,B))
    elif arm=='T1':
        edges=np.asarray(C['sigma_bins'],np.float64)
        s=np.concatenate([np.exp(r.uniform(math.log(edges[j]),math.log(edges[j+1]),2)) for j in range(4)])
        s=s[r.permutation(B)]
    elif arm=='T2':
        s=np.r_[np.exp(r.uniform(math.log(.003),math.log(.03),4)),
                np.exp(r.uniform(math.log(.03),0.,4))]
        s=s[r.permutation(B)]
    else:raise ValueError(arm)
    s=s.astype(np.float32);u=(x[ix]+s[:,None]*eps).astype(np.float32)
    raw=hashlib.sha256(np.ascontiguousarray(ix).tobytes()+np.ascontiguousarray(eps).tobytes()).hexdigest()
    bins=np.histogram(s,np.asarray(C['sigma_bins']))[0].tolist()
    return u,eps,s,ix,raw,bins

def ckpath(arm,seed):return H/'low_sigma'/arm/str(seed)/'last.pt'

def validate_checkpoint(z,arm,seed):
    if z['version']!=C['version'] or z['arm']!=arm or z['seed']!=seed or z['source_sha']!=C['parent_sha256'][str(seed)]:
        raise RuntimeError('CHECKPOINT_IDENTITY_MISMATCH')
    if z['config_sha']!=sha(H/'config.json') or z['manifest_sha']!=C['data_manifest_sha256']:
        raise RuntimeError('CHECKPOINT_CONFIG_DATA_MISMATCH')
    if z['seen']!=z['step']*B or z['next_batch_hash']!=sample_step(seed,z['step']+1,arm,data('train')[0])[4]:
        raise RuntimeError('CHECKPOINT_CURSOR_MISMATCH')
    if z['model_sha']!=state_digest(z['model']) or z['ema_sha']!=state_digest(z['ema']):
        raise RuntimeError('CHECKPOINT_PARAM_HASH_MISMATCH')
    steps={int(v['step']) for v in z['optimizer']['state'].values() if 'step' in v}
    if z['step'] and steps!={z['step']}:raise RuntimeError('CHECKPOINT_OPTIMIZER_STEP_MISMATCH')
    for d in (z['model'],z['ema']):
        if not all(bool(torch.isfinite(v).all()) for v in d.values() if torch.is_tensor(v) and v.is_floating_point()):
            raise RuntimeError('CHECKPOINT_NONFINITE')
    for slot in z['optimizer']['state'].values():
        if not all(bool(torch.isfinite(v).all()) for v in slot.values() if torch.is_tensor(v) and v.is_floating_point()):
            raise RuntimeError('CHECKPOINT_OPTIMIZER_NONFINITE')

def checkpoint(arm,seed,step,net,ema,opt,x):
    return {'version':C['version'],'arm':arm,'seed':seed,'step':step,'seen':step*B,
            'source_step':4000,'source_sha':C['parent_sha256'][str(seed)],
            'config_sha':sha(H/'config.json'),'manifest_sha':C['data_manifest_sha256'],
            'model':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
            'ema':{k:v.detach().cpu().clone() for k,v in ema.state_dict().items()},
            'optimizer':copy.deepcopy(opt.state_dict()),'torch_cpu_rng':torch.get_rng_state(),
            'torch_cuda_rng':torch.cuda.get_rng_state_all(),
            'next_batch_hash':sample_step(seed,step+1,arm,x)[4],
            'model_sha':state_digest(net.state_dict()),'ema_sha':state_digest(ema.state_dict())}

def training(arm,seed,smoke=False):
    if arm not in C['arms'] or seed not in C['seeds']:raise ValueError('unlocked arm/seed')
    backend();verify_data();x,_,_,_=data('train')
    out=(H/'ENGINEERING'/arm/str(seed)) if smoke else ckpath(arm,seed).parent
    out.mkdir(parents=True,exist_ok=True);last=out/'last.pt'
    lock=out/'RUNNING.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f'exclusive lock exists: {lock}')
    with os.fdopen(fd,'w') as f:f.write(json.dumps({'pid':os.getpid(),'started_utc':time.time()}))
    net=make_model(seed,True);ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=C['optimizer']['lr'],betas=tuple(C['optimizer']['betas']),weight_decay=0.)
    start=0;log=out/'train.jsonl'
    try:
        if last.exists():
            z=torch.load(last,map_location='cpu',weights_only=False)
            validate_checkpoint(z,arm,seed)
            net.load_state_dict(z['model'],strict=True);ema.load_state_dict(z['ema'],strict=True);opt.load_state_dict(z['optimizer'])
            torch.set_rng_state(z['torch_cpu_rng']);torch.cuda.set_rng_state_all(z['torch_cuda_rng']);start=int(z['step'])
        elif any(out.iterdir()) and set(p.name for p in out.iterdir())!={'RUNNING.lock'}:
            raise RuntimeError('nonempty fresh run directory')
        else:atomic_pt(last,checkpoint(arm,seed,0,net,ema,opt,x))
        stop=2 if smoke else C['updates']
        for step in range(start+1,stop+1):
            u,e,s,ix,common,bins=sample_step(seed,step,arm,x)
            ut=torch.as_tensor(u,device='cuda')[:,None]
            et=torch.as_tensor(e,device='cuda')[:,None]
            st=torch.as_tensor(s,device='cuda')
            lr=C['optimizer']['lr']*min(1.,step/C['optimizer']['warmup_steps'])
            for g in opt.param_groups:g['lr']=lr
            opt.zero_grad(set_to_none=True);losses=[]
            with sdpa_kernel(SDPBackend.MATH):
                for j in range(0,B,C['micro_batch']):
                    q=net(ut[j:j+2],st[j:j+2]);li=(q+et[j:j+2]).square().mean()
                    if not bool(torch.isfinite(q).all() and torch.isfinite(li)):
                        raise FloatingPointError(f'nonfinite q/loss at {step}')
                    (li/4).backward();losses.append(float(li.detach()))
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),C['optimizer']['clip_grad'])
            if not bool(torch.isfinite(grad)):raise FloatingPointError(f'nonfinite gradient at {step}')
            opt.step()
            with torch.no_grad():
                for a,b in zip(ema.parameters(),net.parameters()):a.lerp_(b,1-C['ema_decay'])
                for a,b in zip(ema.buffers(),net.buffers()):a.copy_(b)
            row={'step':step,'seen':step*B,'arm':arm,'seed':seed,'loss':float(np.mean(losses)),
                 'lr':lr,'grad_preclip':float(grad),'clipped':bool(float(grad)>1.),
                 'sigma_bins':bins,'sigma_min':float(s.min()),'sigma_max':float(s.max()),
                 'input_pair_hash':common if step in (1,2,100,500,1000) else None,'updated_utc':time.time()}
            append_jsonl(log,row)
            if step%100==0 or step==1 or (smoke and step==2) or step==C['updates']:
                ck=checkpoint(arm,seed,step,net,ema,opt,x)
                atomic_pt(last,ck)
                if not smoke and step in (500,1000):atomic_pt(out/f'step_{step:04d}.pt',ck)
                atomic_json(out/'status.json',{'state':'smoke_completed' if smoke and step==2 else 'completed' if step==C['updates'] else 'running',
                            'pid':os.getpid(),'step':step,'seen':step*B,'arm':arm,'seed':seed,
                            'checkpoint_sha256':sha(last),'latest_loss':row['loss'],'updated_utc':time.time()})
                print(json.dumps({'arm':arm,'seed':seed,'step':step,'loss':round(row['loss'],5)}),flush=True)
        return start,stop
    except BaseException as err:
        append_jsonl(out/'error.jsonl',{'error':repr(err),'traceback':traceback.format_exc(),'utc':time.time()})
        try:atomic_json(out/'status.json',{'state':'failed','last_healthy_step':start if not last.exists() else int(torch.load(last,map_location='cpu',weights_only=False)['step']),
                         'original_error':repr(err),'updated_utc':time.time()})
        except BaseException as secondary:(out/'STATUS_WRITE_FAILURE.txt').write_text(f'original={err!r}\nsecondary={secondary!r}\n')
        raise
    finally:
        try:lock.unlink()
        except FileNotFoundError:pass

def metrics(x,eps,u,q,metadata,sigma):
    d=u+sigma*q
    r=q+eps
    q64=q.astype(np.float64);target=-eps.astype(np.float64)
    qcos=np.sum(q64*target,axis=1)/np.maximum(np.sqrt(np.sum(q64*q64,axis=1)*np.sum(target*target,axis=1)),1e-20)
    qrms_ratio=float(np.sqrt(np.mean(q64*q64)/max(np.mean(target*target),1e-20)))
    n=len(x);w=np.arange(N)
    z=np.mean(x.astype(np.float64)**2,axis=1)
    derr=(d-x).astype(np.float64)
    nrmse=np.sqrt(np.mean(derr**2,axis=1)/np.maximum(z,1e-20))
    dot=np.sum(x.astype(np.float64)*d,axis=1)
    corr=dot/np.maximum(np.sqrt(np.sum(x.astype(np.float64)**2,axis=1)*np.sum(d.astype(np.float64)**2,axis=1)),1e-20)
    j=np.array([m['J'] for m in metadata])[:,None]
    frf_true=np.fft.rfft(x/j,axis=1);frf_pred=np.fft.rfft(d/j,axis=1)
    hz=np.fft.rfftfreq(N,1/512);band=(hz>=10)&(hz<=220)
    frf_rel=float(np.mean(np.abs(frf_pred[:,band]-frf_true[:,band])**2)/max(np.mean(np.abs(frf_true[:,band])**2),1e-20))
    amp_rel_frf=float(np.mean((abs(frf_pred[:,band])-abs(frf_true[:,band]))**2)/max(np.mean(abs(frf_true[:,band])**2),1e-20))
    valid_phase=band[None,:]&(abs(frf_true)>=.05*np.max(abs(frf_true[:,band]),axis=1)[:,None])
    phase_rad=np.angle(frf_pred*np.conj(frf_true))
    phase_abs_mean=float(np.mean(abs(phase_rad[valid_phase]))) if valid_phase.any() else None
    mode_total=mode_detected=mode_clean_observable=mode_detected_observable=0
    false_peaks=pred_peaks=0
    weak_total=weak_detected=weak_clean_observable=weak_detected_observable=0
    for i,m in enumerate(metadata):
        true_freq=np.asarray(m['f_hz'],dtype=np.float64)
        def peaks(z):
            mag=abs(z);idx,_=find_peaks(mag,prominence=.05*max(float(mag[band].max()),1e-20))
            return hz[idx[(hz[idx]>=10)&(hz[idx]<=220)]]
        cp=peaks(frf_true[i]);pp=peaks(frf_pred[i]);pred_peaks+=len(pp)
        def matched(frequencies,peaks_hz):
            if not len(frequencies) or not len(peaks_hz):return set(),set()
            cost=abs(frequencies[:,None]-peaks_hz[None,:])
            rr,cc=linear_sum_assignment(cost)
            valid=[(int(a),int(b)) for a,b in zip(rr,cc) if cost[a,b]<=.75]
            return {a for a,b in valid},{b for a,b in valid}
        clean_match,_=matched(true_freq,cp);pred_match,pred_peak_match=matched(true_freq,pp)
        mode_total+=len(true_freq)
        for j,f in enumerate(true_freq):
            clean_ok=j in clean_match;pred_ok=j in pred_match
            mode_clean_observable+=int(clean_ok);mode_detected+=int(pred_ok)
            mode_detected_observable+=int(clean_ok and pred_ok)
        wi=int(m.get('weak_mode_index',-1))
        if wi>=0:
            co=wi in clean_match;po=wi in pred_match
            weak_total+=1;weak_detected+=int(po);weak_clean_observable+=int(co)
            weak_detected_observable+=int(co and po)
        false_peaks+=len(pp)-len(pred_peak_match)
    amp_rel=np.abs(np.max(abs(d),axis=1)-np.max(abs(x),axis=1))/np.maximum(np.max(abs(x),axis=1),1e-8)
    env=[]
    for a,b in ((0,256),(256,1024),(1024,2048)):
        ex=np.sqrt(np.mean(x[:,a:b].astype(np.float64)**2,axis=1));ed=np.sqrt(np.mean(d[:,a:b].astype(np.float64)**2,axis=1))
        env.append(float(np.median(np.abs(ed-ex)/np.maximum(ex,1e-8))))
    return {'samples':n,'sigma':sigma,'q_dsm_mse':float(np.mean(r.astype(np.float64)**2)),
            'q_vs_dsm_target_cosine_mean':float(np.mean(qcos)),
            'q_vs_dsm_target_rms_ratio':qrms_ratio,
            'first_q_exact_mse':float(np.mean((q[:,0].astype(np.float64)+u[:,0].astype(np.float64)/sigma)**2)),
            'body_q_dsm_mse':float(np.mean(r[:,1:1536].astype(np.float64)**2)),
            'tail_q_dsm_mse':float(np.mean(r[:,1536:].astype(np.float64)**2)),
            'last63_q_dsm_mse':float(np.mean(r[:,-64:-1].astype(np.float64)**2)),
            'last_q_dsm_mse':float(np.mean(r[:,-1].astype(np.float64)**2)),
            'D_mse':float(np.mean(derr**2)),'D_nrmse_p50':float(np.median(nrmse)),
            'D_nrmse_p90':float(np.quantile(nrmse,.9)),'D_corr_mean':float(np.mean(corr)),
            'peak_amplitude_relative_error_p50':float(np.median(amp_rel)),
            'envelope_relative_error_p50_by_interval':env,'complex_frf_relative_mse_10_220':frf_rel,
            'frf_magnitude_relative_mse_10_220':amp_rel_frf,'frf_phase_abs_mean_rad_on_strong_clean_bins':phase_abs_mean,
            'modal_true_count':mode_total,'modal_detected_count':mode_detected,
            'modal_recall_all':mode_detected/mode_total if mode_total else None,
            'modal_clean_observable_count':mode_clean_observable,
            'modal_recall_clean_observable':mode_detected_observable/mode_clean_observable if mode_clean_observable else None,
            'modal_predicted_peak_count':pred_peaks,'modal_false_peak_count':false_peaks,
            'modal_precision_proxy':(pred_peaks-false_peaks)/pred_peaks if pred_peaks else None,
            'weak_applicable_count':weak_total,'weak_mode_detected_count':weak_detected,
            'weak_mode_recall_all_applicable':weak_detected/weak_total if weak_total else None,
            'weak_mode_clean_observable_count':weak_clean_observable,
            'weak_mode_recall_clean_observable':weak_detected_observable/weak_clean_observable if weak_clean_observable else None}

def evaluate(name,seed,arm,step,kind,split):
    backend();m=verify_data();x,e,ids,meta=data(split)
    if arm=='SOURCE':net=make_model(seed,False);source_sha=C['parent_sha256'][str(seed)]
    else:
        p=ckpath(arm,seed) if step==1000 else ckpath(arm,seed).parent/f'step_{step:04d}.pt'
        z=torch.load(p,map_location='cpu',weights_only=False);validate_checkpoint(z,arm,seed)
        if z['step']!=step:raise RuntimeError('wrong evaluation checkpoint step')
        net=make_model(seed,False);net.load_state_dict(z['model' if kind=='raw' else 'ema'],strict=True)
        source_sha=sha(p)
    net.eval();net.requires_grad_(False)
    before=state_digest(net.state_dict());rows=[]
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        for s in SIGMAS:
            u=(x+np.float32(s)*e).astype(np.float32);qs=[]
            for a in range(0,len(x),8):
                ut=torch.from_numpy(u[a:a+8]).to('cuda')[:,None]
                st=torch.full((len(ut),),s,device='cuda',dtype=torch.float32)
                q=net(ut,st)[:,0].cpu().numpy()
                if not np.isfinite(q).all():raise FloatingPointError('nonfinite evaluation q')
                qs.append(q)
            q=np.concatenate(qs)
            row=metrics(x,e,u,q,meta,s);row.update({'split':split,'seed':seed,'arm':arm,'step':step,'kind':kind,'checkpoint_sha256':source_sha})
            rows.append(row)
    if state_digest(net.state_dict())!=before:raise RuntimeError('evaluation mutated model')
    out=H/'evaluation'/name;out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/f'{split}.json',{'version':C['version'],'config_sha':sha(H/'config.json'),'manifest_sha':C['data_manifest_sha256'],
               'model':{'arm':arm,'seed':seed,'step':step,'kind':kind,'checkpoint_sha256':source_sha},'rows':rows})
    return rows

def baseline():
    for seed in C['seeds']:
        for split in ('dev','test_iid','test_weak','test_highcount','test_nearfreq','test_gain_boundary','test_window_shifted'):
            evaluate(f'MIX25_REPRO_{seed}',seed,'SOURCE',4000,'ema',split)
            print(f'baseline {seed} {split}',flush=True)

def final_eval():
    for arm in C['arms']:
        for seed in C['seeds']:
            p=ckpath(arm,seed)
            z=torch.load(p,map_location='cpu',weights_only=False);validate_checkpoint(z,arm,seed)
            if z['step']!=C['updates']:raise RuntimeError(f'incomplete {arm}/{seed}: {z["step"]}')
            for kind in ('raw','ema'):
                for split in ('dev','test_iid','test_weak','test_highcount','test_nearfreq','test_gain_boundary','test_window_shifted'):
                    evaluate(f'{arm}_{seed}_{kind}',seed,arm,1000,kind,split)
                    print(f'eval {arm} {seed} {kind} {split}',flush=True)

def main():
    pa=argparse.ArgumentParser();pa.add_argument('command',choices=['baseline','train','smoke','final_eval','selftest']);pa.add_argument('--arm',choices=C['arms']);pa.add_argument('--seed',type=int,choices=C['seeds']);a=pa.parse_args()
    if a.command=='baseline':baseline()
    elif a.command=='train':
        if not a.arm or not a.seed:pa.error('train requires --arm and --seed')
        training(a.arm,a.seed)
    elif a.command=='smoke':
        if not a.arm or not a.seed:pa.error('smoke requires --arm and --seed')
        training(a.arm,a.seed,smoke=True)
    elif a.command=='final_eval':final_eval()
    else:
        verify_data();backend()
        x,_,_,_=data('train')
        for seed in C['seeds']:
            a=sample_step(seed,1,'T0',x);b=sample_step(seed,1,'T1',x);c=sample_step(seed,1,'T2',x)
            assert a[4]==b[4]==c[4] and all(len(t[2])==8 for t in (a,b,c))
            assert b[5]==[2,2,2,2] and sum(.003<=v<=.03 for v in c[2])==4
        print('SELFTEST_PASS paired clean/epsilon, T1 bins, T2 low count, identity')
if __name__=='__main__':main()
