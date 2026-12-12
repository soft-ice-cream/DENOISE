"""Gaussian 16-focus / 48-full-range oracle diagnostic; no model selection."""
import argparse, copy, hashlib, json, math, random, sys, traceback, os, time, uuid
from pathlib import Path
import numpy as np
import torch
import train_score as core
from train_sigma0003 import loss_fn, learning_rate

SOURCE_SHA='333d7239bdd1926786f5f6adc18a7a9ae8184674e55a692087c45807656cf421'

class ReplaySampler:
    """Dedicated CPU RNG wrapping the unchanged original stratified sampler."""
    def __init__(self,c):
        self.config=c
        self.rng=torch.Generator().manual_seed(c['train']['seed']+17000).get_state()
        self.updates=0
    def draw(self):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.rng)
            full=core.sample_sigmas(self.config,48,torch.device('cpu'))
            sigma=torch.cat((torch.full((16,),.003),full))
            focus=torch.arange(64)<16
            order=torch.randperm(64)
            sigma,focus=sigma[order],focus[order]
            self.rng=torch.get_rng_state()
        self.updates+=1
        assert int(focus.sum())==16 and int((~focus).sum())==48
        return sigma,focus
    def state_dict(self):return {'rng_state':self.rng.clone(),'updates':self.updates}
    def load_state_dict(self,state):self.rng=state['rng_state'].clone();self.updates=state['updates']

def save_npz(path,**arrays):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('wb') as handle:np.savez_compressed(handle,**arrays)
        for attempt in range(5):
            try:os.replace(tmp,path);break
            except OSError as exc:
                if getattr(exc,'winerror',None) not in (5,32,33) or attempt==4:raise
                time.sleep(.05*2**attempt)
    finally:
        try:tmp.unlink(missing_ok=True)
        except OSError:pass

@torch.no_grad()
def evaluate(c,meta,model,device,sigmas=None,pred_path=None):
    model.eval()
    rng=np.random.default_rng(c['eval']['seed'])
    clean=core.draw_clean(c,meta,'val',rng,c['eval']['samples'])
    eps=rng.standard_normal(clean.shape).astype(np.float32)
    cov=core.oracle_covariance(c,meta,device)
    h,_,_=core.gaussian_components(c['data'])
    q=torch.linalg.qr(torch.tensor(h,device=device,dtype=torch.float64),mode='reduced')[0]
    rows=[];saved_pred=[];saved_true=[]
    sigmas=c['eval']['sigmas'] if sigmas is None else sigmas
    for sig in sigmas:
        chol=torch.linalg.cholesky(cov+sig**2*torch.eye(len(cov),device=device,dtype=torch.float64))
        sums=dict(total=0.,tangent=0.,normal=0.,tangent_cosine=0.,zero_tangent=0.,reverse_fraction=0.,pred_tangent_energy=0.)
        near_pred=0;near_true=0;valid=0;predictions=[];truths=[]
        for start in range(0,len(clean),c['eval']['batch']):
            u=torch.tensor(clean[start:start+c['eval']['batch']]+sig*eps[start:start+c['eval']['batch']],device=device)[:,None,:]
            sigma=torch.full((len(u),),sig,device=device)
            _,s=model(u,sigma)
            assert bool(torch.isfinite(s).all()),'nonfinite validation score'
            truth=-torch.cholesky_solve(u[:,0,:].double().T,chol).T
            pred=s[:,0,:].double()*sig;truth=truth*sig
            err=pred-truth;et=err@q;en=err-et@q.T
            pt=pred@q;tt=truth@q;b=len(u)
            vals={'total':err.square().mean(),'tangent':et.square().mean(),'normal':en.square().sum(1).mean()/250,
                  'tangent_cosine':torch.nn.functional.cosine_similarity(pt,tt,dim=1).mean(),
                  'zero_tangent':tt.square().mean(),'reverse_fraction':((pt*tt).sum(1)<0).double().mean(),
                  'pred_tangent_energy':pt.square().mean()}
            for k,v in vals.items(): sums[k]+=float(v)*b
            pn=pt.norm(dim=1);tn=tt.norm(dim=1)
            near_pred+=int((pn<=1e-8).sum());near_true+=int((tn<=1e-8).sum());valid+=int(((pn>1e-8)&(tn>1e-8)).sum())
            if pred_path is not None:predictions.append(pt.cpu().numpy());truths.append(tt.cpu().numpy())
        row={k:v/len(clean) for k,v in sums.items()};row['sigma']=sig
        row['tangent_to_zero_ratio']=row['tangent']/row['zero_tangent']
        row['prediction_RMS_over_truth_RMS']=math.sqrt(row['pred_tangent_energy']/row['zero_tangent'])
        row.update(cosine_eps=1e-8,near_zero_prediction_count=near_pred,near_zero_truth_count=near_true,valid_direction_samples=valid,cosine_computed_samples=len(clean))
        assert all(math.isfinite(v) for v in row.values())
        rows.append(row)
        if pred_path is not None:saved_pred.append(np.concatenate(predictions));saved_true.append(np.concatenate(truths))
    identity=hashlib.sha256(clean.tobytes()+eps.tobytes()).hexdigest()
    if pred_path is not None:save_npz(pred_path,q_pred=np.stack(saved_pred),q_true=np.stack(saved_true),sigma=np.array(sigmas),sample_id=np.arange(len(clean)),seed=np.array(c['eval']['seed']),dataset_sha256=np.array(identity))
    return {'split':'fixed_development_validation','dataset_sha256':identity,'cosine_protocol':'per-sample, eps=1e-8, all samples included; valid counts reported separately','per_sigma':rows,'mean_total':float(np.mean([r['total'] for r in rows]))}

def run(c,out,device,resume=False):
    core.validate_config(c)
    tr=c['train'];assert c['data']['kind']=='gaussian' and c['data']['n']==256
    assert tr['focus_sigma']==.003 and tr['focus_count']==16 and tr['full_range_count']==48
    assert tr['micro_batch']*tr['accumulation']==64
    assert tr['target_mode']=='oracle_target' and tr['precision']=='fp32'
    assert tr['lr_schedule']=='warmup_constant' and tr['direction_loss'] in ('unweighted','balanced')
    assert tr['min_snr_gamma'] is None
    source=Path(tr['init_from_ema']);src=torch.load(source,map_location='cpu',weights_only=False)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE_SHA
    assert src['step']==20000 and src['config']['data']==c['data'] and src['config']['model']==c['model']
    assert src['config']['noise']==c['noise']
    if out.exists() and any(out.iterdir()) and not resume: raise ValueError('Nonempty output: refusing to overwrite; use explicit --resume with a healthy last.pt')
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text())==c
    core.seed_all(tr['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=src['meta'];net=core.PreconditionedScore(c,meta['sigma_data']).to(device)
    net.load_state_dict(src['ema']);ema=copy.deepcopy(net).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=tr['lr'],betas=(.9,.99),weight_decay=tr['weight_decay'])
    cov=core.oracle_covariance(c,meta,device);eig=torch.linalg.eigh(cov)
    h,_,_=core.gaussian_components(c['data']);q=torch.linalg.qr(torch.tensor(h,device=device,dtype=torch.float64),mode='reduced')[0].float()
    assert q.shape==(256,6)
    rng=np.random.default_rng(tr['seed']+7000);sampler=ReplaySampler(c);start=0;seen=0;log_beta=0.;clip_count=0
    if resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert ck['config']==c and ck['meta']==meta
        net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);optimizer.load_state_dict(ck['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v) and k!='step':state[k]=v.to(device)
        start=ck['step'];seen=ck['seen'];log_beta=ck['log_beta_product']
        sampler.load_state_dict(ck['sampler']);clip_count=ck['clip_count']
        assert sampler.updates==start
        rng.bit_generator.state=ck['data_rng'];random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng'])
        torch.cuda.set_rng_state_all(ck['cuda_rng'])
    core.write_json(out/'config.json',c);core.write_json(out/'data_meta.json',meta)
    if not resume:core.write_json(out/'initialization.json',{'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_step':20000,'network_and_ema':'source EMA','optimizer':'fresh AdamW','seed':tr['seed'],'precision':'FP32; TF32 disabled'})
    core.update_status(out,state='running',pid=core.os.getpid(),step=start,total_steps=tr['steps'],error=None,quality_accepted=False,planned_steps_completed=False,checkpoint=str(out/'last.pt') if resume else None)
    previous=[p for p in out.glob('validation_*.json') if int(p.stem.split('_')[1])<=start]
    latest=json.loads(max(previous).read_text()) if resume and previous else None
    def validate(step):
        endpoint=step in (0,tr['steps'])
        result={'step':step,'ema_one_minus_product_beta':-math.expm1(log_beta)}
        for kind,model in (('raw',net),('ema',ema)):
            result[kind]=evaluate(c,meta,model,device,pred_path=out/f'predictions_{step:07d}_{kind}.npz' if endpoint else None)
            if endpoint:
                mid=[math.sqrt(a*b) for a,b in zip(c['eval']['sigmas'][:-1],c['eval']['sigmas'][1:])]
                result[kind+'_interpolation']=evaluate(c,meta,model,device,sigmas=mid,pred_path=out/f'interpolation_{step:07d}_{kind}.npz')
        core.write_json(out/f'validation_{step:07d}.json',result)
        core.update_status(out,latest_validation=result)
        core.write_json(out/'summary.json',{'state':'running','step':step,'total_steps':tr['steps'],'latest_validation':result,'selection':'fixed endpoint; no best checkpoint','quality_accepted':False})
        return result
    if not resume:latest=validate(0)
    effective=tr['micro_batch']*tr['accumulation']
    for step in range(start+1,tr['steps']+1):
        net.train();optimizer.zero_grad(set_to_none=True)
        sigma_cpu,focus=sampler.draw()
        x=torch.tensor(core.draw_clean(c,meta,'train',rng,effective),device=device)[:,None,:]
        eps=torch.randn_like(x);sigmas=sigma_cpu.to(device)
        if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite data')
        for group in optimizer.param_groups:group['lr']=learning_rate(step,c)
        batch_loss=0.
        for offset in range(0,effective,tr['micro_batch']):
            sl=slice(offset,offset+tr['micro_batch']);u=x[sl]+sigmas[sl,None,None]*eps[sl]
            target=core.oracle_target(u,sigmas[sl],*eig,net.sigma_data)
            assert not target.requires_grad
            loss=loss_fn(net.raw(u,sigmas[sl])-target,q,tr['direction_loss']=='balanced')
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite loss')
            (loss/tr['accumulation']).backward();batch_loss+=float(loss.detach())/tr['accumulation']
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),tr['clip_grad'],error_if_nonfinite=True)
        clip_count+=int(float(norm)>tr['clip_grad'])
        optimizer.step()
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):raise FloatingPointError('Nonfinite parameters')
        seen+=effective;beta=core.update_ema(ema,net,seen,effective,tr['ema_half_life_samples']);log_beta+=math.log(beta)
        bins=c['eval']['sigmas']
        counts=np.histogram(sigma_cpu[~focus].numpy(),bins=bins)[0].tolist()
        record={'step':step,'loss':batch_loss,'grad_norm_before_clip':float(norm),'clip_multiplier':min(1.,tr['clip_grad']/(float(norm)+1e-6)),
                'clip_count':clip_count,'clip_fraction':clip_count/step,'lr':learning_rate(step,c),'beta':beta,'ema_one_minus_product_beta':-math.expm1(log_beta),
                'focus_count':int(focus.sum()),'full_range_count':int((~focus).sum()),'full_range_bins':bins,'full_range_bin_counts':counts,
                'sigma_origin':' '.join('focus' if f else 'full_range' for f in focus.tolist())}
        if step<=2 or step%tr['log_every']==0:record['draw_sha256']=hashlib.sha256(x.cpu().numpy().tobytes()+eps.cpu().numpy().tobytes()+sigma_cpu.numpy().tobytes()+focus.numpy().tobytes()).hexdigest()
        with (out/'train.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        core.update_status(out,step=step,latest_loss=batch_loss)
        if step in c['eval']['steps'] or step==tr['steps']:
            latest=validate(step)
        if step%tr['eval_every']==0 or step==tr['steps']:
            payload={'config':c,'meta':meta,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'seen':seen,'log_beta_product':log_beta,'sampler':sampler.state_dict(),'clip_count':clip_count,'data_rng':rng.bit_generator.state,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            core.save_checkpoint(out/'last.pt',payload)
            core.update_status(out,checkpoint=str(out/'last.pt'))
    core.update_status(out,state='completed',planned_steps_completed=True)
    core.write_json(out/'summary.json',{'state':'completed','step':tr['steps'],'total_steps':tr['steps'],'latest_validation':latest,'selection':'fixed endpoint; no best checkpoint','quality_accepted':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);out=Path(a.out);c=json.loads(Path(a.config).read_text())
    # Refuse BEFORE the failure writer can change an existing run's status.
    if not a.resume and out.exists() and any(out.iterdir()):
        raise ValueError('Nonempty output: refusing to overwrite; inspect it and use explicit --resume')
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        run(c,out,torch.device('cuda'),a.resume)
    except Exception as exc:
        core.record_failure(out,exc,c['train']['steps'])
        raise
