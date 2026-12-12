"""Fixed-Gaussian single-scale oracle diagnostic; endpoint comparison, no model selection."""
import argparse, copy, hashlib, json, math, random, sys, traceback
from pathlib import Path
import numpy as np
import torch
import train_score as core

def loss_fn(error,q,balanced):
    e=error.float()[:,0,:]
    if not balanced: return e.square().mean()
    tangent=e@q
    normal=e-tangent@q.T
    return (.5*tangent.square().sum(1)/q.shape[1]+.5*normal.square().sum(1)/(e.shape[1]-q.shape[1])).mean()

def learning_rate(step,c):
    return c['train']['lr']*min(1.,step/max(1,c['train']['warmup']))

@torch.no_grad()
def evaluate(c,meta,model,device):
    model.eval()
    rng=np.random.default_rng(c['eval']['seed'])
    clean=core.draw_clean(c,meta,'val',rng,c['eval']['samples'])
    eps=rng.standard_normal(clean.shape).astype(np.float32)
    cov=core.oracle_covariance(c,meta,device)
    h,_,_=core.gaussian_components(c['data'])
    q=torch.linalg.qr(torch.tensor(h,device=device,dtype=torch.float64),mode='reduced')[0]
    rows=[]
    for sig in c['eval']['sigmas']:
        chol=torch.linalg.cholesky(cov+sig**2*torch.eye(len(cov),device=device,dtype=torch.float64))
        sums=dict(total=0.,tangent=0.,normal=0.,tangent_cosine=0.,zero_tangent=0.,reverse_fraction=0.)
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
                  'zero_tangent':tt.square().mean(),'reverse_fraction':((pt*tt).sum(1)<0).double().mean()}
            for k,v in vals.items(): sums[k]+=float(v)*b
        row={k:v/len(clean) for k,v in sums.items()};row['sigma']=sig
        row['tangent_to_zero_ratio']=row['tangent']/row['zero_tangent']
        assert all(math.isfinite(v) for v in row.values())
        rows.append(row)
    return {'split':'val','per_sigma':rows,'mean_total':float(np.mean([r['total'] for r in rows]))}

def run(c,out,device,resume=False):
    core.validate_config(c)
    tr=c['train'];assert c['data']['kind']=='gaussian' and c['data']['n']==256
    assert tr['fixed_sigma']==.003 and tr['target_mode']=='oracle_target' and tr['precision']=='fp32'
    assert tr['lr_schedule']=='warmup_constant' and tr['direction_loss'] in ('unweighted','balanced')
    assert tr['min_snr_gamma'] is None
    source=Path(tr['init_from_ema']);src=torch.load(source,map_location='cpu',weights_only=False)
    assert src['step']==20000 and src['config']['data']==c['data'] and src['config']['model']==c['model']
    if (out/'last.pt').exists() and not resume: raise ValueError('Existing checkpoint: require explicit --resume')
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text())==c
    core.seed_all(tr['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=src['meta'];net=core.PreconditionedScore(c,meta['sigma_data']).to(device)
    net.load_state_dict(src['ema']);ema=copy.deepcopy(net).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=tr['lr'],betas=(.9,.99),weight_decay=tr['weight_decay'])
    cov=core.oracle_covariance(c,meta,device);eig=torch.linalg.eigh(cov)
    h,_,_=core.gaussian_components(c['data']);q=torch.linalg.qr(torch.tensor(h,device=device,dtype=torch.float64),mode='reduced')[0].float()
    assert q.shape==(256,6)
    rng=np.random.default_rng(tr['seed']+7000);start=0;seen=0;log_beta=0.
    if resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert ck['config']==c and ck['meta']==meta
        net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);optimizer.load_state_dict(ck['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v) and k!='step':state[k]=v.to(device)
        start=ck['step'];seen=ck['seen'];log_beta=ck['log_beta_product']
        rng.bit_generator.state=ck['data_rng'];random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng'])
        torch.cuda.set_rng_state_all(ck['cuda_rng'])
    core.write_json(out/'config.json',c);core.write_json(out/'data_meta.json',meta)
    if not resume:core.write_json(out/'initialization.json',{'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_step':20000,'network_and_ema':'source EMA','optimizer':'fresh AdamW','seed':tr['seed'],'precision':'FP32; TF32 disabled'})
    core.update_status(out,state='running',pid=core.os.getpid(),step=start,total_steps=tr['steps'],error=None,quality_accepted=False,planned_steps_completed=False,checkpoint=str(out/'last.pt') if resume else None)
    latest=None
    def validate(step):
        result={'step':step,'raw':evaluate(c,meta,net,device),'ema':evaluate(c,meta,ema,device),'ema_one_minus_product_beta':-math.expm1(log_beta)}
        core.write_json(out/f'validation_{step:07d}.json',result)
        core.update_status(out,latest_validation=result)
        core.write_json(out/'summary.json',{'state':'running','step':step,'total_steps':tr['steps'],'latest_validation':result,'selection':'fixed endpoint; no best checkpoint','quality_accepted':False})
        return result
    if not resume:latest=validate(0)
    effective=tr['micro_batch']*tr['accumulation']
    for step in range(start+1,tr['steps']+1):
        net.train();optimizer.zero_grad(set_to_none=True)
        x=torch.tensor(core.draw_clean(c,meta,'train',rng,effective),device=device)[:,None,:]
        eps=torch.randn_like(x);sigmas=torch.full((effective,),.003,device=device)
        if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite data')
        for group in optimizer.param_groups:group['lr']=learning_rate(step,c)
        batch_loss=0.
        for offset in range(0,effective,tr['micro_batch']):
            sl=slice(offset,offset+tr['micro_batch']);u=x[sl]+.003*eps[sl]
            target=core.oracle_target(u,sigmas[sl],*eig,net.sigma_data)
            assert not target.requires_grad
            loss=loss_fn(net.raw(u,sigmas[sl])-target,q,tr['direction_loss']=='balanced')
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite loss')
            (loss/tr['accumulation']).backward();batch_loss+=float(loss.detach())/tr['accumulation']
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),tr['clip_grad'],error_if_nonfinite=True)
        optimizer.step()
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):raise FloatingPointError('Nonfinite parameters')
        seen+=effective;beta=core.update_ema(ema,net,seen,effective,tr['ema_half_life_samples']);log_beta+=math.log(beta)
        record={'step':step,'loss':batch_loss,'grad_norm':float(norm),'lr':learning_rate(step,c),'beta':beta,'ema_one_minus_product_beta':-math.expm1(log_beta)}
        if step<=2:record['draw_sha256']=hashlib.sha256(x.cpu().numpy().tobytes()+eps.cpu().numpy().tobytes()).hexdigest()
        if step<=2 or step%tr['log_every']==0:
            with (out/'train.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        core.update_status(out,step=step,latest_loss=batch_loss)
        if step%tr['eval_every']==0 or step==tr['steps']:
            latest=validate(step)
            payload={'config':c,'meta':meta,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'seen':seen,'log_beta_product':log_beta,'data_rng':rng.bit_generator.state,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            core.save_checkpoint(out/'last.pt',payload)
            core.update_status(out,checkpoint=str(out/'last.pt'))
    core.update_status(out,state='completed',planned_steps_completed=True)
    core.write_json(out/'summary.json',{'state':'completed','step':tr['steps'],'total_steps':tr['steps'],'latest_validation':latest,'selection':'fixed endpoint; no best checkpoint','quality_accepted':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);out=Path(a.out);c=json.loads(Path(a.config).read_text())
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        run(c,out,torch.device('cuda'),a.resume)
    except Exception as exc:
        core.record_failure(out,exc,c['train']['steps'])
        raise
