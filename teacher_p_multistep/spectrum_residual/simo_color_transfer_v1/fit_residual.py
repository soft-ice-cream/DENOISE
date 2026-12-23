"""Fit just a small residual adapter. Frozen P1 outputs come from SHA-checked shards."""
from crio import *
from views import save_source,history,check_ids
from calibrator import *
import os,time,math
def data():
    arrays={};shards={};ps=[]
    for i in range(8):
        tag=f'T{i:02d}';a=out/tag;meta=verify(a)
        assert meta['source']==save_source() and meta['teacher']==TEACHER
        shards[tag]=sha(a/'OK.json')
        ps.extend(read(a/'parents.json'))
        for k in range(4):
            with np.load(a/f'view{k}.npz') as f:
                for key in f.files:arrays.setdefault(key,[]).append(f[key])
    assert len(ps)==1024
    check_ids(ps,history())
    dd={k:torch.from_numpy(np.concatenate(vals,axis=0)) for k,vals in arrays.items()}
    assert dd['mask'].shape==(4096,3) and dd['mask'].sum().item()==11264
    return dd,shards
def main(arm):
    d=out/arm
    t0=time.monotonic();seed=273114
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    data0,shards=data()
    rng=np.random.default_rng(273115)
    order=torch.tensor(np.concatenate([rng.permutation(4096) for j in range(4)]).reshape(1024,16))
    model=Calibrator(arm)
    initial=train.weight_hash(model)
    print('calibrator',arm,initial,'parent batch 16',flush=True)
    npar=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.99),weight_decay=0)
    ckpts=[];logs=[];tests=[]
    for step,idx in enumerate(order,1):
        batch={k:v[idx] for k,v in data0.items()}
        s,x,y,mask,psd=[batch[k] for k in ['s','x','y','mask','d']]
        p=batch['w' if arm=='J0' else 'p']
        denom=expand_d(psd,y.shape[1])
        lr=.002*min(1.,step/20)*(.1+.9*.5*(1+math.cos(math.pi*max(0,step-512)/512)))
        opt.param_groups[0]['lr']=lr
        args=y,p,s,denom,mask
        opt.zero_grad(set_to_none=True)
        o=model(*args)
        if step==1:
            assert torch.equal(o,p)
            tests.append(check(model,*args))
        loss=criterion(o,x,s,denom,mask,arm=='JW')
        assert torch.isfinite(loss)
        loss.backward()
        clip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        logs.append(dict(step=step,lr=lr,loss=loss.item(),base=criterion(p,x,s,denom,mask,False).item(),
            nm=criterion(o.detach(),x,s,denom,mask,False).item(),grad=clip,indices=sha_bytes(idx.numpy()),batch=sha_bytes(y.numpy())))
        if step%64==0:print(step,round(time.monotonic()-t0,1),round(float(np.mean([r['nm'] for r in logs[-64:]])),5),flush=True)
        if step in [512,1024]:
            out_file=d/f'weights_{step:04d}.pt'
            assert not out_file.exists()
            state=dict(arm=arm,model=model.state_dict(),optimizer=opt.state_dict(),step=step,seen=step*16,
               seed=seed,order_seed=273115,order=order,shards=shards,teacher=TEACHER,rng=torch.get_rng_state())
            torch.save(state,out_file)
            reload=torch.load(out_file,weights_only=True,map_location='cpu')
            h=Calibrator(arm).eval()
            h.load_state_dict(reload['model'])
            assert train.weight_hash(model)==train.weight_hash(h)
            opt2=torch.optim.AdamW(h.parameters())
            opt2.load_state_dict(reload['optimizer'])
            for v in opt2.state.values():
                assert v['step']==step and all(bool(torch.isfinite(z).all()) for z in v.values())
            assert torch.allclose(h(*args),model(*args),rtol=1e-6,atol=1e-6)
            tests.append(check(h,*args))
            ckpts.append(dict(file=out_file.name,step=step,sha=sha(out_file),weight_digest=train.weight_hash(h)))
            tab(d/'training.csv',logs)
    write_ok(d,source=save_source('calibrator.py','fit_residual.py'),teacher=TEACHER,arm=arm,init=initial,
         parameters=npar,tests=tests,seed=seed,order_seed=273115,train_split=273101,shards=shards,updates=1024,
         order_sha=sha_bytes(order.numpy()),checkpoints=ckpts,teacher_updates=0,wall=time.monotonic()-t0)
if __name__=='__main__':main(sys.argv[1])
