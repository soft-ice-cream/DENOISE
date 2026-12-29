"""B2-v2 stage-one M0 audit and Seed-0 15k training."""
import argparse,copy,hashlib,json,math,os,sys,time
import ast,re
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent.parent))
sys.path.insert(0,str(HERE.parent.parent/'sc_joint_ema'))
sys.path.insert(0,str(HERE.parent.parent/'sc_sigma_decouple_probe'))
import runtime
runtime.backend()
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE))
from model import B2v2Net
from losses import components
import synth_data
from audit import invariants
from runtime import sha,save,read
OUT=HERE/'results'; STEPS=15000; BATCH=32

def learning_rate(step,steps=STEPS):
    if step<=500:return 3e-4*step/500
    return 1e-5+.5*(3e-4-1e-5)*(1+math.cos(math.pi*(step-500)/(steps-500)))

def _generator_audit():
    import ast,re,single,qe_core
    source=(HERE/'synth_data.py').read_text(encoding='utf8'); tree=ast.parse(source)
    assert not re.search(r"\b(?:Q|T|F|QN|Mx|X|R)\b|panel|artifact|read_csv|loadtxt",source)
    assert not any(isinstance(n,(ast.For,ast.While,ast.comprehension)) for n in ast.walk(tree))
    calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
    assert calls.count('scalar')==2
    quiet=np.random.default_rng(17).normal(size=(4,4,2048))
    expected=np.stack([qe_core.estimate(quiet[:,i:i+1],(4,))['L4'][:,0,0].real for i in range(4)])
    actual=single.scalar(quiet); assert np.array_equal(actual,expected)
    return dict(source_sha256=sha(HERE/'synth_data.py'),single_sha256=sha(Path(single.__file__)),core_sha256=sha(Path(qe_core.__file__)),scalar_max_error=float(abs(actual-expected).max()),calls=sorted(set(calls)))
def _base_checks(net,test):
    c=invariants(net,*test[:2],endpoint='outZ')
    keys=('neighbor_change','single_vs_batch','off_row_gradient','relative_odd','zero_noise_max','mixed_zero_max')
    assert all(c[k]==0 for k in keys),c
    assert max(c['relative_scale'].values())<1e-4,c
    return c

def _protect_checks(net,test):
    from single import protect
    # Keep the comparison domain identical to the model's FP32 input.  Using
    # NumPy's default float64 here would report a spurious ~1e-7 residual on
    # the exact zero-noise bypass after the model output is down-cast.
    rng=np.random.default_rng(9137); y=rng.normal(size=(8,2048)).astype(np.float32); k=np.exp(rng.normal(size=(8,1025))*.6-2).astype(np.float32)
    device=next(net.parameters()).device
    def run_model(a,b):
        with torch.inference_mode():
            return net(torch.from_numpy(a).float().to(device),torch.from_numpy(b).float().to(device)).cpu().numpy()
    x=run_model(y,k)
    z=protect(y,k,x)
    odd=protect(-y,k,-x)
    scales={}
    for f in (.001,-3.7,1000.):
        q=run_model(y*f,k*f*f)
        scales[str(f)]=float(np.max(np.linalg.norm(protect(y*f,k*f*f,q)-f*z,axis=1)/np.maximum(np.linalg.norm(f*z,axis=1),1e-20)))
    zero=run_model(y,np.zeros_like(k))
    mixedk=k.copy();mixedk[::2]=0
    mixed=run_model(y,mixedk)
    altered_y=y.copy(); altered_k=k.copy(); altered_y[1:]*=-19; altered_k[1:]*=7
    altered=protect(altered_y,altered_k,run_model(altered_y,altered_k))
    one=protect(y[:1],k[:1],x[:1])
    neighbor=float(np.max(abs(altered[0]-z[0])))
    single=float(np.max(abs(one-z[:1])))
    out=dict(odd_max=float(np.max(abs(odd+z))),neighbor_change=neighbor,single_vs_batch=single,
             off_row_gradient=neighbor,zero_noise_max=float(np.max(abs(zero-y))),
             mixed_zero_max=float(np.max(abs(mixed[::2]-y[::2]))),relative_scale=scales)
    print("protect_checks",out,flush=True)
    assert max(out[k] for k in ('odd_max','neighbor_change','single_vs_batch','off_row_gradient',
                                'zero_noise_max','mixed_zero_max'))==0
    assert max(scales.values())<1e-4
    return out

def generator_audit():
    source=Path(synth_data.__file__).read_text(encoding="utf8")
    tree=ast.parse(source)
    assert not re.search(r"\b(?:Q|T|F|QN|Mx|X|R)\b|panel|templates|artifact|read_csv|loadtxt|npz",source)
    assert not any(isinstance(n,(ast.For,ast.While,ast.comprehension)) for n in ast.walk(tree))
    calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
    assert calls.count("scalar")==2
    import single,qe_core
    assert synth_data.scalar is single.scalar
    quiet=np.random.default_rng(17).normal(size=(4,8,2048))
    expected=np.stack([qe_core.estimate(quiet[:,i:i+1],(4,))["L4"][:,0,0].real for i in range(8)])
    actual=synth_data.scalar(quiet)
    assert np.array_equal(actual,expected)
    return dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),scalar_max_error=float(abs(actual-expected).max()),imports=["import math","import torch","from single import scalar"],calls=sorted(set(calls)))

def m0(seed=0,write=True):
    if not torch.cuda.is_available(): raise RuntimeError('B2-v2 M0 requires CUDA')
    torch.set_num_threads(1); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),precision='fp32',training=0)
    torch.manual_seed(seed); rng=torch.Generator(device='cuda').manual_seed(991)
    test=synth_data.batch(32,rng)
    net=B2v2Net().cuda().eval().requires_grad_(False)
    n=sum(p.numel() for p in net.parameters()); assert 190000<=n<=220000,n
    c=_base_checks(net,test); p=_protect_checks(net,test)
    # scalar identity and AST audit reuse the frozen checker.
    import single,qe_core
    gen=generator_audit()
    # The invariant checks intentionally freeze gradients. Re-enable them for
    # the required ten-step forward/backward smoke test.
    net.requires_grad_(True)
    smoke=[];opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-2);net.train(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    for step in range(10):
        y,k,t,truth=synth_data.batch(32,torch.Generator(device='cuda').manual_seed(1000+step))
        opt.zero_grad(set_to_none=True); pred=net(y,k); v=components(pred,t,k,truth); loss=v['L_wave']+.5*v['L_stft']+.05*v['L_peak_topk'];loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        vals=[float(loss),float(v['L_wave']),float(v['L_stft']),float(v['L_peak_topk']),float(g)];assert all(math.isfinite(x) for x in vals);smoke.append(vals)
    report=dict(training=0,environment=env,parameters=n,dilations=[1,4,16,64,256],receptive_field=2057,dc_floor=.20,initial=c,protect=p,generator=gen,smoke=dict(steps=10,values=smoke,step_seconds=(time.perf_counter()-start)/10,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
    net.eval();report['smoke_final']=_base_checks(net,test)
    if write:save(OUT/'m0_check.json',report)
    return report

def train(work):
    report=m0(write=True); torch.manual_seed(0); rng=torch.Generator(device='cuda').manual_seed(0)
    net=B2v2Net().cuda(); ema=copy.deepcopy(net).eval().requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-2)
    stats=[];windows=[]; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); OUT.mkdir(exist_ok=True,parents=True)
    work=Path(work).resolve();work.mkdir(parents=True,exist_ok=True)
    for step in range(1,STEPS+1):
        y,k,target,truth=synth_data.batch(BATCH,rng);net.train();opt.param_groups[0]['lr']=learning_rate(step);opt.zero_grad(set_to_none=True);pred=net(y,k);v=components(pred,target,k,truth);loss=v['L_wave']+.5*v['L_stft']+.05*v['L_peak_topk'];loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
        vals=[float(loss),float(v['L_wave']),float(v['L_stft']),float(v['L_peak_topk']),float(g)];assert all(math.isfinite(x) for x in vals);stats.append(vals)
        if step%250==0:print(step,round(time.perf_counter()-start,1),learning_rate(step),dict(loss=vals[0],wave=vals[1],stft=vals[2],topk=vals[3],grad=vals[4]),flush=True)
        if step%500==0:
            a=np.asarray(stats[-500:]).mean(0);windows.append(dict(step=step,lr=learning_rate(step),seconds=time.perf_counter()-start,loss=float(a[0]),wave=float(a[1]),stft=float(a[2]),topk=float(a[3]),grad_norm=float(a[4])));start=time.perf_counter()
        if step%5000==0:
            torch.save(dict(step=step,net={k:v.cpu() for k,v in net.state_dict().items()},ema={k:v.cpu() for k,v in ema.state_dict().items()},opt=opt.state_dict()),work/'recovery.pt');print('Recovery written',step,flush=True)
    dest=OUT/'B2-v2-s0-step15000-ema.pt';torch.save({k:v.cpu() for k,v in ema.state_dict().items()},dest); rest=B2v2Net();rest.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True),strict=True);rest=rest.cuda().eval().requires_grad_(False);final=_base_checks(rest,synth_data.batch(32,torch.Generator(device='cuda').manual_seed(991))); finalp=_protect_checks(rest,synth_data.batch(32,torch.Generator(device='cuda').manual_seed(991))); save(OUT/'train_s0.json',dict(training=1,seed=0,steps=STEPS,batch_size=32,parameters=sum(p.numel() for p in rest.parameters()),ema_decay=.999,weight_decay=.01,lr_max=3e-4,lr_min=1e-5,warmup=500,grad_clip=1.,endpoint='outZ',file=dest.name,sha256=sha(dest),windows=windows,final=final,protect=finalp,peak_MiB=torch.cuda.max_memory_allocated()/2**20));print(dest,sha(dest),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--m0-only',action='store_true');p.add_argument('--work',type=Path,default=Path(os.environ.get('TEMP','/tmp'))/'b2-v2-recovery');a=p.parse_args();m0() if a.m0_only else train(a.work)
