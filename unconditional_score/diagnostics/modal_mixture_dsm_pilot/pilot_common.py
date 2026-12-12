"""Explicit mixture DSM route. This module never imports an Oracle."""
import os,sys,json,math,copy,random,hashlib,uuid,time,errno,contextlib,msvcrt
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BENCH=ROOT/'diagnostics/random_modal_gaussian_mixture'
sys.path.insert(0,str(ROOT))
import train_score as core
sys.path.insert(0,str(ROOT/'diagnostics/multiscale_dsm_input_bypass'))
from components import state_hash,array_hash,same_state,finite_state,InputBypassScore

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    json.dumps(v,allow_nan=False);core.write_json(Path(p),v)
def fingerprint(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def atomic_checkpoint(path,payload):
    path=Path(path);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        torch.save(payload,tmp)
        for attempt in range(5):
            try:os.replace(tmp,path);return
            except OSError as e:
                transient=getattr(e,'winerror',None) in (5,32,33) or (getattr(e,'winerror',None) is None and e.errno in (errno.EACCES,errno.EBUSY))
                if not transient or attempt==4:raise
                time.sleep(.05*2**attempt)
    finally:
        try:tmp.unlink(missing_ok=True)
        except OSError:pass

@contextlib.contextmanager
def exclusive(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def gpu_settings():
    if not torch.cuda.is_available():raise RuntimeError('Formal training requires local CUDA GPU; no CPU fallback')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    return {'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'precision':'FP32, no autocast',
            'matmul_tf32':False,'cudnn_tf32':False,'deterministic_algorithms':False,
            'note':'Original runnable CUDA backward; not guaranteed bitwise deterministic'}

def build_model(c):
    if c['data']['kind']!='mixture':raise ValueError('This entry accepts only explicit mixture data')
    cls=InputBypassScore if c['model_options']['input_bypass'] else core.PreconditionedScore
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(c['seeds']['initialization']);net=cls(c,c['meta']['sigma_data'])
    return net

class MixtureStreams:
    """Online component, coefficient, background, epsilon and independent sigma RNGs."""
    def __init__(self,c):
        if c['data']['kind']!='mixture':raise ValueError('No implicit fallback for unknown data kind')
        self.c=c
        if sha(c['data']['components_path'])!=c['data']['components_sha256']:raise ValueError('Frozen mixture changed')
        with np.load(c['data']['components_path']) as z:
            self.H=z['train_H'].copy();self.pi=z['train_weights'].copy()
        meta=read(c['data']['parameters_path'])['train']['components']
        self.residual=np.array([p['residual_std_raw']/c['meta']['scale'] for p in meta])
        self.clean=np.random.default_rng(c['seeds']['train_clean']);self.epsilon=np.random.default_rng(c['seeds']['train_epsilon'])
        self.sigma_state=torch.Generator().manual_seed(c['seeds']['train_sigma']).get_state();self.updates=0
    def draw(self):
        k=self.clean.choice(len(self.pi),64,p=self.pi)
        a=self.clean.standard_normal((64,self.H.shape[2]));r=self.clean.standard_normal((64,256))
        x=(np.einsum('bnp,bp->bn',self.H[k],a)+self.residual[k,None]*r).astype(np.float32)
        eps=self.epsilon.standard_normal(x.shape).astype(np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.sigma_state);s=core.sample_sigmas(self.c,64,torch.device('cpu'));self.sigma_state=torch.get_rng_state()
        u=x+s.numpy()[:,None]*eps;self.updates+=1
        assert np.isfinite(u).all()
        # Latent k never leaves the generator except as aggregate coverage counts.
        return {'x':torch.from_numpy(x)[:,None],'epsilon':torch.from_numpy(eps)[:,None],
                'sigma':s,'u':torch.from_numpy(u)[:,None],
                'component_counts':np.bincount(k,minlength=16).tolist(),'input_hash':array_hash(x,eps,s.numpy(),u)}
    def state_dict(self):return {'clean':copy.deepcopy(self.clean.bit_generator.state),'epsilon':copy.deepcopy(self.epsilon.bit_generator.state),'sigma':self.sigma_state.clone(),'updates':self.updates}
    def load_state_dict(self,s):
        self.clean.bit_generator.state=copy.deepcopy(s['clean']);self.epsilon.bit_generator.state=copy.deepcopy(s['epsilon']);self.sigma_state=s['sigma'].clone();self.updates=s['updates']

def train_step(net,opt,batch,c,step):
    net.train();opt.zero_grad(set_to_none=True)
    x,eps,s,u=[batch[k].to('cuda') for k in ['x','epsilon','sigma','u']]
    with torch.no_grad():target=core.stable_target(x,eps,s,net.sigma_data)
    assert not target.requires_grad and torch.isfinite(target).all()
    lr=c['train']['lr']*min(1.,step/c['train']['warmup'])
    for group in opt.param_groups:group['lr']=lr
    loss_value=0.;f_energy=0.
    for start in [0,32]:
        f=net.raw(u[start:start+32],s[start:start+32])
        if not torch.isfinite(f).all():raise FloatingPointError('Nonfinite F')
        loss=(f-target[start:start+32]).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        (.5*loss).backward();loss_value+=.5*float(loss.detach());f_energy+=.5*float(f.detach().square().mean())
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):raise FloatingPointError('Nonfinite or missing gradient')
    norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True));opt.step()
    if not finite_state(net.state_dict()) or not finite_state(opt.state_dict()):raise FloatingPointError('Nonfinite parameters or optimizer')
    return {'step':step,'seen':step*64,'F_loss':loss_value,'F_output_RMS':math.sqrt(f_energy),'lr':lr,
            'gradient_norm_before_clip':norm,'clip_multiplier':min(1.,1/(norm+1e-6)),'clipped':norm>1,
            'sigma_histogram':np.histogram(batch['sigma'].numpy(),bins=np.array(c['eval']['original_sigmas'],dtype=np.float32))[0].tolist(),
            'component_counts':batch['component_counts']}

def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])
def make_payload(c,net,ema,opt,streams,step,best,logbeta,identity):
    return {'config':c,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'streams':streams.state_dict(),
            'step':step,'seen':step*64,'best':best,'log_beta_product':logbeta,'rng':rng_state(),'identity':identity,
            'schedule':{'kind':'warmup_constant','step':step,'lr':c['train']['lr']*min(1.,step/100)},'meta':c['meta']}
def restore(payload,c,net,ema,opt,streams,identity):
    assert payload['config']==c and payload['identity']==identity
    net.load_state_dict(payload['model'],strict=True);ema.load_state_dict(payload['ema'],strict=True);opt.load_state_dict(payload['optimizer'])
    streams.load_state_dict(payload['streams']);restore_rng(payload['rng'])
    assert payload['step']==streams.updates and payload['seen']==payload['step']*64
    assert state_hash(net.state_dict())==state_hash(payload['model']) and state_hash(ema.state_dict())==state_hash(payload['ema'])
    assert same_state(streams.state_dict(),payload['streams']) and same_state(opt.state_dict(),payload['optimizer'])
    return payload['step'],payload['best'],payload['log_beta_product']
