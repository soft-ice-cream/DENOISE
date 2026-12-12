"""Original DSM model plus the sole experimental structure variable."""
import sys,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
import train_score as core
from train_multiscale_replay import save_npz
SOURCE_SHA='333d7239bdd1926786f5f6adc18a7a9ae8184674e55a692087c45807656cf421'
HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_hash(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value);h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()
def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(array_hash(value.detach().cpu().numpy()).encode())
    return h.hexdigest()
def finite_state(state):
    if torch.is_tensor(state):return bool(torch.isfinite(state).all())
    if isinstance(state,dict):return all(finite_state(v) for v in state.values())
    if isinstance(state,(tuple,list)):return all(finite_state(v) for v in state)
    return True
def same_state(a,b):
    if torch.is_tensor(a):return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b

def per_sample_conv(u_pre,kernel):
    """Each record has its own 5-tap time-shared kernel; no cross-record mixing."""
    if u_pre.ndim!=3 or u_pre.shape[1]!=1 or kernel.shape!=(len(u_pre),5):raise ValueError('Expected [B,1,N], [B,5]')
    return torch.nn.functional.conv1d(u_pre.transpose(0,1),kernel[:,None,:],padding=2,groups=len(u_pre)).transpose(0,1)

class InputBypassScore(core.PreconditionedScore):
    def __init__(self,c,sd):
        super().__init__(c,sd)
        self.input_bypass=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,5))
        nn.init.zeros_(self.input_bypass[-1].weight);nn.init.zeros_(self.input_bypass[-1].bias)
    def kernels(self,sigma):return self.input_bypass((sigma.float().log()/4)[:,None])
    def raw(self,u,sigma):
        original=super().raw(u,sigma)  # Original backbone preconditions exactly once.
        a=sigma.float().square()+self.sigma_data**2
        bypass=per_sample_conv(u.float()/a.sqrt()[:,None,None],self.kernels(sigma))
        return original+bypass  # Add to F, not D/q/s. Inherit the unchanged EDM conversion.

def read_source(c):
    path=Path(c['source']['path'])
    assert sha(path)==SOURCE_SHA==c['source']['sha256']
    source=torch.load(path,map_location='cpu',weights_only=False)
    assert source['step']==20000
    for key in ('data','model','noise'):assert source['config'][key]==c[key]
    assert source['meta']==c['meta'] and finite_state(source['ema'])
    assert state_hash(source['ema'])==c['source']['ema_state_sha256']
    return source

def build_model(c,source,device):
    # Isolate all parameter initialization from saved training/global RNG streams.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(c['initialization_seed'])
        model=core.PreconditionedScore(c,c['meta']['sigma_data']) if c['variant']=='baseline' else InputBypassScore(c,c['meta']['sigma_data'])
        if c['variant']=='baseline':model.load_state_dict(source['ema'],strict=True)
        else:
            result=model.load_state_dict(source['ema'],strict=False)
            assert set(result.missing_keys)=={'input_bypass.0.weight','input_bypass.0.bias','input_bypass.2.weight','input_bypass.2.bias'} and not result.unexpected_keys
            # Reset only the new MLP with its explicit initialization seed.
            torch.manual_seed(c['bypass_initialization_seed'])
            model.input_bypass[0].reset_parameters()
            nn.init.zeros_(model.input_bypass[2].weight);nn.init.zeros_(model.input_bypass[2].bias)
    model.requires_grad_(True)
    assert all(p.requires_grad for p in model.parameters())
    return model.to(device)

class TrainingStreams:
    """Three saved independent streams; original stratified sigma sampler unchanged."""
    def __init__(self,c):
        self.c=c;self.clean=np.random.default_rng(c['streams']['clean']);self.epsilon=np.random.default_rng(c['streams']['epsilon'])
        self.sigma_state=torch.Generator().manual_seed(c['streams']['sigma']).get_state();self.updates=0
    def draw(self):
        x=core.draw_clean(self.c,self.c['meta'],'train',self.clean,64)
        epsilon=self.epsilon.standard_normal(x.shape).astype(np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.sigma_state)
            sigma=core.sample_sigmas(self.c,64,torch.device('cpu'))
            self.sigma_state=torch.get_rng_state()
        u=x+sigma.numpy()[:,None]*epsilon
        if not all(np.isfinite(a).all() for a in (x,epsilon,u)) or not bool(torch.isfinite(sigma).all()):raise FloatingPointError('Invalid training data')
        assert float(sigma.min())>=self.c['noise']['min']-1e-8 and float(sigma.max())<=self.c['noise']['max']+1e-5
        self.updates+=1
        return {'x':torch.from_numpy(x)[:,None,:],'epsilon':torch.from_numpy(epsilon)[:,None,:],
            'sigma':sigma,'u':torch.from_numpy(u)[:,None,:],
            'input_hash':array_hash(x,epsilon,sigma.numpy(),u)}
    def state_dict(self):return {'clean':copy.deepcopy(self.clean.bit_generator.state),'epsilon':copy.deepcopy(self.epsilon.bit_generator.state),'sigma':self.sigma_state.clone(),'updates':self.updates}
    def load_state_dict(self,s):
        self.clean.bit_generator.state=copy.deepcopy(s['clean']);self.epsilon.bit_generator.state=copy.deepcopy(s['epsilon'])
        self.sigma_state=s['sigma'].clone();self.updates=s['updates']

def learning_rate(step,c):return c['train']['lr']*min(1.,step/c['train']['warmup'])

def backend_settings():
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required; no CPU fallback')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return {'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'precision':'FP32 without autocast',
        'cuda_matmul_tf32':False,'cudnn_tf32':False,'deterministic_algorithms':False,'cudnn_benchmark':False,
        'note':'Original runnable CUDA operators; linear upsample/attention backward not guaranteed bitwise deterministic; no L-BFGS closure criterion'}
