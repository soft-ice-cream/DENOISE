"""Continuous local modal probability law. No Oracle imports or supervision."""
from common import *

class Law:
    version='continuous_modal_local_v1'
    def __init__(self,c):
        self.c=c;self.scale=c['meta']['scale'];self.pars=read(c['data']['parameters_path'])['train']['components']
        self.f0=np.zeros((16,6));self.z0=self.f0.copy();self.b0=self.f0.copy();self.m=np.array([p['mode_count'] for p in self.pars])
        self.r0=np.array([p['residual_std_raw'] for p in self.pars])
        for k,p in enumerate(self.pars):
            n=self.m[k];self.f0[k,:n]=p['natural_frequencies_hz'];self.z0[k,:n]=p['damping_ratios'];self.b0[k,:n]=p['quadrature_std_raw']
    def theta(self,rng,count,ids=None):
        ids=rng.integers(0,16,count) if ids is None else np.asarray(ids,dtype=np.int64)
        # Each active latent independent Uniform[-1,1]. Unused padded draws have no physical effect.
        z=rng.uniform(-1,1,(count,19));f=np.zeros((count,6));zeta=f.copy();b=f.copy();mask=np.arange(6)[None,:]<self.m[ids,None]
        f[:,0]=self.f0[ids,0]*1.05**z[:,0]
        for i in range(1,6):f[:,i]=f[:,i-1]+(self.f0[ids,i]-self.f0[ids,i-1])*1.10**z[:,i]
        f=np.where(mask,f,0);zeta=np.where(mask,self.z0[ids]*1.25**z[:,6:12],0);b=np.where(mask,self.b0[ids]*1.25**z[:,12:18],0)
        rho=self.r0[ids]*1.10**z[:,18]
        assert np.all(f[mask]>0) and np.all(f[mask]<.45*512) and np.all((zeta[mask]>0)&(zeta[mask]<1)) and np.all(b[mask]>0) and np.all(rho>0)
        for j in range(1,6):assert np.all((f[:,j]-f[:,j-1])[mask[:,j]]>0)
        return {'anchor_template_id':ids,'z':z,'f':f,'zeta':zeta,'b':b,'rho':rho,'mode_count':self.m[ids]}
    def H(self,theta):
        f,z,b=theta['f'],theta['zeta'],theta['b'];t=np.arange(256)[None,:,None]/512
        omega=2*np.pi*f[:,None,:];env=b[:,None,:]*np.exp(-z[:,None,:]*omega*t)/self.scale
        phase=omega*np.sqrt(1-z[:,None,:]**2)*t
        h=np.empty((len(f),256,12));h[:,:,0::2]=env*np.cos(phase);h[:,:,1::2]=env*np.sin(phase)
        return h
    def draw(self,theta,coef_rng,background_rng):
        a=coef_rng.standard_normal((len(theta['f']),12));r=background_rng.standard_normal((len(a),256))
        h=self.H(theta);x=np.einsum('bnp,bp->bn',h,a)+theta['rho'][:,None]/self.scale*r
        assert np.isfinite(x).all()
        return x.astype(np.float32),a
    def covariance(self,theta):
        h=self.H(theta);return h@h.transpose(0,2,1)+(theta['rho']/self.scale)[:,None,None]**2*np.eye(256)[None]
    def support(self):
        rows=[]
        for k,p in enumerate(self.pars):
            n=self.m[k];f=self.f0[k,:n];hi=f[0]*1.05+np.diff(f).sum()*1.10
            assert hi<.45*512 and np.max(self.z0[k])*1.25<1
            rows.append({'template':p['name'],'max_frequency_upper_bound':float(hi),'first_frequency_lower_bound':float(f[0]/1.05),
                         'maximum_damping_bound':float(np.max(self.z0[k])*1.25),'mode_count':int(n)})
        return rows

class Streams:
    def __init__(self,c):
        self.c=c;self.law=Law(c);self.rng={k:np.random.default_rng(c['seeds']['train_'+k]) for k in ['theta','coefficient','background','epsilon']}
        self.sigma_state=torch.Generator().manual_seed(c['seeds']['train_sigma']).get_state();self.updates=0
    def state_dict(self):return {'rng':{k:copy.deepcopy(v.bit_generator.state) for k,v in self.rng.items()},'sigma':self.sigma_state.clone(),'updates':self.updates,'law':self.law.version}
    def load_state_dict(self,s):
        assert s['law']==self.law.version
        for k,v in s['rng'].items():self.rng[k].bit_generator.state=copy.deepcopy(v)
        self.sigma_state=s['sigma'].clone();self.updates=s['updates']
    def draw(self):
        theta=self.law.theta(self.rng['theta'],64);x,a=self.law.draw(theta,self.rng['coefficient'],self.rng['background']);eps=self.rng['epsilon'].standard_normal((64,256)).astype(np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.sigma_state);old=core.sample_sigmas(self.c,32,torch.device('cpu'))
            v=(torch.arange(32,dtype=torch.float32)+torch.rand(32))/32;low=(math.log(.0015)+v*math.log(20)).exp()
            sig=torch.cat((old,low));origin=torch.cat((torch.zeros(32,dtype=torch.int64),torch.ones(32,dtype=torch.int64)))
            ix=torch.randperm(64);sig=sig[ix];origin=origin[ix];self.sigma_state=torch.get_rng_state()
        u=x+sig.numpy()[:,None]*eps;self.updates+=1
        return {'x':torch.from_numpy(x)[:,None],'epsilon':torch.from_numpy(eps)[:,None],'u':torch.from_numpy(u)[:,None],'sigma':sig,
                'theta':theta,'coefficients':a,'component_counts':np.bincount(theta['anchor_template_id'],minlength=16).tolist(),
                'input_hash':array_hash(x,eps,sig.numpy(),u),'theta_hash':array_hash(theta['z'],theta['f'],theta['rho']),
                'source_counts':np.bincount(origin.numpy(),minlength=2).tolist(),'below_domain':int((sig<.003).sum())}

def fixed_dataset(c,split):
    law=Law(c);seeds=c['seeds'][split];ids=np.repeat(np.arange(16),16)
    theta=law.theta(np.random.default_rng(seeds['theta']),256,ids)
    expanded={k:np.repeat(v,8,axis=0) for k,v in theta.items()}
    x,a=law.draw(expanded,np.random.default_rng(seeds['coefficient']),np.random.default_rng(seeds['background']))
    epsilon=np.random.default_rng(seeds['epsilon']).standard_normal(x.shape).astype(np.float32)
    return {**theta,'x':x,'epsilon':epsilon,'coefficients':a,'sample_template_id':np.repeat(ids,8),'theta_group_index':np.repeat(np.arange(256),8),
            'theta_group_id':np.array([split+':theta:'+str(j) for j in range(256)]),
            'sample_id':np.array([split+f':{j:04d}:'+array_hash(x[j])[:16] for j in range(2048)]),'scale':np.array(c['meta']['scale'])}
