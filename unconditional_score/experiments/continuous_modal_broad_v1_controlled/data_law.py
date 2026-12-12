"""Only clean data generation and independent random streams; no score Oracle."""
from common import *
LocalLaw=load_class(LOCAL/'data_continuous.py','Law',{'np':np,'read':read})
PROB=np.array([.1875,.375,.1875,.125,.0625,.0625])

class GlobalLaw(LocalLaw):
    def __init__(self,c):self.scale=c['meta']['scale'];self.attempts=0;self.rejections=0;self.branch_counts=np.zeros(2,dtype=np.int64)
    def theta(self,rng,count):
        m=rng.choice(np.arange(1,7),count,p=PROB);f=np.zeros((count,6));z=f.copy();b=f.copy();rho=np.empty(count)
        branch=np.zeros(count,dtype=np.int64);anchor=np.zeros(count,dtype=np.int64);attempts=np.zeros(count,dtype=np.int64)
        for i,n in enumerate(m):
            near=bool(n>=2 and rng.random()<.25);branch[i]=int(near);self.branch_counts[int(near)]+=1
            for attempt in range(1,10001):
                if near:
                    low=rng.uniform(10,220);gap=rng.uniform(1,4);freq=np.sort(np.r_[low,low+gap,rng.uniform(10,220,n-2)])
                else:freq=np.sort(rng.uniform(10,220,n))
                self.attempts+=1
                if freq[-1]<=220 and np.all(np.diff(freq)>=1):break
                self.rejections+=1
            else:raise RuntimeError('Global frequency rejection exceeded10000 attempts; law unchanged')
            attempts[i]=attempt;f[i,:n]=freq;z[i,:n]=np.exp(rng.uniform(np.log(.001),np.log(.05),n))
            amp=float(np.exp(rng.uniform(np.log(.6),np.log(1.5))));a=int(rng.integers(n));anchor[i]=a
            relative=np.ones(n);mask=np.arange(n)!=a;relative[mask]=np.exp(rng.uniform(np.log(.015),0,int(mask.sum())))
            b[i,:n]=amp*relative;rho[i]=np.exp(rng.uniform(np.log(.015),np.log(.10)))
        return {'anchor_template_id':np.full(count,-1,dtype=np.int64),'f':f,'zeta':z,'b':b,'rho':rho,'mode_count':m,
                'near_pair_branch':branch,'amplitude_anchor':anchor,'frequency_attempts':attempts}

class Streams:
    def __init__(self,c,branch):
        self.c=c;self.branch=branch;self.local=LocalLaw(c);self.global_law=GlobalLaw(c);self.updates=0
        self.rng={k:np.random.default_rng(v) for k,v in c['seeds']['train'].items() if k!='sigma'}
        self.sigma_state=torch.Generator().manual_seed(c['seeds']['train']['sigma']).get_state()
    def state_dict(self):return {'branch':self.branch,'updates':self.updates,'rng':{k:copy.deepcopy(v.bit_generator.state) for k,v in self.rng.items()},
        'sigma':self.sigma_state.clone(),'global_attempts':self.global_law.attempts,'global_rejections':self.global_law.rejections,'global_branch_counts':self.global_law.branch_counts.copy()}
    def load_state_dict(self,s):
        assert s['branch']==self.branch;self.updates=s['updates'];self.sigma_state=s['sigma'].clone()
        for k,v in s['rng'].items():self.rng[k].bit_generator.state=copy.deepcopy(v)
        self.global_law.attempts=s['global_attempts'];self.global_law.rejections=s['global_rejections'];self.global_law.branch_counts=s['global_branch_counts'].copy()
    def part(self,law,prefix):
        theta=law.theta(self.rng[prefix+'_theta'],32);x,a=law.draw(theta,self.rng[prefix+'_a'],self.rng[prefix+'_r']);return theta,x
    def draw(self):
        t0,x0=self.part(self.local,'shared');t1,x1=self.part(self.local,'extra_local') if self.branch=='A' else self.part(self.global_law,'global')
        ix=self.rng['permutation'].permutation(64);x=np.concatenate([x0,x1])[ix];origin=np.r_[np.zeros(32,dtype=int),np.ones(32,dtype=int)][ix]
        epsilon=self.rng['epsilon'].standard_normal((64,256)).astype(np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.sigma_state);old=core.sample_sigmas(self.c,32,torch.device('cpu'))
            v=(torch.arange(32,dtype=torch.float32)+torch.rand(32))/32;low=(math.log(.0015)+v*math.log(20)).exp()
            sig=torch.cat((old,low));sp=torch.randperm(64);sig=sig[sp];self.sigma_state=torch.get_rng_state()
        u=x+sig.numpy()[:,None]*epsilon;self.updates+=1
        theta={k:np.concatenate([t0[k],t1[k]])[ix] for k in ['f','zeta','b','rho','mode_count','anchor_template_id']}
        return {'x':torch.from_numpy(x)[:,None],'epsilon':torch.from_numpy(epsilon)[:,None],'sigma':sig,'u':torch.from_numpy(u)[:,None],
          'component_counts':np.bincount(theta['anchor_template_id'][theta['anchor_template_id']>=0],minlength=16).tolist(),
          'shared_clean_hash':array_hash(x0),'sigma_hash':array_hash(sig.numpy()),'epsilon_hash':array_hash(epsilon),'permutation_hash':array_hash(ix),
          'input_hash':array_hash(x,epsilon,sig.numpy(),u),'origin':origin,'theta':theta,
          'global_attempts':self.global_law.attempts,'global_rejections':self.global_law.rejections,
          'global_near_count':int(self.global_law.branch_counts[1]),'global_branch_counts':self.global_law.branch_counts.tolist()}

def fixed_data(c,purpose,population):
    seeds=c['seeds'][purpose][population];law=LocalLaw(c) if population=='local' else GlobalLaw(c)
    t=law.theta(np.random.default_rng(seeds['theta']),1024);x,a=law.draw(t,np.random.default_rng(seeds['a']),np.random.default_rng(seeds['r']))
    eps=np.random.default_rng(seeds['epsilon']).standard_normal(x.shape).astype(np.float32)
    return {**t,'x':x,'epsilon':eps,'coefficients':a,'sample_id':np.array([f'{purpose}_{population}_{i:04d}_{array_hash(x[i])[:12]}' for i in range(1024)]),
            'scale':np.array(c['meta']['scale']),'frequency_attempts_total':np.array(getattr(law,'attempts',0)),
            'frequency_rejections_total':np.array(getattr(law,'rejections',0))}
