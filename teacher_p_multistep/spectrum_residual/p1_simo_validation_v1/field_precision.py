"""Field remeasurement. Reuses frozen raw and one-pass outputs, not prior fit results.
Shared-denominator frequencies and damping with optional row weights, adapted from
scripts/ippt_plscf.py, scripts/mandi_simo.py, scripts/eth_wholemodal.py.
"""
from simio import *
from ippt_plscf import check,residues,pair,mac
from scipy.linalg import eigvals
from scipy.signal import welch
repo=root.parents[2]
d=dest("field")
records=[];matched=[];modes=[];shapes={};weight_bank={};files={}
def get(folder,name='measurements.npz',meta='source.json',field='sha'):
    p=repo/'outputs'/folder
    m=read(p/meta);files[folder]=sha(p/name)
    assert m[field]==files[folder]
    with np.load(p/name) as data:return {k:data[k] for k in data.files},m
def poles(H,f,n,w):
    # H[freq,out,ref], real polynomial coefficients in exp(+i*w*dt)
    k,no,nr=H.shape
    dt=.5/(f[-1]+4)
    Z=np.exp(2j*np.pi*f[:,None]*dt*np.arange(n+1))
    X=np.vstack([Z.real,Z.imag])
    Q=np.linalg.qr(X,mode='reduced')[0]
    blocks=[]
    for o in range(no):
        z=(Z[:,:,None]*H[:,o,None,:]).reshape(k,-1)
        Y=np.vstack([z.real,z.imag])
        if w is not None:
            weights=np.tile(w[:,o],2)[:,None]
            Q=np.linalg.qr(X*weights,mode='reduced')[0]
            Y=Y*weights
        blocks.append(Y-Q@(Q.T@Y))
    B=np.vstack(blocks)
    # Enforce A_n=I. Eigenvalues of the block companion matrix.
    a=np.linalg.lstsq(B[:,:-nr],-B[:,-nr:],rcond=1e-11)[0]
    c=np.eye(n*nr,k=nr)
    c[-nr:]=-a.reshape(n,nr,nr).transpose(1,0,2).reshape(nr,-1)
    v=eigvals(c)
    p=np.log(v[(v.imag>0)&(abs(v)<1)])/dt
    fd=p.imag/(2*np.pi)
    ok=(fd>=f[0])&(fd<=f[-1])&(-p.real/abs(p)<.12)
    return p[ok][np.argsort(fd[ok])]
def stable(H,f,name,w=None):
    big=name=="IPPT"
    runs=[];prev=[];idx=[]
    for n in (range(16,65,4) if big else range(8,41,2)):
        pp=poles(H,f,n,w)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,4 if big else .25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=(sorted(run,key=lambda q:(q[0].imag,q[1]))[(len(run)-1)//2] if name=='ETH' else min(run,key=lambda a:abs(a[0].imag-ff)))
        if all(abs(v.imag-q[0].imag)>(8 if big else .5)*np.pi for q in cand):cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])

def assess(name,tag,f,F,Y,y,pre=None,rate=None,seconds=None,h1_contract=False):
    # First index is always held out. Y[1:] are independent of the held-out strike, not independent structures.
    assert F.ndim==2 and Y.ndim==3 and Y.shape[0]==len(F) and Y.shape[1]>=2 and np.all(abs(F)>0)
    h1=(np.sum(Y[1:]*F[1:,None,:].conj(),axis=0)/np.sum(abs(F[1:])**2,axis=0)).T
    if h1_contract:
        h1=(np.einsum('icf,if->cf',Y[1:],F[1:].conj())/np.sum(abs(F[1:])**2,axis=0)).T
    ref=stable(h1[:,:,None],f,name)
    tol=8 if name=='IPPT' else .50
    def record(key,items):
        for i,r in enumerate(items):
            k=key+'_'+str(i)
            modes.append(dict(uid=k,**{a:v for a,v in r.items() if a!='shape'}));shapes[k]=r['shape']
    key=name+tag
    record(key+'_H1',ref)
    wf=np.broadcast_to(abs(F[0])[:,None],h1.shape).copy()
    weights=dict(flat=None,force=wf)
    if pre is not None:
        assert pre.shape[0]==h1.shape[1]
        hz,ps=welch(pre,fs=rate,nperseg=len(pre[0])//4,detrend='constant')
        spec=np.stack([np.interp(f,hz,p) for p in ps],axis=1)
        weights['pre']=wf/np.sqrt(np.maximum(spec,spec.max()*1.e-12))
        weight_bank[key+'_PSD']=spec
    weight_bank[key+'_freq']=f;weight_bank[key+'_force']=abs(F[0])
    for rule,w in weights.items():
        if w is not None:w=w/np.sqrt(np.mean(w*w))
        for method,arr in [('raw',Y[0]),('Full1' if name=='ETH' else 'P1',y)]:
            H=(arr/F[0]).T
            obj=stable(H[:,:,None],f,name,w)
            record(key+'_'+rule+'_'+method,obj)
            links=pair(ref,obj,tol)
            c=0
            for i,r in enumerate(ref):
                o=obj[links[i]] if i in links else None
                v=mac(r['shape'],o['shape']) if o else None
                if o and v>=.80:c+=1
                matched.append(dict(site=name,trial=tag,rule=rule,method=method,ref=i,fref=r['f'],zref=r['z'],mode=links.get(i),
                    df=abs(o['f']-r['f']) if o else None,dzpp=100*abs(o['z']-r['z']) if o else None,mac=v))
            records.append(dict(site=name,trial=tag,method=method,rule=rule,channels=H.shape[1],ref_hits=len(F)-1,
                seconds=seconds,lines=len(f),tol=tol,nref=len(ref),reported=len(obj),matched=len(links),mac80=c,
                extras=len(obj)-len(links),frf=float(np.linalg.norm(H-h1)/np.linalg.norm(h1))))
    print('SIMO',name,tag,H.shape,len(ref),flush=True)
def mask(f,F,hi):
    b=(f>=2)&(f<=hi)
    return b&(abs(F)>=.1*abs(F[:,b]).max(axis=1,keepdims=True)).all(0)
def run():
    ip,m=get('ippt/predict','lab.npz','manifest.json','hash')
    def fft(k):return np.fft.rfft(ip[k].reshape(3,4,21,-1))[:,:,:,40:301]
    F=fft('force');Y=fft('raw');U=fft('P1')
    b=(abs(F)/abs(F).max(axis=-1,keepdims=True)).min(axis=(0,1,2))>=.1
    for loc in range(4):
        for j,s in enumerate((slice(0,12),slice(12,21))):
            A=F[:,loc,s]
            assert np.allclose(A,A[:,0:1,:],rtol=1e-10,atol=1e-10)
            for i in range(3):
                ix=[i]+[r for r in range(3) if r!=i]
                assess('IPPT',f'e{loc+1}g{j+1}h{i+1}',np.arange(160,1201,4)[b],A[ix,0][:,b],
                    Y[ix,loc,s][:,:,b],U[i,loc,s][:,b],seconds=.25)
    md,m=get('mandi/pilot')
    f=np.fft.rfftfreq(2048,1/512)
    for group,state in enumerate(['D3','D1']):
        s=slice(3*group,3*group+3)
        F,Y,U=[np.fft.rfft(md[k][s]) for k in ['force','raw','P1']]
        b=mask(f,F,80)
        for i in range(3):
            ix=[i]+[r for r in range(3) if r!=i]
            assess('MANDI',state+'h'+str(i+1),f[b],F[ix][:,b],Y[ix][:,:,b],U[i][:,b],md['pre'][s][i],500,4.)
    eth,m=get('eth_frame/whole')
    for test,i in m['cases']:
        order=eth['order'+str(test)]
        assert order[0]==i
        keys=[f'{test}_{v}' for v in order]
        f=np.fft.rfftfreq(10000,.01)
        def fft0(key):return np.fft.rfft(eth[key],n=10000)
        F,Y=[np.stack([fft0(n+k) for k in keys]) for n in ['F','Y']]
        b=mask(f,F,40)
        assess('ETH',keys[0],f[b],F[:,b],Y[:,:,b],fft0('Full1'+keys[0])[:,b],eth['bg'+keys[0]],100,
              eth['Y'+keys[0]].shape[-1]/100)

def summary():
    tab(d/'trials.csv',records);tab(d/'matched.csv',matched);tab(d/'modes.csv',modes)
    np.savez_compressed(d/'shapes.npz',**shapes);np.savez_compressed(d/'weights.npz',**weight_bank)
    summary=[]
    for site,rule in sorted(set((r['site'],r['rule']) for r in records)):
        a=[r for r in records if r['site']==site and r['rule']==rule]
        m=[r for r in matched if r['site']==site and r['rule']==rule and r['mac'] is not None]
        both={(r['trial'],r['ref']) for r in m if r['method']=='raw'}&{(r['trial'],r['ref']) for r in m if r['method']!='raw'}
        for method in sorted(set(r['method'] for r in a)):
            u=[r for r in a if r['method']==method];t=[r for r in m if r['method']==method and (r['trial'],r['ref']) in both]
            z={k:sum(r[k] for r in u) for k in ('nref','reported','matched','mac80','extras')}
            info={k:np.mean([r[k] for r in t]) if t else None for k in ('df','dzpp','mac')}
            summary.append(dict(site=site,rule=rule,method=method,trials=len(u),**z,shared=len(t),
                f1=2*z['matched']/(z['nref']+z['reported']),shape_f1=2*z['mac80']/(z['nref']+z['reported']),
                frf=np.mean([r['frf'] for r in u]),**info))
    tab(d/'summary.csv',summary)
    save(d/'brief.json',summary)
    write_ok(d,checks=check(),nfe=0,updates=0,measurements=files,program=sha(root/'field.py'),
        identifier=sha(repo/'scripts/ippt_plscf.py'))
if __name__=='__main__':run();summary()
