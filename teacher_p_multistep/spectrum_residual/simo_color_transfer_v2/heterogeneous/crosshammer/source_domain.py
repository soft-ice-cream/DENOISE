"""Training-domain check only. Never load an optimizer or train weights."""
from features_xh import *
import mechanical as mc
from types import SimpleNamespace
from scipy import signal
out=D/sys.argv[1]
m=repo/'teacher_p_multistep/spectrum_residual'
src=m/'train_v2/artifacts/fit'
fit=get(src/'OK.json')
assert fit['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
from train_v2 import prepare
assert sha(m/'train_v2/prepare.py')==fit['source']['prepare.py']
prepare.dst=Path(os.environ['RUNNER_TEMP'])/'xhclean'
prepare.dst.mkdir()
assert prepare.worker()==0
x=np.load(prepare.dst/'verified.npy',allow_pickle=False)
assert x.shape==(512,2048) and digest(x)==fit['clean']==get(m/'run01/training_manifest.json')['train_clean']
assert all(digest(xx)==p['clean'] for p,xx in zip(get(m/'run01/train_parents.json'),x,strict=True))
source=repo/'unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/'
roots=[source/'dense_modal_pilot',source/'modal_research_program/spectral_dictionary_synthesis']
inputs=[m/'train_v2/prepare.py',src/'OK.json',m/'mechanical.py',m/'train.py',m/'train_v2/fit.py',m/'run01/train_parents.json',m/'run01/training_manifest.json',repo/'teacher_p/TRAINING.md',repo/'teacher_p/manifest.json',roots[0]/'train_dense.py',roots[0]/'data.py',roots[1]/'generate.py',roots[1]/'run.py']
assert sha(m/'mechanical.py')==fit['source']['mechanical.py']
records=[]
def report(src,k,x,y,s,parents):
    for p,r in zip(parents,profile(x,y,s),strict=True):
        records.append(dict(source=src,cohort=k,parent=p,**r))
# Immutable synthetic head inputs. Recover both B and A batches, audit all 512. Only B went to the deployed heads.
from train import ROOT,shapes,color
from frozen_audit_v1 import experiment as ex
sample,amp,shape,noise=[np.random.default_rng([ROOT,30,i]) for i in range(4)]
repl=np.random.default_rng([ROOT,110])
ids=np.concatenate([sample.permutation(len(x)) for _ in range(12)]).reshape(512,12)
S=shapes()
inputs.append(src/'training.csv')
hist=list(csv.DictReader((src/'training.csv').open()))
assert len(hist)==512 and sha(src/'training.csv')==fit['files']['training.csv']
inputs.append(src/'design.csv')
assert len(list(csv.DictReader(inputs[-1].open())))==6144 and sha(inputs[-1])==fit['files']['design.csv']
for step,ind in enumerate(ids):
    s=np.exp(amp.uniform(np.log(.02),np.log(.14),12)).astype('f4')
    weights=np.vstack((np.tile(np.eye(3)[1:,:],(3,1)),shape.dirichlet(np.ones(3),6)))
    shape.shuffle(weights)
    e=noise.standard_normal((12,2048))
    da=weights@S;db=da.copy()
    loc=np.sort(repl.choice(np.flatnonzero(weights[:,0]>0),3,replace=False))
    beta=repl.uniform(.5,1.5,(3,1));db[loc]=ex.norm(ex.B[None,:]**beta)
    for key,sp in [('A',da),('B',db)]:
        y=(x[ind]+s[:,None]*color(e,sp)).astype('f4')
        assert digest(y)==hist[step][key] and digest(e)==hist[step]["eps"] and digest(s)==hist[step]["sigma"],(step,key)
    report('B_actual','actual',x[ind],y,s,ind)
# Protocol reconstructions. The white teacher's original train.npz is not distributed.
law=SimpleNamespace(local=mc.LocalLaw(None),global_law=mc.GlobalLaw({'meta':{'scale':1}}))
def draws(r,branch):
    while True:
        if branch=='highcount':
            for a in mc.make_theta(r,32,branch,law):yield a['f'],a['zeta']
        else:
            a=(law.local if branch=='local' else law.global_law).theta(r,64)
            for i,n in enumerate(a['mode_count']):yield a['f'][i,:n],a['zeta'][i,:n]
def make(seed,quotas):
    a=[];classes=[]
    for gi,num in enumerate(quotas):
        names=[('global',),('highcount',),('global','local')][gi]
        stream={}
        for nm in names:
            b=('global','local','highcount').index(nm)
            rs=[np.random.default_rng([seed,gi,b,k]) for k in range(4)]
            stream[nm]=(draws(rs[0],nm),*rs[1:])
        got=0
        for _ in range(2000000):
            if got==num:break
            branch=names[got%len(names)]
            itr,orientation,impact,gain=stream[branch]
            f,z=next(itr);n=len(f)
            if n not in [(5,6),(8,9,10),(1,2,3)][gi]:continue
            fd=f*np.sqrt(1-z*z)
            if fd.min()<10 or fd.max()>220 or (n>1 and (np.diff(np.sort(fd)).min()<=4)!=(gi!=2)):continue
            q,r=np.linalg.qr(orientation.standard_normal((n,n)));q*=np.where(np.diag(r)<0,-1.,1.)
            j=float(mc.drawJ(impact,1)[0])
            if branch!='highcount' and gain.random()<.25:j*=np.exp(gain.uniform(np.log(.125),np.log(8.)))
            val=mc.G*q[0]*q[-1]/np.sqrt(1+.2*(n-1))
            poles=2*np.pi*(-z*f+1j*fd)
            w=mc.response(dict(pole=poles,rx=val/(poles-poles.conj()),direct=val.sum()),j)
            u=(w/mc.SCALE).astype('f4')
            sd=np.float32(np.linalg.norm(u.astype(float))/np.sqrt(20480))
            if not .003<=sd<=1:continue
            a.append(u);classes.append(gi);got+=1
        assert got==num
    return np.stack(a),np.array(classes)
control=mc.check()
logs={}
for name,seed,counts in [('C_law',120263101,[192,192,96]),('P_law',120264601,[640,640,256])]:
    x,k=make(seed,counts);logs[name]=dict(seed=seed,counts=counts,hash=digest(x))
    print(name,logs[name],flush=True)
    n=len(x)
    if name=='C_law':
        g=[]
        for j in range(3):
            a=np.flatnonzero(k==j);r=np.random.default_rng([2026120321,j,0])
            g.append(np.concatenate([r.permutation(a) for _ in range(int(np.ceil(800/len(a))))])[:800].reshape(400,2))
        calls=[(i,np.random.default_rng([2026120321,j,1])) for j,i in enumerate(np.hstack(g),1)]
    else:calls=[(np.repeat(j,4),np.random.default_rng([120264603,j])) for j in range(n)]
    for i,rng in calls:
        z=x[i];rms=np.sqrt(np.mean(z.astype(float)**2,axis=1))
        db=rng.uniform(np.maximum(7,20*np.log10(rms)),np.minimum(15,20*np.log10(rms/.003)))
        s=(rms/(10**(db/20))).astype('f4')
        obs=z+s[:,None]*rng.standard_normal(z.shape,dtype='f4')
        report(name,'replayed_law',z,obs,s,i)
    assert sum(t['source']==name for t in records)==(2400 if name=='C_law' else 6144)
table(out/'training_profile.csv.gz',records)
summary=[]
for a in ['C_law','P_law','B_actual']:
    for b in [False,True]:
        rows=[e for e in records if e['source']==a and (not b or .024<=e['sd']<=.0375)]
        if not rows:continue
        for c in list(rows[0])[3:]:
            q=np.quantile([e[c] for e in rows],[.01,.1,.5,.9,.99])
            summary.append(dict(source=a,near03=int(b),n=len(rows),metric=c,**dict(zip(['p01','p10','p50','p90','p99'],q))))
table(out/'training_summary.csv',summary)
finish(out,inputs={str(p.relative_to(repo)):sha(p) for p in inputs},nfe=0,exact_clean=fit['clean'],exact_inputs=6144,batches=512,white_profiles=logs,control=control)
print('Passed white law/spectrum training source check',len(records))
