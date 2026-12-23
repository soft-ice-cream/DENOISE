"""Independent synthetic response noise on measured accelerance. One unmodified measured hammer per SIMO group."""
from whiteio import *
import field as old
from teacher_p import load_model
import torch
from ippt_plscf import pair,mac
from collections import defaultdict
D=dest('field')
STRENGTHS=[0,5,10,15,20,30]
def panels(site):
    if site=='IPPT':
        a,_=old.get('ippt/predict','lab.npz','manifest.json','hash')
        F=np.fft.rfft(a['force'].reshape(3,4,21,-1))[:,:,:,40:301]
        b=(abs(F)/abs(F).max(axis=-1,keepdims=True)).min(axis=(0,1,2))>=.1
        groups=[]
        for j in range(4):
            for g,s in enumerate((slice(0,12),slice(12,21))):
                force=F[:,j,s]
                assert np.allclose(force,force[:,0:1,:],rtol=1e-10,atol=1e-10)
                groups.append((f'e{j+1}g{g+1}',np.arange(160,1201,4)[b],force[:,0][:,b],
                    np.arange(252).reshape(3,4,21)[:,j,s],np.arange(40,301)[b]))
    else:
        a,_=old.get('mandi/pilot')
        F=np.fft.rfft(a['force']);f=np.fft.rfftfreq(2048,1/512)
        groups=[]
        for k,name in enumerate(['D3','D1']):
            s=slice(3*k,3*k+3);b=old.mask(f,F[s],80)
            groups.append((name,f[b],F[s][:,b],np.arange(72).reshape(6,12)[s],np.flatnonzero(b)))
    X=a['raw'].reshape(-1,2048).astype(float)
    assert sorted(np.concatenate([r[3].ravel() for r in groups]))==list(range(len(X)))
    return X,groups
def modes(site,h,f):return old.stable(h[:,:,None],f,site)
def prepare(site,X,groups):
    out=[]
    for group,f,F,I,idx in groups:
        Y=np.fft.rfft(X[I])[:,:,idx]
        for i in range(3):
            name=group+'h'+str(i+1)
            rest=[j for j in range(3) if j!=i]
            same=(Y[i]/F[i]).T
            other=(np.sum(Y[rest]*F[rest,None,:].conj(),axis=0)/np.sum(abs(F[rest])**2,axis=0)).T
            refs=[(label,H,modes(site,H,f)) for label,H in [('same',same),('other',other)]]
            out.append((name,f,F[i],I[i],idx,refs))
    return out
def compare(site,panels,arr,rep,db,method):
    res=[];tol=8 if site=='IPPT' else .50
    for name,f,F,I,idx,refs in panels:
        H=(np.fft.rfft(arr[I])[:,idx]/F).T
        v=modes(site,H,f)
        for label,T,R in refs:
            links=pair(R,v,tol);good=[];params=[]
            for i,j in links.items():
                val=mac(R[i]['shape'],v[j]['shape'])
                if val>=.8:good.append(i)
                params.append((int(i),float(abs(v[j]['f']-R[i]['f'])),100*float(abs(v[j]['z']-R[i]['z'])),val))
            res.append(dict(site=site,group=name,rep=rep,snr=db,arm=method,ref=label,
                n=len(R),reported=len(v),hits=len(links),extras=len(v)-len(links),joint=len(good),
                frf=np.linalg.norm(H-T)/np.linalg.norm(T),params=json.dumps(params),joint_ids='|'.join(map(str,sorted(good)))))
    return res
def summ(records):
    table=defaultdict(list)
    for r in records:table[r['site'],r['ref'],r['snr'],r['rep'],r['arm']].append(r)
    def reduce(rs):
        c={k:sum(r[k] for r in rs) for k in ['n','reported','hits','extras','joint']}
        return dict(**c,f1=2*c['hits']/(c['n']+c['reported']),joint_f1=2*c['joint']/(c['n']+c['reported']),
           frf=np.mean([r['frf'] for r in rs]))
    per=[];total=[]
    for site,ref,db in sorted({k[:3] for k in table}):
        ps=[]
        for rep in range(4):
            key=site,ref,db,rep
            r,t=[table[key+(arm,)] for arm in ['noisy','P1']]
            assert len(r)==len(t)==(24 if site=='IPPT' else 6)
            a=reduce(r);b=reduce(t)
            z={k+'_in':v for k,v in a.items()};z.update({k+'_out':v for k,v in b.items()})
            z.update(delta_joint=b['joint_f1']-a['joint_f1'],delta_freq=b['f1']-a['f1'])
            shared=[]
            for x,y in zip(r,t):
                assert x['group']==y['group']
                m,n=({i:s for i,*s in json.loads(e['params'])} for e in [x,y])
                shared.extend([m[j]+n[j] for j in sorted(set(m)&set(n))])
            z['nshared']=len(shared)
            z.update(dict(zip(['df_in','dzpp_in','mac_in','df_out','dzpp_out','mac_out'],np.mean(shared,axis=0) if shared else [None]*6)))
            ps.append(z);per.append(dict(site=site,ref=ref,snr=db,rep=rep,**z))
        total.append(dict(site=site,ref=ref,snr=db,**{k:(np.mean([t[k] for t in ps]) if all(t[k] is not None for t in ps) else None) for k in ps[0]},
           joint_positive=sum(t['delta_joint']>0 for t in ps),min_delta=min(t['delta_joint'] for t in ps),max_delta=max(t['delta_joint'] for t in ps)))
    tab(D/'streams.csv',per);tab(D/'comparison.csv',total)

def main():
    torch.set_num_threads(1)
    model=load_model('cpu')
    rec=[];log=[];bill=0
    old_manifest=read(archive/'artifacts/field/OK.json')
    assert old_manifest['program']==sha(archive/'field.py')
    for j,site in enumerate(['IPPT','MANDI']):
        X,groups=panels(site)
        panel=prepare(site,X,groups)
        for rep in range(4):
            seed=[272302,j,rep];z=np.random.default_rng(seed).standard_normal(X.shape)
            bank=dict(z=z,sd0=X.std(1),seed=seed)
            for db in STRENGTHS:
                sd=X.std(1)*10**(-db/20)
                assert np.all(sd>0)
                u=X+sd[:,None]*z
                norm=sd[:,None]/.03
                inp=(u/norm).astype('f4')
                pred=np.vstack([model.predict(inp[i:i+32],.03) for i in range(0,len(inp),32)])*norm
                assert pred.shape==u.shape and np.isfinite(pred).all()
                bill+=len(u)
                bank['P1_'+str(db)]=pred
                gain=20*np.log10(np.linalg.norm(u-X,axis=1)/np.linalg.norm(pred-X,axis=1))
                for c,v in enumerate(gain):
                    log.append(dict(site=site,rep=rep,trace=c,snr=db,sd=sd[c],
                           realized=20*np.log10(X[c].std()/(u[c]-X[c]).std()),gain=v))
                for arm,input_wave in [('noisy',u),('P1',pred)]:
                    rec.extend(compare(site,panel,input_wave,rep,db,arm))
            np.savez_compressed(D/f'{site}_{rep}.npz',**bank)
            print('SIMO measured',site,rep,bill,flush=True)
    assert bill==7776 and len(rec)==2880 and len(log)==bill
    assert all(old_manifest['measurements'][k]==v for k,v in old.files.items())
    tab(D/'trials.csv',rec);tab(D/'channels.csv',log);summ(rec)
    write_ok(D,source=sha(root/'injection.py'),field_reader=sha(archive/'field.py'),archives=old.files,
             updates=0,nfe=bill,seed=272302,protocol=sha(root/'PROTOCOL.md'))
if __name__=='__main__':
    with torch.inference_mode():main()
