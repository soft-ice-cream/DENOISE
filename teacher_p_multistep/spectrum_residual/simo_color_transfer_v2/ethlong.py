"""Apply frozen estimators to complete SIMO records at native rate, score held-out impacts."""
from ethcheck import *
from orientation import core
from collections import defaultdict
methods=['raw','U','BS','CE4','Wiener','Wjoint','WU','WB','WU_flat','GB','GU','GW']

def inference(net,bs,y,s,d):
    n=y.shape[1]
    offsets=np.rint(np.linspace(0,n-N,1+math.ceil((n-N)/1024))).astype(int)
    win=np.hanning(2050)[1:-1]
    Y=np.vstack([y[:,j:j+N] for j in offsets]);S=np.tile(s,len(offsets))
    ids=[np.arange(i*6,(i+1)*6) for i in range(len(offsets))]
    def flat(z,p,b,a,sh,ids,pre,call,bs0,f):
        return dict(core(z,p,b,a,sh,ids,pre,call,bs0,f),WU_flat=groups(z,p,a,np.ones_like(sh),ids))
    z,nfe=predict(net,bs,Y,S,d,ids,scale=.03,keep=methods,extra=flat)
    if np.array_equal(d,np.ones_like(d)):
        assert np.array_equal(z['GU'],z['GB'])
        for h in ('BS','CE4'):assert np.array_equal(z['U'],z[h])
        assert np.array_equal(z['WU'],z['WU_flat']) and np.array_equal(z['WU'],z['WB'])
    div=np.zeros(n)
    for j in offsets:div[j:j+N]+=win
    assert np.all(div>0)
    ans={}
    for m,u in z.items():
        v=np.zeros_like(y,dtype=float)
        for j,I in zip(offsets,ids,strict=True):v[:,j:j+N]+=win*u[I]
        ans[m]=v/div
    assert np.allclose(ans['raw'],y,rtol=2e-12,atol=2e-12)
    ans['raw']=y
    return ans,nfe,offsets.tolist()

def score(work):
    info,F,idx,f,z,refs,base,x,y=work
    ret=[];hits=[]
    def energy(a):return np.linalg.norm(a)**2
    for arm,w in z.items():
        H=(np.fft.rfft(w,n=M)[:,idx]/F).T
        est=stable(H[:,:,None],f)
        for label,B,R in refs:
            stats,links=comparison(R,est,base,.50)
            ret.append(dict(**info,arm=arm,ref=label,**stats,frf=np.linalg.norm(H-B)/np.linalg.norm(B),
             wave=10*np.log10(energy(y-x)/energy(w-x)),relative=energy(w-x)/energy(x),digest=sha_bytes(w)))
            for i,j in links.items():
                hits.append(dict(**info,ref=label,arm=arm,i=i,j=j,goal=R[i]['f'],est=est[j]['f'],
                       mac=mac(R[i]['shape'],est[j]['shape']),damping=100*abs(R[i]['z']-est[j]['z'])))
    return ret,hits
def run(tag):
    d=data/tag;num=int(tag[1:])
    basecheck=verify(data/'ethcheck')
    assert basecheck['inputs']==control() and basecheck['code']==code('ethcheck.py','ETH.md')
    net,bs=models()
    records=[];details=[];basevalues=[];log=[];bill=0
    for p,x,F,bins,f,same,other in panel(num):
        R=stable(other[:,:,None],f);T=stable(same[:,:,None],f)
        info,_=comparison(R,T,T,.50)
        basevalues.append(dict(**p,**info,frf=np.linalg.norm(same-other)/np.linalg.norm(other),x=sha_bytes(x),forcing=sha_bytes(F)))
        refs=[('other',other,R),('same',same,T)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for db in (0,5):
                jobs=[]
                e=np.random.default_rng([274201,p['test'],p['strike'],db]).standard_normal(x.shape)
                for spec,ds in zip('WDL',train.shapes()):
                    y,s,dwin,trace=design(x,ds,bins,e,db)
                    w,cost,offsets=inference(net,bs,y,s,dwin)
                    bill+=cost
                    q=dict(**p,db=db,spectrum=spec)
                    log.append(dict(**q,**trace,s_min=s.min(),s_max=s.max(),segments=len(offsets),starts='|'.join(map(str,offsets))))
                    jobs.append(pool.submit(score,(q,F,bins,f,w,refs,T,x,y)))
                for result in jobs:
                    a,b=result.result()
                    records+=a;details+=b
                print(p['case'],db,len(records),bill,flush=True)
        tab(d/'trials.csv',records);tab(d/'hits.csv',details);tab(d/'unperturbed.csv',basevalues);tab(d/'exposure.csv',log)
    assert len(records)==len(basevalues)*6*len(methods)*2
    assert all(np.isfinite([r['wave'],r['frf'],r['relative']]).all() for r in records)
    verify_net(net)
    write_ok(d,inputs=sha(data/'ethcheck/OK.json'),nfe=bill,updates=0,teacher=TEACHER,bs=bsh,seed=274201,
        records=len(records),code=code('ethcheck.py','ETH.md','ethlong.py','orientation.py','ORIENTATION.md','GB_CONFIRM.md'))
if __name__=='__main__':run(sys.argv[1])