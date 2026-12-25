"""Paired numerical identification control. Frozen network and historical identifier untouched."""
from field import *
import ippt_plscf as pl
from pathlib import Path
from collections import Counter
import inspect,platform
newseeds=[276101,276102,276201]
armnames=['raw','Wjoint','MU','M','Norm']
modes=('legacy','ties')
tests=('base','binary','decimal','probe')
def choose(run,method):
    if method=='legacy':
        f=np.median([v.imag for v,n in run])
        return min(run,key=lambda e:abs(e[0].imag-f))
    ordered=sorted(z.imag for z,_ in run)
    k=len(run)
    l=ordered[(k-1)//2];h=ordered[k//2]
    return next(q for q in run if q[0].imag in (l,h))
def readout(H):
    H=H.transpose(2,1,0)
    prev=[];idx=[];runs=[]
    for order in range(16,65,4):
        ps=pl.poles(H,FREQ,order//H.shape[-1])
        q=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in ps]
        mat=pl.pair(q,prev,4,True)
        ix=[]
        for i,a in enumerate(q):
            if i in mat:j=idx[mat[i]]
            else:j=len(runs);runs.append([])
            runs[j].append((ps[i],order))
            ix.append(j)
        prev,idx=q,ix
    seq=sorted([r for r in runs if len(r)>=3],key=lambda u:-len(u))
    chain=tuple(tuple(x[1] for x in r) for r in seq)
    results={}
    for mode in modes:
        chosen=[];raw=[];seqid=[]
        for j,r in enumerate(seq):
            v,n=choose(r,mode)
            raw.append(n)
            if all(abs(v.imag-q[0].imag)>8*np.pi for q in chosen):
                chosen.append((v,len(r),n));seqid.append(j)
        fit=pl.residues(H,FREQ,np.array([q[0] for q in chosen]))
        ms=sorted([dict(m,orders=a,order=b) for m,(_,a,b) in zip(fit,chosen,strict=True)],key=lambda p:p['f'])
        results[mode]=(ms,chain,tuple(raw),tuple(seqid),tuple((m['orders'],m['order']) for m in ms))
    return results
def control():
    r=[(complex(-10,1000.),16),(complex(-11,1000.1),20),(complex(-12,1000.2),24),(complex(-14,1000.3),28)]
    assert choose(r,'ties')[1]==20
    flips=0
    for gain in (1.,1.0000001,2.,.9,3.27):
        rr=[(complex(v.real,v.imag*gain),k) for v,k in r]
        flips+=int(choose(rr,'legacy')[1]!=20)
        assert choose(rr,'ties')[1]==20
    return flips
def verify_legacy(h,obj):
    other=detect(h)
    assert len(other)==len(obj)
    for x,y in zip(other,obj,strict=True):
        for k in ['order','orders','f','z','fraction','strength']:
            assert x[k]==y[k]
        np.testing.assert_array_equal(x['shape'],y['shape'])
def conf(idx,case,seed,sp,db,reg,data):
    out=[];pairs0=[];contrast=[];g={(p[0]['point'],int(p[0]['rep'])):p for p in reg}
    bins=np.arange(40,301)
    assert len(data)==12
    for i,j,h in folds:
        Href=np.stack([g[d,h][5][0] for d in points])
        ref=readout(Href);verify_legacy(Href,ref['legacy'][0])
        F=np.array([[g[d,v][2] for d in points] for v in (i,j)])[:,:,None,:]
        def col(arm):
            a=np.array([[data[g[d,v][0]['impact']][arm] for d in points] for v in (i,j)])
            return combine(np.fft.rfft(a,axis=-1)[...,bins],F)
        u,m=col('MU'),col('M')
        bank={'MU':u,'M':m,'raw':col('raw'),'Wjoint':col('Wjoint'),'Norm':dr.variants(u,m)[0]['Norm']}
        rng=np.random.default_rng([276211,idx,seed,db,h])
        noise=(rng.normal(size=u.shape)+1j*rng.normal(size=u.shape))
        noise/=norm(noise)
        for name in armnames:
            H=bank[name]
            tag=dict(case=case,seed=seed,spectrum=sp,db=db,holdout=h,method=name)
            unit={};untouched={};scores0={}
            for k,Q in zip(tests,[H,2*H,(1+1e-7)*H,H+1e-7*norm(H)*noise],strict=True):
                z=readout(Q)
                if k=='base':
                    verify_legacy(Q,z['legacy'][0]);unit=z
                    vals={}
                    for a in modes:
                        for b in modes:
                            val,_=scores(ref[a][0],z[b][0])
                            vals[a+'_'+b]=val['joint_f1']
                    contrast.append(dict(tag,**vals,digest=sha_bytes(H),
                        unequal_count=sum(a!=b for a,b in zip(z['legacy'][2],z['ties'][2],strict=True)),
                        candidates=len(z['legacy'][2]),even=sum(len(v)%2==0 for v in z['legacy'][1]),
                        different_ref=int(ref['legacy'][2]!=ref['ties'][2])))
                for a in modes:
                    pred,chain,order,sel,rep=z[a]
                    refm=ref[a][0]
                    val,link=scores(refm,pred)
                    y={t['target'] for t in link if t['passed']}
                    if k=='base':scores0[a]=val;untouched[a]=y
                    v=scores0[a];q=unit[a]
                    aligned=chain==q[1];same=order==q[2]
                    out.append(dict(tag,rule=a,transform=k,
                       measured=norm(Q-H)/norm(H),chain_changed=int(not aligned),
                       representative_changed=int(aligned and not same),
                       chosen_changed=int(sel!=q[3]),reported_order_changed=int(rep!=q[4]),
                       n_changed=int(len(pred)!=len(q[0])),decision_changed=int(untouched[a]!=y),
                       f1_changed=int(abs(val['joint_f1']-v['joint_f1'])>1e-10),
                       delta_pp=100*(val['joint_f1']-v['joint_f1']),**val))
    return out,contrast
def run_numeric(tag):
    mark=check();idx=int(tag[1:]);out=outdir/tag
    hist=outdir/f'J{idx:02d}';z=verify(hist)
    verify(outdir/'vecrepeat')
    case=ip.sf.CASES[idx];reg=ip.take(case)
    assert z['case']==case and len(reg)==12
    original={(int(v['seed']),v['impact'],v['spectrum'],int(v['db'])):v for v in rows(hist/'identity.csv')}
    separate={r['innovation'] for r in original.values()}
    net,heads=models()
    records=[];exposed=[];edits=[];bill=0
    def consume(q):
        a,b=q.result()
        records.extend(a);edits.extend(b)
    with ProcessPoolExecutor(max_workers=2) as pool:
        wait=[]
        for seed in newseeds:
            data=defaultdict(dict)
            for b,(p,x,F,bins,_,_) in enumerate(reg):
                jobs=[];known=[]
                for db in (0,5):
                    for sp in ip.specs:
                        job,_,v=ip.perturb(x,bins,9100+idx,b,sp,db,seed)
                        impact=p['impact']
                        row=dict(case=case,db=db,spectrum=sp,impact=impact,**v)
                        if seed in newseeds[:2]:
                            r=original[seed,impact,sp,db]
                            assert all(row[k]==r[k] for k in ('K','Y','innovation','diagonal'))
                        else:
                            assert v['K']==original[newseeds[0],impact,sp,db]['K']
                            assert v['innovation'] not in separate
                        known.append(row);jobs.append(job)
                preds,n=adapt(net,heads,jobs,.03);bill+=n
                for (y,K),v,row in zip(jobs,preds,known,strict=True):
                    v.update(raw=y,Wjoint=ip.joint(y,K))
                    if row['spectrum']=='W':assert np.array_equal(v['M'],v['MU'])
                    data[row['db'],row['spectrum']][row['impact']]=v
                    for arm in ('raw','Wjoint','MU','M'):
                        row[arm]=sha_bytes(v[arm])
                        row['same_'+arm]=int(row[arm]==original[seed,row['impact'],row['spectrum'],row['db']][arm]) if seed!=newseeds[-1] else None
                    exposed.append(row)
            for (db,sp),waves in data.items():
                wait.append(pool.submit(conf,idx,case,seed,sp,db,reg,waves))
                if len(wait)>3:consume(wait.pop(0))
            print(case,seed,bill,len(records),flush=True)
        for q in wait:consume(q)
    verify_net(net)
    assert bill==6912 and len(records)==2880 and len(edits)==360 and len(exposed)==288
    for f,v in [('stress',records),('reference_switch',edits),('identity',exposed)]:tab(out/(f+'.csv'),v)
    source=code('orientation.py','heterogeneous/fixture.py','heterogeneous/marginal_noise.py',
       'heterogeneous/structure_files.py','heterogeneous/truss.py','heterogeneous/ema_ippt.py',
       'heterogeneous/ema_effects.py','../../../scripts/ippt_plscf.py','../../../scripts/ippt_audit.py',
       *('heterogeneous/spatial/'+s for s in ['DESIGN.md','directions.py','arrays.py','residue_audit.py','field.py','TIE_DESIGN.md','tie_audit.py']))
    write_ok(out,updates=0,case=case,nfe=bill,teacher=TEACHER,bs=bsh,operator=mark,source=source,
             seeds=newseeds,controls=pl.check(),example=control(),platform=platform.platform(),history=sha(hist/'OK.json'),
             count=len(records),comparisons=len(edits))

if __name__=='__main__':run_numeric(sys.argv[1])
