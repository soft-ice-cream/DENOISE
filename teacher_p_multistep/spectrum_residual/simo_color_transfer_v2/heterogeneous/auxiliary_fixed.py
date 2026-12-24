"""Post-hoc auxiliary-seed stability conditional on ten fixed low-SNR, multi-sensor records."""
import sys
from pathlib import Path
import numpy as np
import truss as ip
from adapter import verify_net,code,sha,write_ok,tab,verify,read,rows,TEACHER,bsh,sha_bytes
from split_inference import ALPHA,noise,dot,specs,solve_split,adapt,joint
from fixture import rd,mech,models
art=Path(__file__).resolve().parent/'artifacts'
def observations():
    p=art/'V00'
    verify(p)
    parents=read(p/'parents.json')
    h={(z['id'],int(z['db']),z['spec']):z for z in rows(p/'exposure.csv')}
    t=rd.setup(*mech.acquisition()[7:9])
    bins=np.flatnonzero(t['mask']);F=t['spectrum'][bins]
    with np.load(p/'examples.npz',allow_pickle=False) as u:
        for j,index in enumerate([0,8,16,24]):
            pid=parents[index]['id'];sl=slice(*u['bounds'][j:j+2])
            for db in [0,5]:
                for spec in ['Mx','X','R']:
                    q=spec+str(db)+'_'
                    y=u[q+'raw'][sl];K=u['K_'+q+str(index)]
                    r=h[pid,db,spec]
                    assert sha_bytes(y)==r['observation'] and sha_bytes(K)==r['spectrum_hash']
                    yield ('V',pid,j,db,spec,y,K,bins,F,None)
    for j,case in enumerate(ip.sf.CASES):
        p=art/f'L{j:02d}'
        assert verify(p)['case']==case
        rec,x,F,bins,_,_=ip.take(case)[0]
        h={(z['impact'],int(z['db']),z['spectrum']):z for z in rows(p/'exposure.csv')}
        for db in [0,5]:
            for spec in ['Mx','X','R']:
                (y,K),_,meta=ip.perturb(x,bins,9100+j,0,spec,db,274921)
                pid=rec['impact'];r=h[pid,db,spec]
                assert sha_bytes(y)==r['Y'] and sha_bytes(K)==r['K']
                yield ('L',pid,j,db,spec,y,K,np.asarray(bins),np.asarray(F).reshape(-1),.03)

def run(tag):
    out=art/tag
    manifest=verify(art/'splitstats')
    assert ALPHA==.25
    r={(t['panel'],t['id'],int(t['db']),t['spectrum']):t for t in rows(art/'splitstats/coefficients_scored.csv')}
    rev=list(observations());assert len(rev)==60
    assert len({sha_bytes(j[5]) for j in rev})==len(rev)
    net,heads=models()
    bill=0;sample=[];summ=[]
    for panel,pid,j,db,spec,y,K,bins,F,level in rev:
        ref=r[panel,pid,db,spec]
        old=float(ref['coef']);fstar=float(ref['oracle_t'])
        m,w,a,best=[float(ref[t]) for t in ('base','empirical','dist2','oracle')]
        assert a>1e-12
        def risk(t):return m-(m+a-w)*t+a*t*t
        assert abs(risk(fstar)-best)<1e-12 and abs(risk(old)-float(ref['actual']))<1e-10
        def T(q):return specs(q,bins,F)
        base=275011 if panel=='V' else 275012
        z=[noise(K,np.random.default_rng([base,j,db,k])) for k in range(16)]
        assert len(set(t[1] for t in z))==16
        p=[];inflated=K*(1+ALPHA**2)
        for sign in [1,-1]:
            group=[(y+sign*ALPHA*t[0],inflated) for t in z]
            results,n=adapt(net,heads,group,level=level)
            bill+=n
            p.append([(row['M'],joint(v,inflated)) for (v,_),row in zip(group,results,strict=True)])
        C=[];D=[];H=[];M=[]
        key=dict(panel=panel,id=pid,position=j,spectrum=spec,db=db,c=len(y),original=old,seed=base)
        for k,(zn,zh) in enumerate(z):
            parts=[];a0=0.
            for sign,(u,v) in [(1,p[0][k]),(-1,p[1][k])]:
                left=T(v-u);right=T(y-sign*zn/ALPHA-u)
                a0+=dot(left,T(y-u))
                parts.append((dot(left,right),dot(left,left),left,right))
            c,d=solve_split(parts)
            az=dot(parts[1][2]-parts[0][2],T(zn))/ALPHA
            scale=max(1e-24,abs(a0),abs(az),d['denom'])
            check=abs(a0+az-d['numer'])/scale
            assert check<1e-10
            q=d['denom']
            C.append(c);D.append(q);H.append(check)
            M.append(abs(az/q) if q>0 else np.nan)
            sample.append(dict(**key,repeat=k,white=zh,uncut=d['numer']/q if q>0 else None,**d,
                input_part=a0,target_part=az,balance=check,relative_squared_frf=risk(c)))
        C=np.array(C);noise_part=a*C.var()
        rest=risk(C.mean())-best
        gap=risk(C).mean()-best
        closure=abs(gap-noise_part-rest)
        assert rest>=-1e-12 and closure<1e-11
        summ.append(dict(**key,y=sha_bytes(y),K=sha_bytes(K),mean=C.mean(),median=np.median(C),
             sd=C.std(),sample_std=C.std(ddof=1),iqr=np.ptp(np.quantile(C,[.25,.75])),
             cap0=(C==0).mean(),cap1=(C==1).mean(),fallback=sum(x==0 for x in D),
             rms_frffluctuation=np.sqrt(noise_part),curvature=a,base=m,oracle=best,
             expected=risk(C).mean(),var_part=noise_part,rest=rest,gap=gap,reconstruction=closure,
             input=old,truth_only=fstar,max_balance=max(H),median_target_num_abs_ratio=np.nanmedian(M)))
        if len(summ)%6==0:print(panel,j,len(summ),bill,flush=True)
    assert bill==sum(len(t[5])*16*16 for t in rev)
    assert len(sample)==960
    for z in sample:
        assert np.isfinite(z['relative_squared_frf']) and z['relative_squared_frf']>0.
    u={}
    for z in sample:u.setdefault((z['panel'],z['id'],z['db'],z['repeat']),set()).add(z['white'])
    assert len(u)==320 and all(len(t)==1 for t in u.values())
    table=[]
    for panel in ['V','L']:
        for a in ['all','Mx','X','R']:
            b=[z for z in summ if z['panel']==panel and (a=='all' or z['spectrum']==a)]
            def v(k):return np.array([z[k] for z in b])
            row=dict(panel=panel,group=a,n=len(b),records=len(set(t['id'] for t in b)),
                     fallback=v('fallback').sum(),min_curv=v('curvature').min(),sd_med=np.median(v('sd')),
                     sd_max=v('sd').max(),noise_frac=v('var_part').sum()/v('gap').sum(),
                     rms_med=np.median(v('rms_frffluctuation')),rms_max=v('rms_frffluctuation').max(),
                     max_changes=v('max_balance').max(),check=v('reconstruction').max())
            for k in ['mean','iqr','sd','cap0','cap1','rms_frffluctuation','base','oracle','expected','var_part','rest','gap']:
                row[k]=v(k).mean()
            table.append(row)
    tab(out/'seeds.csv',sample);tab(out/'by_event.csv',summ);tab(out/'summary.csv',table)
    verify_net(net)
    write_ok(out,nfe=bill,updates=0,teacher=TEACHER,bs=bsh,source=sha(art/'splitstats/OK.json'),
             code=sha(Path(__file__)),design=sha(art.parent/'AUXILIARY.md'),reps=16,keys=[275011,275012])
if __name__=='__main__':run(sys.argv[1])
