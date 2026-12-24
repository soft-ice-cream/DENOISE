"""Verify array shards. Only the geometry ID is resampled. No denoiser is loaded."""
import numpy as np
from collections import defaultdict
from itertools import product
from pathlib import Path
from crio import rows,tab,verify,write_ok,sha,TEACHER,read,save,sha_bytes
import sys
ROOT=Path(__file__).resolve().parent/'artifacts'
out=ROOT/sys.argv[1]
def fn(v):
    if v=='':return np.nan
    return float(v)
def fval(v):
    return float(v) if np.isfinite(v) else None
methods=['raw1','MU1','M1','S1','SU1','Wjoint1','Wpool1','raw2','MU2','M2','Wjoint2','Wpool2','raw3','raw5','raw10','raw20']
basic=['joint_f1','f1','recall','extras','reported','hits','rel_frf','drive_frf','energy_error']
quot={'weak':('weak_success','weak_n'),'strong':('strong_success','strong_n'),'close':('close_both','close_n')}
conditional=['fn_rel','dz_signed_pp','dzpp','dz_rel','mac','mpc','mode_mpc','dmpc','node_error',
    'nonnode_error','angle_deg','qcoef_rel','qcoef_amp','mass_valid','mass_rel']
allstats=basic+list(quot)+conditional
def key(p):
    # Frozen source 51540411130 passed sp,db instead of db,sp ONLY for the
    # clean metadata. Neither variable enters inference or the modal fit.
    if p['method']=='clean':
        assert (p['spectrum'],p['db'],p['n'])==('-1','native','1')
        return (int(p['id']),int(p['drive']),'native',-1,'clean1')
    assert p['spectrum'] in ('W','Mx','R','Pink') and p['db'] in ('0','5')
    return (int(p['id']),int(p['drive']),p['spectrum'],int(p['db']),p['method']+p['n'])
def item(q):return q[:4]
def validate():
    m={};s=defaultdict(dict);led=[];audit=[];bills={};source=None
    for j in range(12):
        d=ROOT/f'E{j:02d}'
        a=verify(d)
        assert a['pre']==sha(ROOT/'emacheck/OK.json') and a['updates']==0 and a['teacher']==TEACHER
        if source is None:
            source=a['source']
            for file,h in source.items():assert sha(ROOT.parents[4]/file)==h,(file,h)
        assert source==a['source']
        assert (d/'source.txt').read_text().split()[1]=='51540411130'
        bills[d.name]=dict(hash=sha(d/'OK.json'),nfe=a['nfe'],scores=a['scores'],poles=a['goals'])
        data=rows(d/'metrics.csv')
        for p in data:
            k=key(p); assert k not in m and k[0]//4==j
            assert k[-1] in (methods if k[2]!='native' else ['clean1'])
            m[k]=p
        for p in rows(d/'poles.csv'):
            k=key(p);ix=int(p['mode']);assert ix not in s[k]
            s[k][ix]=p
        led.extend(rows(d/'exposure.csv'));audit.extend(rows(d/'data.csv'))
    assert len(led)==768 and len(audit)==96
    assert len(set(p['id'] for p in audit))==48 and len(set(p['clean'] for p in audit))==96
    assert len(set(p['poles'] for p in audit))==48
    expected={(i,j,sp,db) for i,j,sp,db in product(range(48),(0,1),('W','Mx','R','Pink'),(0,5))}
    exposures={(int(p['id']),int(p['drive']),p['spectrum'],int(p['db'])):p for p in led}
    assert set(exposures)==expected
    assert len(set(p['white'] for p in led))==192 and len(set(p['innovation20'] for p in led))==192
    assert len(set(p['y'] for p in led))==768 and all(p['y']==p['raw'] for p in led)
    assert len({p['amps'] for p in led})==96
    assert all(p['MU']==p['M']==p['S']==p['SU'] for p in led if p['spectrum']=='W')
    assert len(m)==len(s)==768*len(methods)+96 and all(k+(n,) in m for k in expected for n in methods)
    assert all(np.isfinite(fn(p[t])) for p in m.values() for t in basic)
    for k,p in m.items():
        sb=s[k];assert len(sb)==int(p['n_eligible'])==(4 if not k[0]%2 else 11)
        assert sum(int(u['passed']) for u in sb.values())==int(p['joint'])
        assert sum(int(u['matched']) for u in sb.values())==int(p['hits'])
        assert abs(2*int(p['joint'])/(len(sb)+int(p['reported']))-fn(p['joint_f1']))<1e-10
    with np.load(ROOT/'E00/cases.npz',allow_pickle=False) as z:
        for i,j in product(range(4),(0,1)):
            prefix=f'p{i}q{j}_';q=exposures[i,j,'R',0]
            for name in ('M','MU','S','SU','Wjoint','Wpool','raw'):
                assert sha_bytes(z[prefix+name])==q[name]
            assert sha_bytes(z[prefix+'clean'])==next(p['clean'] for p in audit if int(p['id'])==i and int(p['drive'])==j)
    save(out/'verification.json',dict(bills=bills,scores=len(m),truth_rows=sum(map(len,s.values())),
        physical_issues={k:max(fn(p[k]) for p in audit) for k in ('dynamic','moment','unit_error','time')},
        nfe=sum(p['nfe'] for p in bills.values()),source=source,geometry=48,recordings=96,exposures=768,clean_metadata_normalized=96))
    tab(out/'exposures.csv',[dict(spectrum=q,db=db,average=np.mean(a),min=min(a),max=max(a))
        for q,db in product(('Mx','W','R','Pink'),(0,5))
        for a in [[fn(r['realized']) for r in led if r['spectrum']==q and int(r['db'])==db]]])
    return m,s

def paired(m,s):
    # Numerator / denominator by parent. F1 and FRF weight each chosen condition equally.
    per={}
    for k,p in m.items():
        r={q:(fn(p[q]),1.) for q in basic}
        r.update({q:(fn(p[a]),fn(p[b])) for q,(a,b) in quot.items()})
        for q in conditional:
            vals=[fn(b[q]) for b in s[k].values() if b['matched']=='1' and b[q]!='']
            assert np.isfinite(vals).all()
            r[q]=(sum(vals),len(vals))
        per[k]=np.array([r[q] for q in allstats])
    # Structure-matched bootstrap; the same indices apply to all methods in each slice.
    rr=np.random.default_rng(275061)
    comparison=[('M1','MU1'),('S1','M1'),('S1','SU1'),('SU1','MU1'),('M1','raw1'),
                ('M1','Wjoint1'),('M1','Wpool1'),('M2','MU2'),('M1','raw2'),('M2','raw2'),
                ('Wpool1','Wjoint1'),('M2','M1'),('S1','Wpool1'),('Wpool1','raw1'),('MU1','Wpool1')]
    summaries=[];deltas=[];micro=[];parents=[]
    color=['Mx','R','Pink']
    cuts={'all':lambda i,j,q,d:q in color,'native':lambda i,j,q,d:q=='native'}
    for spec in ['W']+color:cuts[spec]=lambda i,j,q,d,v=spec:q==v
    for kind in range(2):
        cuts[['beam','plate'][kind]]=lambda i,j,q,d,v=kind:q in color and i%2==v
        cuts[['classical','coupled'][kind]]=lambda i,j,q,d,v=kind:q in color and i%4//2==v
        cuts[['drive0','drive1'][kind]]=lambda i,j,q,d,v=kind:q in color and j==v
        cuts[['dB0','dB5'][kind]]=lambda i,j,q,d,v=kind:q in color and d==v*5
    for spec,db in product(['W']+color,(0,5)):cuts[spec+str(db)]=lambda i,j,q,d,v=spec,b=db:q==v and d==b
    for name,match in cuts.items():
        valid=[k for k in per if match(*item(k))]
        ids=np.unique([k[0] for k in valid]);n=len(ids)
        groups=[np.flatnonzero(ids%4==v) for v in range(4)]
        weights=np.zeros((4000,n))
        for g in groups:
            if len(g):
                weights[:,g]=rr.multinomial(len(g),np.full(len(g),1/len(g)),size=len(weights))
        count=int(len(valid)/(1 if name=='native' else len(methods)))
        point={};samples={};par={}
        for arm in (['clean1'] if name=='native' else methods):
            X=np.zeros((n,len(allstats),2))
            for k in valid:
                if k[-1]==arm:X[np.searchsorted(ids,k[0])]+=per[k]
            assert all(X[:,0,1]==count//n)
            ratio=lambda a:np.divide(a[...,0],a[...,1],out=np.full_like(a[...,0],np.nan),where=a[...,1]>0)
            p=ratio(X.sum(0))
            B=ratio((weights@X.reshape(n,-1)).reshape(len(weights),-1,2))
            par[arm]=ratio(X);point[arm]=p;samples[arm]=B
            head=dict(group=name,arm=arm,parents=n,plots=count)
            summaries.append(dict(head,**{k:fval(a) for k,a in zip(allstats,p)}))
            if name in ('all','W','beam','plate','coupled','classical','dB0','dB5','Mx','R','Pink','native'):
                for z,metric in enumerate(allstats):
                    vals=B[:,z];v=vals[np.isfinite(vals)]
                    lo,hi=np.percentile(v,[2.5,97.5]) if len(v) else (None,None)
                    micro.append(dict(head,key=metric,value=fval(p[z]),low=lo,high=hi,valid=len(v),
                                     numerator=X[:,z,0].sum(),denominator=X[:,z,1].sum()))
            if name in ('all','W','native'):
                for i,r in zip(ids,par[arm]):parents.append(dict(group=name,arm=arm,id=i,**{k:fval(a) for k,a in zip(allstats,r)}))
        if name=='native':continue
        for a,b in comparison:
            stack=samples[a]-samples[b]
            diff=point[a]-point[b]
            delta=par[a]-par[b]
            for i,k in enumerate(allstats):
                vals=stack[:,i];u=vals[np.isfinite(vals)]
                if len(u):lo,hi=np.percentile(u,[2.5,97.5])
                else:lo=hi=None
                within=delta[:,i]
                deltas.append(dict(group=name,first=a,second=b,key=k,parents=n,difference=fval(diff[i]),
                   low=lo,high=hi,valid=len(u),gt=int(np.sum(within>1.e-10)),lt=int(np.sum(within< -1.e-10)),
                   paired_parents=int(np.sum(np.isfinite(within)))))
    tab(out/'summary.csv',summaries);tab(out/'intervals.csv',micro);tab(out/'contrasts.csv',deltas)
    tab(out/'parents.csv',parents)
    tab(out/'primary.csv',[p for p in deltas if p['group'] in ('all','W','Mx','R','Pink','beam','plate','dB0','dB5','classical','coupled','drive0','drive1')
        and p['key'] in ('joint_f1','f1','rel_frf','node_error','weak','close','mac','dz_signed_pp','extras','drive_frf') and p['first'] in ('M1','S1','M2')])
    print('aggregated',len(summaries),len(deltas))
    return summaries
def detail(m,s):
    # Important complementary denominators, explicitly separate old reader metrics.
    rows0=[];same=[];strata=[]
    for group,check in [('all',lambda k:k[2] in ('Mx','Pink','R')),
                        ('W',lambda k:k[2]=='W'),('native',lambda k:k[2]=='native')]:
        for arm in (['clean1'] if group=='native' else methods):
            base=[k for k in s if check(k) and k[-1]==arm]
            poles=[p for k in base for p in s[k].values()]
            p=[u for u in poles if not fn(u['beta'])]
            a=[r for r in p if int(r['matched'])]
            b=[r for r in a if r['mass_valid']=='1']
            z=np.array([fn(r['mass_rel']) for r in b])
            close=sum(int(m[k]['close_n']) for k in base)
            weak=sum(int(m[k]['weak_n']) for k in base)
            assert all(len(s[k])==int(m[k]['n_physical']) for k in base)
            if group=='all':
                assert len(p)==2160 and len(poles)==4320
                assert sum(int(r['weak']) for r in poles)==weak
            rows0.append(dict(group=group,arm=arm,proportional=len(p),miss=len(p)-len(a),
                    invalid=len(a)-len(b),usable=len(b),mean=np.mean(z) if len(z) else None,
                    median=np.median(z) if len(z) else None,p90=np.percentile(z,90) if len(z) else None,
                    all_poles=len(poles),all_matches=sum(int(r['matched']) for r in poles),
                    weak=weak,strong=sum(int(m[k]['strong_n']) for k in base),
                    veryweak=sum(fn(p['level_db'])< -30. for p in poles),close=close))
            for label,test in [('weak',lambda r:r['weak']=='1'),('below30',lambda r:fn(r['level_db']) < -30),
                    ('strong',lambda r:fn(r['level_db']) > -15)]:
                subset=[p for p in poles if test(p)]
                strata.append(dict(group=group,arm=arm,level=label,n=len(subset),
                      matched=sum(int(p['matched']) for p in subset),passed=sum(int(p['passed']) for p in subset)))
        if group=='native':continue
        for a,b in [('M1','MU1'),('S1','M1'),('M1','Wpool1'),('M1','Wjoint1'),('M1','raw1'),('M2','MU2')]:
            idx=[k for k in s if check(k) and k[-1]==a]
            rows1=[];rows2=[];n=0;votes=[]
            for k in idx:
                u,v=s[k],s[item(k)+(b,)]
                assert u.keys()==v.keys()
                q=0.
                for t in u:
                    n+=1
                    if int(u[t]['matched']) and int(v[t]['matched']):
                        rows1.append(u[t]);rows2.append(v[t])
                        q+=int(u[t]['passed'])-int(v[t]['passed'])
                votes.append(q)
            for field in ('mac','mpc','dmpc','node_error','dz_signed_pp','dzpp','fn_rel','qcoef_rel','mass_rel'):
                uv=[(fn(r[field]),fn(t[field])) for r,t in zip(rows1,rows2,strict=True) if r[field] and t[field]]
                if not uv:continue
                x,y=np.array(uv).T
                same.append(dict(group=group,first=a,second=b,metric=field,opportunities=n,
                   both_matched=len(rows1),pairs=len(uv),value_a=x.mean(),value_b=y.mean(),change=(x-y).mean(),
                   median_delta=np.median(x-y),mac_cross_net=sum(votes)))
    tab(out/'coverage.csv',rows0);tab(out/'matched.csv',same);tab(out/'levels.csv',strata)
def graphics(rows0):
    import matplotlib.pyplot as plt
    lookup={(p['group'],p['arm']):p for p in rows0}
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    for group in ('all','beam','plate'):
        f,axs=plt.subplots(2,2,figsize=(11.8,7.7),layout='constrained')
        for ax,met,title,y in zip(axs.flat,['joint_f1','rel_frf','dzpp','node_error'],
                  ['Global pole and shape F1','Complex FRF error','Damping error, matched only','Near-node error, matched only'],
                  ['Frequency and MAC (%)','Relative L2','Absolute percentage points','Fraction of peak shape amplitude']):
            ns=[1,2,3,5,10,20]
            fct=100 if met=='joint_f1' else 1.
            ax.plot(ns,[fct*lookup[group,'raw'+str(n)][met] for n in ns],'-o',color='#263d55',label='Raw H1')
            for arm,col,lab,style in [('M1','#03796b','M one hit','--'),('M2','#06796b','M two hits','-'),
                    ('MU1','#8060b0','MU one hit',':'),('Wpool1','#c66820','Wpool one hit','-.')]:
                ax.axhline(fct*lookup[group,arm][met],color=col,ls=style,lw=2,label=lab)
            ax.set_xscale('log');ax.minorticks_off();ax.set_xticks(ns,[str(n) for n in ns])
            ax.set(title=title,xlabel='Number of impacts for raw H1',ylabel=y)
            ax.grid(alpha=.17)
        axs.flat[0].legend(ncol=2,fontsize=8,frameon=False,loc='best')
        f.suptitle('Synthetic '+group+'   /   Colored noise, 0 and 5 dB   /   Same blind modal reader',weight='bold')
        f.savefig(out/(group+'_hits.png'),dpi=136)
        plt.close(f)
    colors=['#687884','#6a57ae','#03796b','#4396a0','#bc7729','#a54442']
    show=['raw1','MU1','M1','S1','Wjoint1','Wpool1']
    f,axes=plt.subplots(1,3,figsize=(12,4.9),layout='constrained')
    for ax,met,title in zip(axes,['joint_f1','weak','close'],['Frequency + MAC F1','Weak mode recall','Both close modes recovered']):
        v=[100*lookup['all',a][met] for a in show]
        bars=ax.barh([a[:-1] for a in show],v,color=colors)
        ax.bar_label(bars,fmt='%.1f',padding=2)
        ax.set_xlim(0,112);ax.invert_yaxis();ax.grid(axis='x',alpha=.13)
        ax.set_title(title);ax.set_xlabel('%')
    f.suptitle('One impact, 48 structures   /   Colored noise, 0 and 5 dB',weight='bold')
    f.savefig(out/'array.png',dpi=132)
    plt.close(f)
if __name__=='__main__':
    m,s=validate()
    res=paired(m,s)
    detail(m,s)
    graphics(res)
    z=read(out/'verification.json')
    write_ok(out,nfe=0,updates=0,upstream_nfe=z['nfe'],seed=275061,script=sha(Path(__file__)),records=len(m),goals=z['truth_rows'])
