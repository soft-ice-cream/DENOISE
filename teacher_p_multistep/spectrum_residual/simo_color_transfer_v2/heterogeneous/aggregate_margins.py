"""Independent recheck of stored hits and effects, paired at the parent level."""
from aggregate import *
from pathlib import Path
import matplotlib.pyplot as plt
from crio import verify,sha,tab,read
from collections import defaultdict,Counter
art=Path(__file__).resolve().parent/'artifacts'
ARM='raw Wiener Wjoint U BS MU Pooled Gdiag M eMU eM eWjoint'.split()
BASE=['MU','BS','Wjoint','eMU','M','Pooled','Gdiag','eWjoint','U','raw','Wiener']
TARGET=[('MU','M'),('BS','M'),('Wjoint','M'),('eMU','eM'),('M','eM'),('Pooled','M'),
        ('Gdiag','M'),('eWjoint','eM'),('U','BS'),('U','M'),('raw','M'),('Wiener','M'),('U','MU')]
def load_all():
    out={};ps=[];short=[];bill=0
    trace=defaultdict(dict);mt=defaultdict(dict);src={};valid={}
    for i in range(16):
        f=art/f'Y{i:02d}'
        b=verify(f)
        assert b['teacher']==TEACHER and b['updates']==0 and b['pilot']==sha(art/'mtest/OK.json')
        for k,h in b['source'].items():assert sha(root.parents[2]/k)==h
        src[f.name]=sha(f/'OK.json')
        bill+=b['nfe']
        pars=read(f/'parents.json')
        ps+=pars
        for p in pars:
            v=np.array(p['isolated_h_peak'])
            valid[p['id']]=v<=v.max()*.2
        for t in rows(f/'matched.csv'):
            idx=t['id'],t['rep'],t['spectrum'],t['method']
            assert int(t['mode']) not in mt[idx]
            assert float(t['df'])<=1+1e-10 and 0<=float(t['mac'])<=1+1.e-9
            mt[idx][int(t['mode'])]=t
        for t in rows(f/'records.csv'):
            idx=t['id'],t['rep'],t['spectrum']
            group=out.setdefault(idx,dict(id=t['id'],st=t['st'],spectrum=t['spectrum'],rep=t['rep']))
            arm=t['method']
            assert arm in ARM and arm not in group
            links=mt[(*idx,arm)]
            assert len(links)==int(t['hits'])==int(t['reported'])-int(t['extras'])
            joined=[k for k in links if float(links[k]['mac'])>=.8]
            assert len(joined)==int(t['mac80'])
            assert abs(2*len(joined)/(int(t['n_eligible'])+int(t['reported']))-float(t['shape_f1']))<1e-12
            assert int(t['weak_hit'])==sum(valid[t['id']][k] for k in links)
            t['weakJ']=sum(valid[t['id']][k] for k in joined)
            t['strongJ']=len(joined)-t['weakJ']
            group[arm]=t
        for t in rows(f/'exposure.csv'):
            assert abs(float(t['expected'])-int(t['db']))<1e-10
            trace[t['id'],t['db']][t['spec']]=t
            short.append(t)
        for r in rows(f/'hashes.csv'):
            if r['spectrum']=='W':assert r['U']==r['BS'] and r['MU']==r['M']==r['Pooled']
            if r['spectrum']!='R':assert r['M']==r['Gdiag']
            assert r['raw']==trace[r['id'],r['db']][r['spectrum']]['observation']
    assert len(out)==768*8 and all(set(r)==set(ARM+['id','st','rep','spectrum']) for r in out.values())
    assert len(short)==len(out)==len({z['observation'] for z in short})
    for z in trace.values():
        assert set(z)=={'W','Mx','X','R'}
        for name in ('innovation','quiet_innovation'):assert len({rr[name] for rr in z.values()})==1
        assert z['X']['diagonal']==z['R']['diagonal']
        assert z['X']['spectrum_hash']!=z['R']['spectrum_hash']
    assert len(ps)==768
    for k in ['geometry','id','clean','first_hash']:
        ids={a[k] for a in ps}
        assert len(ids)==768
        for h in ['devsummary','simstats','gbstats']:
            assert not ids&{a[k] for a in read(data/h/'parents.json')}
        for p in sorted((root/'artifacts').glob('*/parents.json')):
            ar=read(p)
            if isinstance(ar,list):assert not ids&{a.get(k) for a in ar if isinstance(a,dict)}
    return ps,out,mt,src,bill,short
def effects(d,g,mt):
    compare.COLUMNS=compare.COLUMNS+['weakJ','strongJ']
    compare.RATIOS.update(weak_joint=('weakJ','weak_eligible'),strong_joint=('strongJ','strong_eligible'))
    pairs=[];sweep=[];wh=[];chosen={};ind=[];com=[]
    values=list(g.values())
    sections={'pooled':[t for t in values if t['spectrum']!='W']}
    for key in ('W','Mx','X','R'):
        sections[key]=[t for t in values if t['spectrum']==key]
        for db in '05':sections[key+db]=[t for t in sections[key] if t['rep']==db]
    for db in '05':sections['color'+db]=[t for t in sections['pooled'] if t['rep']==db]
    for k in '1234':sections['tier'+k]=[t for t in sections['pooled'] if t['st']==k]
    for k,b in sections.items():
        weights={t+'_minus_'+r:{t:1,r:-1} for r,t in TARGET}
        times=10000 if k in ('pooled','Mx','R','X','W','color0','color5','tier1','tier2','tier3','tier4') else 0
        a,z=compare.paired(k,b,ARM,None,274314,B=times,alt=weights)
        if k=='pooled':tab(d/'paired_parents.csv',z)
        lookup={(v['method'],v['metric']):v for v in a}
        keys=['shape_f1','f1','weak','strong','weak_joint','strong_joint','pairs','frf','snr','extras','any_extra','nmse','mse','precision','recall']
        for arm in ARM:
            r=dict(group=k,method=arm,events=len(b),parents=len({q['id'] for q in b}))
            for m in keys:
                if (arm,m) in lookup:r[m]=lookup[arm,m]['value']
            sweep.append(r)
        for base,arm in TARGET:
            for m in keys:
                if (arm,m) not in lookup:continue
                v=lookup[arm+'_minus_'+base,m]
                assert abs(v['value']-(lookup[arm,m]['value']-lookup[base,m]['value']))<1e-10
                p=dict(group=k,method=arm,base=base,metric=m,delta=v['value'],lo=v['lo'],hi=v['hi'],
                       value=lookup[arm,m]['value'],base_value=lookup[base,m]['value'])
                pairs.append(p)
                if k=='pooled' and arm=='M' and base=='MU':chosen[m]=p
            if k not in ('pooled','W','Mx','X','R'):continue
            agg=defaultdict(list)
            for h in b:
                key=h['id'],h['rep'],h['spectrum']
                aa,bb=mt[(*key,base)],mt[(*key,arm)]
                for j in set(aa)&set(bb):
                    for m in ('df','dzpp','mac'):
                        agg[m].append((float(aa[j][m]),float(bb[j][m])))
            for m,q in agg.items():
                x,y=np.asarray(q).mean(0)
                com.append(dict(group=k,base=base,method=arm,metric=m,count=len(q),before=x,after=y,change=y-x))
    # Independent paired calculations from parent averages for the primary metric.
    p=rows(d/'paired_parents.csv')
    assert len(p)==len(ARM)*768
    f={t['id']:float(t['shape_f1']) for t in p if t['method']=='M'}
    z=[f[t['id']]-float(t['shape_f1']) for t in p if t['method']=='MU']
    assert abs(np.mean(z)-chosen['shape_f1']['delta'])<1e-12
    tab(d/'focus.csv',sweep);tab(d/'contrasts.csv',pairs);tab(d/'shared.csv',com)
    cond=dict(primary=chosen['shape_f1']['lo']>0,weak=chosen['weak']['delta']>=0,frf=chosen['frf']['delta']<=0)
    save(d/'decision.json',dict(criteria=cond,increment=all(cond.values()),effects=chosen,
         wins=sum(1 for v in z if v>1e-12),losses=sum(1 for v in z if v< -1e-12)))
    return pairs,sweep

def charts(d,pairs,summary):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
       'axes.spines.bottom':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e2e7ef','text.color':'#173349',
       'axes.labelcolor':'#203545','axes.facecolor':'#f7f9fb','axes.titleweight':'bold'})
    fig,ax=plt.subplots(1,2,figsize=(11.3,5.6),layout='constrained')
    tags=['pooled','Mx','X','R','color0','color5','W']
    lab=['All colored','Two templates','Novel spectra','Delayed source','0 dB  /  color','5 dB  /  color','White']
    y=np.arange(len(lab))[::-1]
    for j,(a,t,c) in enumerate([('MU','M','#086a63'),('eMU','eM','#3375b6'),('BS','M','#ab4267'),('Pooled','M','#8c711d')]):
        for x,metric,h in zip(ax,['shape_f1','weak'],['Frequency and shape','Weak-mode frequency']):
            z=[next(r for r in pairs if r['group']==g and r['method']==t and r['base']==a and r['metric']==metric) for g in tags]
            s,lo,hi=100*np.array([[v['delta'],v['lo'],v['hi']] for v in z]).T
            x.errorbar(s,y+(1.5-j)*.16,xerr=np.maximum(0,[s-lo,hi-s]),fmt='o',color=c,capsize=2,ms=5,lw=1.4,label=t+' - '+a)
            x.set_title(h,loc='left')
    for a,labx in zip(ax,['Change in joint F1  (points)','Change in recall  (points)']):
        a.axvline(0,color='#566b83',linestyle='--',lw=1)
        a.set_xlabel(labx);a.set_yticks(y,lab);a.grid(axis='y',visible=False)
    ax[0].legend(ncols=4,fontsize=9,frameon=False,loc='lower left',bbox_to_anchor=(-.10,-.225))
    fig.suptitle('Mixed sensors  /  768 new structures    •    95% paired intervals',ha='left',x=.013,size=14,weight='bold')
    fig.savefig(d/'paired.png',dpi=150);plt.close(fig)
def extra(d,short):
    vals=[]
    for sp in ('W','Mx','X','R'):
        for db in ('0','5'):
            p=[r for r in short if r['spec']==sp and r['db']==db]
            assert len(p)==768
            q=dict(spectrum=sp,db=db,n=len(p))
            for k in ('band','full','sd','offdiag','condition','condition_est','noise_ratio','relcsd','rmslog','cov0'):
                a=np.array([float(r[k]) for r in p])
                q[k]=np.mean(a);q[k+'_q05'],q[k+'_q95']=np.quantile(a,[.05,.95])
            vals.append(q)
    tab(d/'noise.csv',vals)
    tab(d/'sources.csv',[dict(directory=t.name,entry=k,sha256=h) for t in [art/'mtest']+
         [art/f'Y{j:02d}' for j in range(16)] for k,h in verify(t)['files'].items()])
    with np.load(art/'Y00/examples.npz',allow_pickle=False) as z:
        m=rows(art/'Y00/records.csv')
        ps=read(art/'Y00/parents.json')
        errors=[]
        for key in z.files:
            if key.startswith(('K_','E_')) or '_' not in key:continue
            tag,name=key.split('_')
            for index in range(4):
                j=slice(*z['bounds'][index:index+2]);x=z['x'][j];w=z[key][j]
                a=next(v for v in m if v['id']==ps[12*index]['id'] and v['spectrum']==tag[:-1] and v['rep']==tag[-1] and v['method']==name)
                errors.append(abs(float(a['mse'])-np.mean((w-x)**2)))
        assert len(errors)==4*8*12 and max(errors)<1e-10
        return float(max(errors))
def run(name):
    d=art/name
    ps,g,mt,src,bill,short=load_all()
    save(d/'parents.json',ps)
    q,a=effects(d,g,mt)
    err=extra(d,short)
    charts(d,q,a)
    write_ok(d,nfe=0,updates=0,sources=src,bill=bill,checks=verify(art/'mtest')['nfe'],
       script=sha(Path(__file__)),parents=768,exposures=len(g),seed=274314,bootstrap=10000,example_mse_max=err,
       protocol=sha(art.parent/'PROTOCOL.md'))
if __name__=='__main__':run(sys.argv[1])
