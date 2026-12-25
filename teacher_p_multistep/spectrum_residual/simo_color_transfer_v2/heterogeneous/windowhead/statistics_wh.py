"""Parent-balanced and paired estimates. Real settings only have descriptive uncertainty."""
from store_wh import *
import pandas as pd
from functools import lru_cache
from summaries_xh import csvout
def load(d,key):
    return pd.read_csv(d/(key+'.csv.gz'),keep_default_na=False,na_values=[''],low_memory=False)
def pull(key):
    st=verify(D/'whcollect')
    for n,h in st['shards'].items():
        assert h==sha(D/n/'OK.json')
        if key=='modes' and not get(D/n/'OK.json')['modes']:continue
        assert sha(D/n/(key+'.csv.gz'))==get(D/n/'OK.json')['files'][key+'.csv.gz']
    return pd.concat([load(D/n,key) for n in st['shards'] if key!='modes' or get(D/n/'OK.json')['modes']],ignore_index=True)
def expand(z):
    t=pd.concat([z,z.assign(db=-1)],ignore_index=True)
    return pd.concat([t,t[t.spectrum!='W'].assign(spectrum='color')],ignore_index=True)
def weak_set(sc):
    return sc[(sc.weak>0)&(sc.domain!='PE')].copy()
def ss(df,g,metric):
    a=df.groupby(g,observed=True)[metric].mean().reset_index()
    return a
rootkeys=['dataset','domain','tail','db','spectrum']
uid=['uid','cell','case']
measures='R P J paired unmatched rejected miss f1 soft freq_f1 df dz shape weak weak_joint near_both direct forecast nom_direct direct_frf nom_frf modal_frf held_frf modal_held fixed_bias fixed_abs signed weak_free weak_matched weak_miss fixed_repeat_bias fixed_repeat_abs'.split()
def units(sc):
    return ss(expand(sc),rootkeys+uid+['method'],measures)
def report(un):
    g=rootkeys+['method']
    m=un.groupby(g)[measures].mean()
    n=un.groupby(g).size()
    m['n']=n;m['nweak']=un.groupby(g).fixed_abs.count()
    m['micro']=2*m.J/(m.P+m.R)
    m['weak_recall']=m.weak_joint/m.weak.replace(0,np.nan)
    return m.reset_index()
@lru_cache(None)
def draws(levels):
    rng=np.random.default_rng(285600)
    z=np.array(levels)
    return np.hstack([rng.choice(j,(4000,len(j))) for k in np.unique(z) if len(j:=np.flatnonzero(z==k))])
def diff(t,row):
    ok=t.dropna()
    if not len(ok):return
    lo=hi=None
    v=ok.to_numpy()
    if row['dataset'] in ('replay','new','boundary') and len(v)>1:
        s=ok.index.get_level_values('uid').values
        levels=tuple(s//48*8+s%8) if row['metric'] not in ['fixed_bias','fixed_abs','weak_miss','weak_free','weak_matched','signed'] else (0,)*len(v)
        lo,hi=np.quantile(v[draws(levels)].mean(1),[.025,.975])
    return dict(row,n=len(v),mean=v.mean(),lo=lo,hi=hi,pos=int((v>1e-11).sum()),neg=int((v< -1e-11).sum()),
                med=np.median(v),min=v.min(),max=v.max())
def contrasts(un):
    # Direct comparisons on complete parent cells. The sign is always first minus second.
    rows=[]
    for key,z in un[un.spectrum.isin(['color','W'])].groupby(rootkeys):
        k=dict(zip(rootkeys,key))
        p=z.set_index(['uid','method'])[measures].unstack()
        methods=set(z.method)
        pairs=[('MI','MC'),('I','C'),('MU','MI'),('M','MU'),('M','Wjoint'),('MC','raw'),
               ('MC','Wjoint'),('M_W','M'),('M_raw','M'),('M_W','Wjoint'),('M_raw','raw'),
               ('G50','M'),('G100','M'),('G100','MU'),('G100','Wjoint'),
               ('both','MI'),('specOnly','MI'),('dictOnly','MI'),('both','MC')]
        for a,b in pairs:
            if a not in methods or b not in methods:continue
            for e in ['f1','freq_f1','shape','J','P','df','dz','fixed_bias','fixed_abs','signed','weak_miss','weak_joint','near_both',
                      'direct','forecast','direct_frf','modal_frf','fixed_repeat_abs']:
                r=diff(p[e,a]-p[e,b],dict(k,metric=e,first=a,second=b))
                if r:rows.append(r)
        if 'both' in methods:
            w=p['f1']
            for name,v in [('dict_share',.5*((w.dictOnly-w.MI)+(w.both-w.specOnly))),
                           ('spec_share',.5*((w.specOnly-w.MI)+(w.both-w.dictOnly))),
                           ('interaction',w.both-w.specOnly-w.dictOnly+w.MI)]:
                rows.append(diff(v,dict(k,metric='f1',first=name,second='zero')))
    return rows
def interventions(un):
    rows=[]
    for dataset,levels in [('boundary',[('F','P'),('FB','PB'),('FB','PE'),('FB','F')]),('frame',[('band80','native')])]:
        for (tail,db,sp),z in un[un.dataset==dataset].groupby(['tail','db','spectrum']):
            if sp not in ('W','color'):continue
            for a,b in levels:
                sa=z[z.domain==a];sb=z[z.domain==b]
                assert set(sa.uid)==set(sb.uid)
                for metric in ['f1','P','J','freq_f1','direct','forecast','fixed_abs','near_both']:
                    if a=='FB' and b=='PE' and metric=='fixed_abs':continue
                    g=lambda q:q.pivot(index='uid',columns='method',values=metric)
                    delta=g(sa)-g(sb)
                    for x,y in [('MI','MC'),('I','C'),('M','Wjoint'),('MU','raw'),('raw',None),('MC',None),('MI',None),('Wjoint',None),('M',None)]:
                        if x not in delta or y and y not in delta:continue
                        row=dict(dataset=dataset,tail=tail,db=db,spectrum=sp,first=a,second=b,stage=x,control=y,metric=metric)
                        r=diff(delta[x]-(delta[y] if y else 0.),row)
                        if r:rows.append(r)
    return rows
def gates(t):
    m=t[t.dataset.isin(['frame','truss'])&(t.domain=='native')&(t.db==5)]
    u=m.groupby(['dataset','spectrum','method']).f1.mean().unstack()
    cases=m.set_index(['dataset','spectrum','uid','method']).f1.unstack()
    rows=[]
    for method in ['Wjoint','MC','MI','MU','M','M_W','M_raw','G50','G100']:
        flags=[]
        for dataset in ['truss','frame']:
            for s in ['W','color','Mx','X','R']:
                a=u.loc[(dataset,s),:];c=cases.loc[(dataset,s),:]
                v=c[method]-c.raw
                flag=a[method]>=a.raw
                flags.append((s,flag))
                rows.append(dict(method=method,dataset=dataset,spectrum=s,f1=a[method],raw=a.raw,delta=a[method]-a.raw,
                    d_mc=a[method]-a.MC,d_w=a[method]-a.Wjoint,passed=int(flag),n=len(v),pos=int((v>0).sum()),neg=int((v<0).sum())))
        for r in rows:
            if r['method']==method:
                r['primary']=int(all(f for s,f in flags if s in ['W','color']))
                r['strict']=int(all(f for _,f in flags))
    return rows
def summarize(out):
    sc=pull('scores')
    # PE deliberately changes transfer gain per impact. Do not interpret true residue errors in PE.
    sc.loc[sc.domain=='PE',['fixed_abs','fixed_bias','signed','weak_free','weak_matched','weak_miss']]=np.nan
    assert len(sc)==len(sc.drop_duplicates(rootkeys+['uid','method','holdout','batch']))
    t=units(sc)
    t.to_csv(out/'per_parent.csv.gz',index=False,float_format='%.11g')
    tab=report(t)
    csvout(out,'all',tab)
    csvout(out,'boundary',tab[tab.dataset=='boundary'])
    csvout(out,'specimens',tab[tab.dataset.isin(['truss','frame'])])
    csvout(out,'physical',tab[tab.dataset.isin(['replay','new'])])
    csvout(out,'paired',contrasts(t))
    csvout(out,'interactions',interventions(t))
    csvout(out,'gates',gates(t))
    layouts=t[(t.dataset.isin(['truss','frame']))&(t.spectrum.isin(['W','color']))]
    csvout(out,'settings',layouts)
    tr=t[t.dataset=='truss']
    csvout(out,'truss_areas',pd.concat([report(block).assign(area=k) for k,block in [('all',tr),
        ('onlyM4',tr[tr.case=='M4']),('nonM4',tr[tr.case!='M4']),('anyM4',tr[tr.case.str.contains('M4')]),('noM4',tr[~tr.case.str.contains('M4')])]]))
    tr=t[t.dataset.isin(['replay','new','boundary'])]
    csvout(out,'structural',pd.concat([report(block).assign(area=k) for k,block in [('near',tr[tr.cell>=4]),('apart',tr[tr.cell<4]),
         ('n6',tr[tr.cell%2==0]),('n10',tr[tr.cell%2==1])]]))
    modes=pull('modes')
    wm=modes[modes.dataset.isin(['replay','new'])]
    assert len(wm[wm.dataset=='replay'].drop_duplicates(['uid','mode']))==38
    csvout(out,'weak_modes',ss(expand(wm),rootkeys+['uid','mode','frequency','zeta','near','method'],
        ['matched','joint','fixed_bias','fixed_abs','fixed_mac','fixed_signed','free_bias','free_abs','missed1','free_mac']))
    g=rootkeys+['method']
    wavg=expand(wm).groupby(g)[['joint','matched','fixed_bias','fixed_abs','fixed_mac','fixed_signed','free_bias','free_abs','missed1']].mean()
    wavg['n']=expand(wm).groupby(g).size()
    csvout(out,'by_mode',wavg.reset_index())
    x=pull('inputs')
    keys='tail10 t10 t25 fraction nominal full actual actual_full gate gate_power removed relative_dictOnly relative_specOnly relative_both interaction'.split()
    z=expand(x)
    ag=z.groupby(rootkeys)[keys].agg(['mean','median'])
    ag.columns=['_'.join(k) for k in ag.columns]
    csvout(out,'exposures',ag.reset_index())
    T=pd.concat([load(D/f'S{i:02d}','physics') for i in range(6)])
    csvout(out,'solutions',T)
    hist=[]
    for n,k in T.groupby('tail'):
        r=dict(tail=n,n=len(k),bracketed=sum(k.brackets>0),multi=sum(k.brackets>1),worst=abs(k.observed/k.tgt-1).max(),
               within5=sum(abs(k.observed/k.tgt-1)<.05))
        for v in ['observed','tail25','minz','maxz','scale','weak','shift','gain','min_gain','max_gain','finite_gap']:
            for name,q in [('min',0),('q1',.1),('median',.5),('q9',.9),('max',1)]:r[v+'_'+name]=k[v].quantile(q)
        hist.append(r)
    csvout(out,'terminal_checks',hist)
    phys=['closure','initial','periodic','energy_check','outgap','foh_time','double','dynamic','alias','formula']
    finish(out,stats_for=sha(D/'whcollect/OK.json'),checks=T[phys].max().to_dict(),records=len(sc),
       trace_counts=t.groupby('dataset').size().to_dict(),mode_rows=len(modes),nfe=0)
    print('Processed',len(sc),len(t),len(modes))
if __name__=='__main__':summarize(D/sys.argv[1])
