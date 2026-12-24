"""Full-response, same-impact and cross-impact checks. No use of ETH for tuning."""
from crio import *
from collections import defaultdict
home=Path(__file__).resolve().parent
D=home/'artifacts'
data=home.parent/'artifacts'
ARMS='raw Wiener Wjoint U BS MU Pooled Gdiag M eMU eM eWjoint'.split()
def run(name):
    dest=D/name
    before=verify(data/'ethcheck')
    src={};cost=0
    wave=[];vals=[];sensors=[];link=defaultdict(list);ledger={};events={};tests=[]
    key=lambda r:(r['case'],r['db'],r['spectrum'],r['arm'],r['ref'])
    for i in range(8):
        p=D/f'Z{i:02d}';m=verify(p)
        assert m['inputs']==sha(data/'ethcheck/OK.json') and m['teacher']==TEACHER and m['updates']==0
        for k,h in m['source'].items():assert sha(root.parents[2]/k)==h
        src[p.name]=sha(p/'OK.json')
        wave+=rows(p/'exposure.csv')
        sensors+=rows(p/'sensor_snr.csv')
        vals+=rows(p/'trials.csv')
        for a in rows(p/'hits.csv'):link[key(a)].append(a)
        tests+=rows(p/'tests.csv');cost+=m['nfe']
    assert len(wave)==128 and len(sensors)==128*6 and len(vals)==128*12*2
    assert {r['case'] for r in wave}=={r['case'] for r in rows(data/'ethstats/unperturbed.csv')}
    for k,h in before['inputs'].items():assert sha(root.parents[2]/k)==h
    trace=defaultdict(dict)
    for p in wave:
        trace[p['case'],p['db']][p['spectrum']]=p
        assert abs(float(p['expected'])-float(p['db']))<1e-9 and float(p['check'])<1.e-10
    assert len(trace)==32 and len({p['input'] for p in wave})==128
    for u in trace.values():
        assert set(u)=={'W','Mx','X','R'}
        for col in ('calibration','innovation','sd'):
            if col!='sd':assert len({p[col] for p in u.values()})==1
            else:assert u['X'][col]==u['R'][col]
        assert u['X']['shapes']==u['R']['shapes'] and u['X']['K']!=u['R']['K']
    groups=defaultdict(list)
    for p in vals:
        k=key(p);a=link[k]
        assert len(a)==int(p['hit']) and len(a)+int(p['extra'])==int(p['selected'])
        assert sum(float(r['mac'])>=.8 for r in a)==int(p['consistent'])
        assert all(abs(float(r['goal'])-float(r['est']))<=.5+1.e-10 for r in a)
        assert k not in ledger and p['arm'] in ARMS
        ledger[k]=p['digest']
        for st in ('all',p['test']):
            for db in ('both',p['db']):
                for sp in (['color',p['spectrum']] if p['spectrum']!='W' else ['W']):
                    groups[st,db,sp,p['arm'],p['ref']].append(p)
    for (c,db,s,m,r),v in ledger.items():
        if s=='W' and m in ['BS','Pooled','M']:assert v==ledger[c,db,s,('U' if m=='BS' else 'MU'),r]
        if s!='R' and m=='M':assert v==ledger[c,db,s,'Gdiag',r]
        assert v==ledger[c,db,s,m,'other']
    details=[]
    for k,obs in groups.items():
        st,db,sp,m,r=k
        def tot(col):return sum(int(z[col]) for z in obs)
        h=[j for p in obs for j in link[key(p)]]
        num=tot('refs')+tot('selected')
        b=dict(test=st,db=db,spectrum=sp,method=m,ref=r,events=len(obs),reports=tot('selected'),refs=tot('refs'),
             hits=tot('hit'),joint=tot('consistent'),joint_f1=2*tot('consistent')/num,f1=2*tot('hit')/num,
             extra=tot('extra')/len(obs),wave_gain=np.mean([float(p['wave']) for p in obs]),
             frf=np.mean([float(p['frf']) for p in obs]),relwave=np.mean([float(p['relative']) for p in obs]))
        if h:b.update(mac=np.mean([float(v['mac']) for v in h]),df=np.mean([abs(float(v['goal'])-float(v['est'])) for v in h]),
                      dzpp=np.mean([float(v['damping']) for v in h]))
        details.append(b)
    q=[]
    for sp in ('W','Mx','X','R'):
        for db in ('0','5'):
            e=[p for p in wave if p['db']==db and p['spectrum']==sp]
            levels=np.array([float(t['snr']) for t in sensors if t['db']==db and t['spectrum']==sp])
            assert len(e)==16 and len(levels)==96
            a=dict(db=db,spectrum=sp,total_min=levels.min(),total_max=levels.max())
            a['p05'],a['med'],a['p95']=np.quantile(levels,[.05,.5,.95])
            for m in ('full','band','noise_ratio','relcsd','window_corr'):
                if m in e[0]:a[m]=np.mean([float(b[m]) for b in e])
            q.append(a)
    tab(dest/'summary.csv',details)
    tab(dest/'focus.csv',[v for v in details if v['test']=='all' or v['spectrum']=='color' and v['db']=='both' and v['ref']=='other'])
    tab(dest/'exposure.csv',wave);tab(dest/'sensor_snr.csv',sensors);tab(dest/'noise.csv',q)
    write_ok(dest,nfe=0,updates=0,bill=cost,sources=src,script=sha(Path(__file__)),events=len(wave),sensors=6,
             cases=len(trace)//2,tests=3,seed=274361,peak_control=max(float(v['err']) for v in tests))
if __name__=='__main__':run(sys.argv[1])