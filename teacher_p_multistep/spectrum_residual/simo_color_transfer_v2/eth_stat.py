"""Independently re-pool every held-out-strike comparison, preserving the physical grouping."""
from aggregate import *
def run(name):
    d=data/name
    known=verify(data/'ethcheck');src={};bill=0
    measures=[];hits=[];register=[];wave=[];sx={};summary=[]
    for i in range(3):
        h=data/f'E{i:02d}';q=verify(h)
        assert q['teacher']==TEACHER and q['updates']==0 and q['inputs']==sha(data/'ethcheck/OK.json')
        for k,v in q['code'].items():assert sha(root.parents[2]/k)==v,k
        src[h.name]=sha(h/'OK.json');bill+=q['nfe']
        measures+=rows(h/'trials.csv');hits+=rows(h/'hits.csv')
        register+=rows(h/'unperturbed.csv');wave+=rows(h/'exposure.csv')
    assert len(register)==16 and len(wave)==96 and len(measures)==96*12*2
    lookup=defaultdict(list)
    def key(r):return r['case'],r['db'],r['spectrum'],r['ref'],r['arm']
    for v in hits:lookup[key(v)].append(v)
    for r in measures:
        u=lookup[key(r)]
        assert len(u)==int(r['hit'])
        assert int(r['consistent'])==sum(float(k['mac'])>=.8 for k in u)
        assert int(r['hit'])+int(r['extra'])==int(r['selected'])
        assert all(abs(float(k['goal'])-float(k['est']))<=.5+1e-12 for k in u)
        sx[key(r)]=r['digest']
    assert len(sx)==len(measures)
    for k,v in sx.items():
        c,db,sp,ref,m=k
        if sp=='W' and m in ('BS','CE4','WU_flat','WB','GB'):
            a={'BS':'U','CE4':'U','WU_flat':'WU','WB':'WU','GB':'GU'}[m]
            assert sx[c,db,sp,ref,a]==v
    assert len({v['innovation'] for v in wave})==32
    for v in wave:
        assert len([r for r in wave if v['innovation']==r['innovation'] and r['db']==v['db'] and v['case']==r['case']])==3
    table=defaultdict(list)
    for r in measures:
        for spec in (['color',r['spectrum']] if r['spectrum']!='W' else ['W']):
            for db in (r['db'],'both'):
                for test in (['all',r['test'],'old3'] if r['primary']=='1' else ['all',r['test']]):
                    table[test,spec,db,r['arm'],r['ref']].append(r)
    for key0,g in table.items():
        test,spec,db,m,ref=key0
        def z(k):return sum(int(u[k]) for u in g)
        hits0=[a for r in g for a in lookup[key(r)]]
        n=z('selected')+z('refs')
        t=dict(test=test,spectrum=spec,db=db,method=m,ref=ref,events=len(g),refs=z('refs'),reports=z('selected'),
          hits=z('hit'),joint=z('consistent'),f1=2*z('hit')/n if n else None,joint_f1=2*z('consistent')/n if n else None,
          extra=z('extra')/len(g),frf=np.mean([float(r['frf']) for r in g]),wave_gain=np.mean([float(r['wave']) for r in g]),
          relwave=np.mean([float(r['relative']) for r in g]))
        if hits0:
            t.update(df=np.mean([abs(float(a['goal'])-float(a['est'])) for a in hits0]),
                dzpp=np.mean([float(a['damping']) for a in hits0]),mac=np.mean([float(a['mac']) for a in hits0]))
        summary.append(t)
    tab(d/'exposure.csv',wave);tab(d/'unperturbed.csv',register)
    tab(d/'summary.csv',summary);tab(d/'focus.csv',[r for r in summary if r['test']=='all'])
    diff=[]
    for test in ['all','old3','9','15','26']:
        for n in ('color','W'):
            for ref in ('other','same'):
                u={v['method']:v for v in summary if v['test']==test and v['ref']==ref and v['db']=='both' and v['spectrum']==n}
                for base,arm in [('Wjoint','WU'),('WU_flat','WU'),('Wiener','WU'),('raw','WU'),('U','WU'),
                          ('U','BS'),('GU','GB'),('BS','GB'),('WU','WB'),('raw','U'),('raw','Wjoint')]:
                    diff.append(dict(test=test,spectrum=n,ref=ref,base=base,method=arm,
                      **{k:u[arm][k]-u[base][k] for k in ('joint_f1','f1','hits','joint','extra','frf','wave_gain','relwave')}))
    tab(d/'differences.csv',diff)
    write_ok(d,nfe=0,updates=0,bill=bill,sources=src,script=sha(Path(__file__)),tests=3,hits=len(register),channels=6,seed=274201)
if __name__=='__main__':run(sys.argv[1])