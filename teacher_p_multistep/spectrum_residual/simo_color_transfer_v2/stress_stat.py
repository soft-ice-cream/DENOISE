"""Paired colored-spectrum stress summary. alt is different for each declared experiment."""
from aggregate import *
def process(name):
    d=data/name;src={};obs=[];bill=0
    known=verify(data/'gbstats')
    co=defaultdict(dict)
    for i in range(4):
        h=data/f'X{i:02d}';q=f'Q{i:02d}';r=verify(h)
        for k,v in r['code'].items():assert sha(root.parents[2]/k)==v,k
        assert sha(data/q/'OK.json')==known['sources'][q]
        assert sha(h/'parents.json')==sha(data/q/'parents.json')
        assert r['updates']==0 and r['teacher']==TEACHER
        src[h.name]=sha(h/'OK.json')
        bill+=r['nfe'];obs+=rows(h/'input.csv')
        for v in rows(h/'records.csv'):
            e=co[v['spectrum'],v['id'],v['rep']]
            assert v['method'] not in e
            e[v['method']]=v
            e.update(id=v['id'],st=v['st'],rep=v['rep'],spectrum=v['spectrum'])
    assert len(co)==768 and len(obs)==len({v['observation'] for v in obs})==384
    for k in ('correlated','innovation','quiet','estimate_hash'):assert len({v[k] for v in obs})==384
    assert len({v['known_hash'] for v in obs})==192
    assert all(len(g)==17 for g in co.values())
    vals=[];summary=[];details=[]
    for scene in ('novel','spatial'):
        for tag in ['both','0','5']:
            s=[v for (k,_,b),v in co.items() if k==scene and tag in ('both',b)]
            arms=list(sorted(k for k,y in s[0].items() if isinstance(y,dict)))
            for ref,ls in [('BS',arms),('U',['GB','GU','alt_GB','BS']),('GU',['GB','alt_GB']),
                               ('GB',['alt_GB','Wiener','Wjoint','alt_Wiener','alt_Wjoint','raw']),
                               ('alt_U',['alt_GB','alt_GU','alt_BS']),('alt_GU',['alt_GB']),
                               ('alt_Wjoint',['alt_GB','alt_GU','alt_Wiener'])]:
                q,r=compare.paired(scene+'_'+tag,s,sorted(set([ref]+ls)),ref,274119,B=10000 if tag=='both' else 0)
                vals+=q
                if ref=='BS':summary+=shortview(q)
        for v in s:assert v['spectrum']==scene
    for r in sorted(obs,key=lambda a:a['id']):details.append(r)
    noise={}
    for k in ('noise_scale_relative','log_spectrum_rmse','band','corr_band','full','corr_full'):
        a=np.array([float(r[k]) for r in obs]);noise[k]=dict(mean=a.mean(),q=np.quantile(a,[.05,.5,.95]))
    save(d/'exposure.json',noise)
    tab(d/'cases.csv',details);tab(d/'statistics.csv',vals);tab(d/'focus.csv',summary)
    write_ok(d,updates=0,nfe=0,bill=bill,sources=src,script=sha(Path(__file__)),bootstrap=10000,parents=192)
if __name__=='__main__':process(sys.argv[1])