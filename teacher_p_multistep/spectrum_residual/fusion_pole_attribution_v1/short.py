"""Post hoc: explain the short-run screen via local path support; no relinking or changed decisions."""
from collections import Counter,defaultdict
from pathlib import Path
from frozen_audit_v1 import modal as m
here=Path(__file__).resolve().parent
src=here/'artifacts'
dst=src/'short'
def ky(r):return r['tier'],r['id'],r['noise'],r['rep'],r['method']
def main():
    summ=m.read(src/'summary/OK.json')
    f=src/'summary/member_diagnosis.csv'
    assert summ['files'][f.name]==m.sha(f)
    controls=defaultdict(Counter); panels=defaultdict(dict)
    for tier in '1234':
        p=src/tier;ok=m.read(p/'OK.json')
        for k in ['modes.csv','chains.csv']:assert m.sha(p/k)==ok['files'][k]
        for e in m.rows(p/'modes.csv'):panels[ky(e)][e['index']]=e
        for c in m.rows(p/'chains.csv'):
            n=int(c['orders'])
            if not int(c['eligible']) or n not in (3,4):continue
            assert not int(c['keep'])
            seq=[e for e in panels[ky(c)].values() if abs(float(c['fd'])-float(e['fd']))<=1]
            group='outside' if not seq else ('near_miss' if any(not int(r['hit']) for r in seq) else 'near_already_hit')
            for s in ['all',tier]:
                for label in ['3+4',str(n)]:
                    w=controls[c['method'],s,label]
                    w['n']+=1;w[group]+=1
    m.table(dst/'short_chain_pool.csv',[dict(method=k[0],tier=k[1],length=k[2],**dict(v)) for k,v in sorted(controls.items())])
    audit=[];counts=defaultdict(Counter)
    for q in m.rows(f):
        if q['subtype'] not in ('run3','run4'):continue
        e=panels[q['tier'],q['id'],q['noise'],q['rep'],q['missed_method']][q['index']]
        assert e['stage']=='score' and e['longest']==q['miss_run']
        names=['continuous','f_only','full','assigned','no_freq','no_residue','no_damp']
        a={k:int(e[k]) for k in names}
        if a['continuous']<5:code='too_few_orders'
        elif a['full']>=5:code='full_available'
        else:
            feasible=[k for k in ['no_residue','no_freq','no_damp'] if a[k]>=5]
            code='+'.join(feasible) if feasible else 'no_single_release'
        audit.append(dict(**q,**a,reason=code))
        for tier in ('all',q['tier']):
            v=counts[q['ref'],q['kind'],q['direction'],tier]
            v['n']+=1;v[code]+=1
            for k in names:v['at_least_5_'+k]+=int(a[k]>=5)
    t=[dict(ref=k[0],kind=k[1],direction=k[2],tier=k[3],**dict(v)) for k,v in sorted(counts.items())]
    m.table(dst/'short_traces.csv',audit);m.table(dst/'by_kind.csv',t)
    assert counts['P1','strong','loss','all']['n']==92 and counts['P1','pair','loss','all']['n']==50
    m.done(dst,source=m.sha(src/'summary/OK.json'),code=m.sha(Path(__file__)),nfe=0,changed_reports=0)
if __name__=='__main__':main()
