"""One-to-one association of reported positives between replicas. Distinct from scoring a truth id."""
import numpy as np,collections
from frozen import *
def split(rows,key):
    x=collections.defaultdict(list)
    for r in rows:x[key(r)].append(r)
    return x
def group(r):return (r['noise'],r['id'],r['method'])
def average(a):return float(np.mean(a)) if a else None
def analyze(rr,ts,ss):
    add=[r for r in rr if r['state']=='extra' and r['method']=='Langevin' and r['other_state']!='extra']
    rem=[r for r in rr if r['state']=='extra' and r['method']=='P1' and r['other_state']!='extra']
    keep=[r for r in rr if r['state']=='extra' and r['method']=='P1' and r['other_state']=='extra']
    def count(a):return int(sum(a))
    def meth(k):
        rs=[r for r in ss if r['method']==k]
        return {f:count(int(x[f]) for x in rs) for f in ['hits','weak_hit','strong_hit','extras','reported','r11_extras'] if rs[0][f]!=''}
    before,after=meth('P1'),meth('Langevin')
    assert after['extras']==len(keep)+len(add) and before['extras']==len(keep)+len(rem)
    targets={}
    for cls,w in [('weak','1'),('strong','0')]:
        group=[t for t in ts if t['weak']==w]
        plus=[t for t in group if t['P1']=='0' and t['Langevin']=='1']
        minus=[t for t in group if t['P1']=='1' and t['Langevin']=='0']
        targets[cls]=dict(gain=len(plus),lost=len(minus),gain_other_rep=count(t['hold_L'] for t in plus),
            gain_other_rep_also_new=count(t['hold_L'] and not t['hold_P'] for t in plus),
            lost_other_rep_also_lost=count(t['hold_P'] and not t['hold_L'] for t in minus),
            gained_chain_counts=collections.Counter(sum(int(t['chain'+str(i)]) for i in range(4)) for t in plus),
            P1_both=count(t['P1']=='1' and t['hold_P'] for t in group)//2,
            L_both=count(t['Langevin']=='1' and t['hold_L'] for t in group)//2)
    result=dict(P1=before,L=after,targets=targets,added=len(add),removed=len(rem),kept=len(keep),
        groups=collections.Counter(t['group'] for t in add),chain_counts=collections.Counter(t['chains'] for t in add),
        freq_bins=collections.Counter(int(float(t['fd'])//10)*10 for t in add),
        margin_median=float(np.median([float(t['margin']) for t in add])) if add else None,
        top_repeats=collections.Counter(round(float(t['fd'])) for t in add).most_common(8),
        local_worse=count(float(t['frf_err_L'])>float(t['frf_err_P1']) for t in add),
        single={k:meth('chain'+str(k)) for k in range(4)})
    for k in ['on_gridline','top_decile','high','clean','obs','R11_report','other_unfired','other_rep_extra','other_rep_report','from_y','from_p1']:
        result[k]=count(int(t[k]) for t in add)
    return result
def run():
    dst=out/'audit'
    dst.mkdir()
    rr=[];ts=[];ss=[];checks={}
    for n in ['D','L','HF','COMB']:
        for rep in '01':
            home=out/(n+rep)
            checks[n+rep]=m.read(home/'OK.json')['differences']
            for f,a in [('reports',rr),('targets',ts),('records',ss)]:a+=m.rows(chk(home/(f+'.csv')))
    for rows in split(rr,group).values():
        for rep in '01':
            a,b=[[t for t in rows if t['rep']==k] for k in (rep,str(1-int(rep)))]
            def link(a,b):return match([float(t['fd']) for t in a],[float(t['fd']) for t in b])
            common=link(a,b)
            for j,t in enumerate(a):
                t['other_rep_report']=int(j in common)
                t['other_rep_extra']=0
            aa=[t for t in a if t['state']=='extra']
            mates=link(aa,[t for t in b if t['state']=='extra'])
            for j in mates:aa[j]['other_rep_extra']=1
    for pair in split(ts,lambda t:(t['id'],t['noise'],t['index'])).values():
        assert len(pair)==2
        for x,y in [pair,pair[::-1]]:
            x['hold_P']=int(y['P1']);x['hold_L']=int(y['Langevin'])
    m.table(dst/'matched_reports.csv',rr);m.table(dst/'truth_changes.csv',ts)
    summary={}
    for n in ['DL','D','L','HF','COMB']:
        summary[n]=analyze(*[[x for x in arr if (x['noise'] in ['D','L'] if n=='DL' else x['noise']==n)] for arr in [rr,ts,ss]])
    m.save(dst/'summary.json',summary);m.done(dst,checks=checks,NFE=0)
    print('Finished',checks,summary['DL'])
if __name__=='__main__':run()
