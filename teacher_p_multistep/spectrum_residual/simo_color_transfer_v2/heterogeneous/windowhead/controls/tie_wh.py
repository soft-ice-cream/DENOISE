"""Check the even-chain degeneracy. Compare two representatives of the exact same stable paths."""
import roundoff_wh as r
from roundoff_wh import fr,grade,verify,sha,finish,pd,np,load,D,csvout,norm,root
from ippt_plscf import pair,poles,residues
from pathlib import Path

out=root/'ties'
store={};checks=[];scores=[];shifts=[]


def median_member(run):
    """Select an actual pole, breaking an exact middle tie by the original traversal."""
    if not run:
        raise ValueError('empty pole chain')
    fs = sorted(z.imag for z, _ in run)
    lo, hi = fs[(len(fs)-1)//2], fs[len(fs)//2]
    return next(q for q in run if q[0].imag == lo or q[0].imag == hi)


def both(H,f):
    runs=[];prev=[];idx=[]
    for n in range(8,41,2):
        pp=poles(H,f,n)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,.25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    out={}
    meta=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        old=min(run,key=lambda a:abs(a[0].imag-ff))
        center=median_member(run)
        if len(run)%2:assert center==old
        meta.append((tuple(n for _,n in run),old,center))
    for idx,name in [(1,'original'),(2,'center')]:
        cand=[]
        for item in meta:
            v,n=item[idx]
            if all(abs(v.imag-q[0].imag)>.5*np.pi for q in cand):cand.append((v,len(item[0]),n))
        modes=residues(H,f,np.array([q[0] for q in cand]))
        out[name]=sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])
    return out,meta

def key(t):
    return tuple(t[k] for k in ['uid','batch','db','method','holdout'])

def readouts(h,t):
    a=np.arange(h.size).reshape(h.shape)
    tiny=np.nextafter(h.real,np.where(a%2,np.inf,-np.inf))+1j*np.nextafter(h.imag,np.where((a//2)%2,np.inf,-np.inf))
    assert norm(tiny-h)/norm(h)<5e-16
    fields={}
    for op,b in [('same',h),('reverse',h[:,::-1,:].copy()),('ulp',tiny)]:
        bothm,meta=both(b.transpose(2,1,0),np.arange(8,321)*.25)
        if op=='reverse':
            bothm={name:[dict(v,shape=v['shape'][::-1]) for v in modes] for name,modes in bothm.items()}
        if op=='same':base=meta
        same_paths=[q[0] for q in base]==[q[0] for q in meta]
        def changes(ix):
            return sum(a[ix][1]!=b[ix][1] for a,b in zip(base,meta)) if same_paths else None
        checks.append(dict(t,op=op,paths=len(meta),even=sum(len(x[0])%2==0 for x in meta),
                        native_diff=sum(x[1]!=x[2] for x in meta),same_path_orders=same_paths,
                        moved_old=changes(1),moved_center=changes(2),old_count=len(bothm['original']),
                        center_count=len(bothm['center'])))
        fields[op]=bothm
    assert key(t) not in store
    store[key(t)]=fields
    return {op:v['original'] for op,v in fields.items()},norm(tiny-h)/norm(h)

def run():
    verify(D/'whrelease');verify(root/'out')
    # Only the readout hook in this isolated run differs. The original loader checks every hash.
    r.readouts=readouts
    for gid,state,pos,path,fh,x,fd in fr.read_source():
        r.compare(gid,state+f'_p{pos}',True,fd[None],x[None])
    assert r.inputs==288 and len(store)==624 and len(r.records)==3456
    ids=['uid','batch','db','method','holdout','op','reference','measurement']
    prev=pd.read_csv(root/'out/pairs.csv.gz').query("dataset=='frame'").set_index(ids)
    for t in r.records:
        ref=store[(t['uid'],'none',-1,'ref',t['holdout'])]
        obs=store[key(t)]
        prevrow=prev.loc[tuple(t[j] for j in ids)]
        orig={k:t[k] for k in ids}
        for m in ['original','center']:
            a=grade(ref['same'][m],obs['same'][m],.5)[0]
            b=grade(ref[t['op'] if t['reference'] else 'same'][m],
                    obs[t['op'] if t['measurement'] else 'same'][m],.5)[0]
            if m=='original':
                assert a['f1']==t['anchor'] and b['f1']==t['f1']
            diff=b['f1']-a['f1']
            scores.append(dict(orig,rule=m,anchor=a['f1'],f1=b['f1'],different=abs(diff)>1e-9,
                              compare_null=int(abs(t['anchor']-prevrow.anchor)>1e-9 or abs(t['f1']-prevrow.f1)>1e-9),
                              absdiff=abs(diff),d=diff,count_p=b['P']!=a['P'],count_j=b['J']!=a['J']))
            if t['op']=='ulp' and t['reference'] and t['measurement']:
                shifts.append(dict(orig,rule=m,anchor=a['f1'],vs_native=a['f1']-t['anchor'],
                                   changed=abs(a['f1']-t['anchor'])>1e-9))
    df=pd.DataFrame(scores);ck=pd.DataFrame(checks);ds=pd.DataFrame(shifts)
    for key0,arr in [('scores',df),('paths',ck),('effect_at_baseline',ds)]:
        arr.to_csv(out/(key0+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0},float_format='%.13g')
    b=pd.concat([df,df.assign(db=-1)]).groupby(['db','method','op','reference','measurement','rule']).agg(
      n=('d','size'),flips=('different','sum'),avg=('d','mean'),absmean=('absdiff','mean'),worst=('absdiff','max'),
      p=('count_p','sum'),j=('count_j','sum'),crossrun=('compare_null','sum')).reset_index()
    csvout(out,'summary',b)
    w=ck.groupby(['op','method']).agg(n=('op','size'),chains=('paths','sum'),even=('even','sum'),
                changed=('native_diff','sum'),same=('same_path_orders','sum'),
                old=('moved_old','sum'),new=('moved_center','sum')).reset_index()
    csvout(out,'path_summary',w)
    v=pd.concat([ds,ds.assign(db=-1)]).groupby(['db','method','rule']).agg(n=('anchor','size'),
                 anchor=('anchor','mean'),changed=('changed','sum'),vs_original=('vs_native','mean')).reset_index()
    csvout(out,'differences',v)
    print(b.query("db==-1 and reference==1 and measurement==1").to_string(index=False))
    print(w.to_string(index=False));print(v.to_string(index=False))
    finish(out,nfe=0,registry=sha(root/'out/OK.json'),program=sha(Path(__file__)),plan=sha(root/'TIE.md'),
           observations=r.inputs,comparisons=len(df),measurements=len(ds)//2,banks=len(store))
    verify(out)
if __name__=='__main__':run()
